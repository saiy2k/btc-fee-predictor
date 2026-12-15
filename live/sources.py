"""Every public feed the live benchmark reads. Read-only; nothing is broadcast."""

from __future__ import annotations

import json
import socket
import time

import httpx

from core.blockstats import fee_stats
from core.effective import effective_summary

MEMPOOL = "https://mempool.space"
ESPLORA = "https://blockstream.info/api"
JOHOE = "https://johoe.jochen-hoenicke.de/queue/2/2h.js"

class NoAnswer(RuntimeError):
    """A feed that failed every try."""


class Sources:
    """mempool.space runs several servers, each at an address of its own, and they do not always agree or even answer
    (run log, section 22). Requests to it go to one of them, `server`, until `move_on` picks the next. The connection
    is kept between polls: answers then come four times faster, and a bad day for new connections does no harm."""

    def __init__(self) -> None:
        self.client = httpx.Client(timeout=httpx.Timeout(10, connect=3), headers={"User-Agent": "python-httpx"},
                                   limits=httpx.Limits(keepalive_expiry=60))
        self.servers: list[str] = []
        self.server: str | None = None     # None, without any known address: whichever the system picks
        self.move_on()

    def move_on(self) -> None:
        """Talk to mempool.space's next server from now on."""
        try:
            self.servers = sorted({a[4][0] for a in socket.getaddrinfo("mempool.space", 443, socket.AF_INET, socket.SOCK_STREAM)})
        except OSError:
            pass                           # no answer from DNS: the servers known so far
        later = [ip for ip in self.servers if self.server is not None and ip > self.server]
        self.server = next(iter(later or self.servers), None)

    def get(self, url: str) -> httpx.Response:
        if self.server is None or not url.startswith(MEMPOOL):
            return self.client.get(url)
        return self.client.get(url.replace("mempool.space", self.server, 1), headers={"Host": "mempool.space"},
                               extensions={"sni_hostname": "mempool.space"})     # the certificate is still checked

    def text(self, url: str, tries: int = 3) -> str:
        return self.content(url, tries).decode()

    def content(self, url: str, tries: int = 3) -> bytes:
        last: Exception | None = None
        for i in range(tries):
            if i:
                time.sleep(2 * i - 1)
                # A server that refuses us (4xx) is asked again; one that fails is left for the next.
                if url.startswith(MEMPOOL) and not (isinstance(last, httpx.HTTPStatusError) and last.response.status_code < 500):
                    self.move_on()
            try:
                r = self.get(url)
                r.raise_for_status()
                return r.content
            except httpx.HTTPError as e:
                last = e
        raise NoAnswer(f"{url}: {last!r}") from last

    # --- chain ----------------------------------------------------------------
    def tip_hash(self) -> str:
        return self.text(f"{MEMPOOL}/api/blocks/tip/hash").strip()

    def hash_at(self, height: int) -> str:
        return self.text(f"{MEMPOOL}/api/block-height/{height}").strip()

    def block(self, block_hash: str) -> dict:
        return json.loads(self.text(f"{MEMPOOL}/api/v1/block/{block_hash}"))

    def block_stats(self, block: dict, tries: int = 4) -> dict:
        """Fee figures for a block, from the best source that answers.

        1. `feeRange` on the block endpoint, when it is the fractional,
           effective-feerate version. Some backends return Bitcoin Core's
           whole numbers instead, so it is asked a few times.
        2. Otherwise our own figures from the per-transaction summary. With
           effective rates these match the API's to within 1%. On a fresh
           block the summary sometimes carries raw feerates only, and those
           are not usable: with today's chained transactions the raw 10th
           percentile was a median 0.43 times the effective one (Day 0 sample).

        `fee_source` records which one was used: api, summary-effective or
        summary-raw. A summary-raw block is asked again on later blocks and
        no bid is scored against it until it improves.
        """
        for i in range(tries):
            fr = (block if i == 0 else self.block(block["id"]))["extras"]["feeRange"]
            if any(not float(x).is_integer() for x in fr):
                return {"fee_min": fr[0], "fee_p10": fr[1], "fee_p25": fr[2], "fee_p50": fr[3],
                        "fee_p75": fr[4], "fee_p90": fr[5], "fee_source": "api"}
            time.sleep(1)
        stats = fee_stats(json.loads(self.text(f"{MEMPOOL}/api/v1/block/{block['id']}/summary")))
        # One transaction beside the coinbase has no parent or child in the block, so its raw feerate
        # is its effective one. Such a block (980,099: one zero-fee transaction) would otherwise stay
        # "raw" for ever and keep the model from bidding while it is among the last six blocks.
        effective = stats["effective_txs"] > 0 or block["tx_count"] <= 2
        stats["fee_source"] = "summary-effective" if effective else "summary-raw"
        return stats

    def rebuilt_stats(self, block: dict) -> dict:
        """Effective fee figures rebuilt from the raw block, for a block whose summary is still raw.

        Fees come from the summary; sizes and in-block parents from the raw block (core/effective.py).
        On the 35 blocks of 14 December 2026 with mempool.space's own effective figures, the rebuilt
        10th percentile was within 0.5% of theirs, and identical on most. `fee_source` is "rebuilt"."""
        summary = json.loads(self.text(f"{MEMPOOL}/api/v1/block/{block['id']}/summary"))
        stats = fee_stats(effective_summary(summary, self.content(f"{MEMPOOL}/api/block/{block['id']}/raw")))
        stats["fee_source"] = "rebuilt"
        return stats

    # --- mempool --------------------------------------------------------------
    def mempool(self) -> str:
        return self.text(f"{MEMPOOL}/api/mempool")

    def mempool_blocks(self, tries: int = 3) -> str:
        return self.text(f"{MEMPOOL}/api/v1/fees/mempool-blocks", tries)

    def processed_height(self, tries: int = 3) -> int:
        """The newest block the server behind this connection has worked into its projected blocks and fee quotes."""
        d = json.loads(self.text(f"{MEMPOOL}/api/v1/difficulty-adjustment", tries))
        return int(d["nextRetargetHeight"]) - int(d["remainingBlocks"])

    def johoe_latest(self, rows: int = 3) -> str:
        """Newest rows of johoe's feed, the same source and buckets as the training history."""
        lines = [ln.strip().rstrip(",") for ln in self.text(JOHOE).splitlines() if ln.startswith("[1")]
        return "[" + ",".join(lines[-rows:]) + "]"

    def esplora_height(self) -> int:
        """The newest block according to blockstream.info."""
        return int(self.text(f"{ESPLORA}/blocks/tip/height", tries=1))

    # --- other estimators -------------------------------------------------------
    def fees_precise(self) -> str:
        return self.text(f"{MEMPOOL}/api/v1/fees/precise")

    def fees_recommended(self) -> str:
        return self.text(f"{MEMPOOL}/api/v1/fees/recommended")

    def core_estimates(self) -> str:
        """Bitcoin Core's estimatesmartfee as served by Blockstream's Esplora: {target: sat/vB}."""
        return self.text(f"{ESPLORA}/fee-estimates")
