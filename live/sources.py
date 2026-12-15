"""Every public feed the live benchmark reads. Read-only; nothing is broadcast."""

from __future__ import annotations

import json
import time

import httpx

from core.blockstats import fee_stats
from core.effective import effective_summary

MEMPOOL = "https://mempool.space"
ESPLORA = "https://blockstream.info/api"
JOHOE = "https://johoe.jochen-hoenicke.de/queue/2/2h.js"



class Sources:
    client: httpx.Client | None = None

    def __init__(self) -> None:
        self.connect()

    def connect(self) -> None:
        """Start new connections. A connection to mempool.space stays on one of its servers for as long as requests
        follow within 5 seconds of each other (httpx's default); a new one may reach another server."""
        if self.client is not None:
            self.client.close()
        self.client = httpx.Client(timeout=20, headers={"User-Agent": "python-httpx"})

    def text(self, url: str, tries: int = 3) -> str:
        return self.content(url, tries).decode()

    def content(self, url: str, tries: int = 3) -> bytes:
        last: Exception | None = None
        for i in range(tries):
            try:
                r = self.client.get(url)
                r.raise_for_status()
                return r.content
            except httpx.HTTPError as e:
                last = e
                time.sleep(1 + 2 * i)
        raise RuntimeError(f"{url}: {last}")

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

    # --- other estimators -------------------------------------------------------
    def fees_precise(self) -> str:
        return self.text(f"{MEMPOOL}/api/v1/fees/precise")

    def fees_recommended(self) -> str:
        return self.text(f"{MEMPOOL}/api/v1/fees/recommended")

    def core_estimates(self) -> str:
        """Bitcoin Core's estimatesmartfee as served by Blockstream's Esplora: {target: sat/vB}."""
        return self.text(f"{ESPLORA}/fee-estimates")
