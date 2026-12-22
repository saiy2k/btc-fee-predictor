"""Every public feed the live benchmark reads. Read-only; nothing is broadcast.

mempool.space runs several servers, each at addresses of its own, and they do not always agree or even answer (run
log, section 22). On a bad line any request can take seconds, and a new connection more (section 24). So a small
question goes to several servers at once and the best answer counts, a big file comes from two at once, whichever is
through first, and connections are kept open. `Sources` may be used from several threads."""

from __future__ import annotations

import json
import re
import socket
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from typing import Any

import httpx

from core.blockstats import fee_stats
from core.effective import effective_summary

HOST = "mempool.space"
ESPLORA = "https://blockstream.info/api"
JOHOE = "https://johoe.jochen-hoenicke.de/queue/2/2h.js"

GOOD, DOUBTFUL, SILENT = 0, 1, 2     # what we last saw of a server: all in order; something wrong, or not known; no answer
HEAD_START = 3                       # seconds the best servers get before the others are asked as well
CATCH_UP = 8                         # seconds a server gets to work a new block into what it says


class NoAnswer(RuntimeError):
    """A feed that failed every try."""


def exact(block: dict) -> bool:
    """Whether a block's fee range is mempool.space's own, with effective feerates. Some servers give Bitcoin Core's
    whole numbers instead, sometimes for half an hour after the block."""
    return any(not float(x).is_integer() for x in block.get("extras", {}).get("feeRange") or [])


class Sources:
    def __init__(self) -> None:
        # mempool.space and blockstream.info close a connection after about a minute without a request. new_tip asks
        # each of them something more often than that, so a new block finds the connections open.
        self.client = httpx.Client(timeout=httpx.Timeout(10, connect=8), headers={"User-Agent": "python-httpx"},
                                   limits=httpx.Limits(max_connections=None, max_keepalive_connections=None, keepalive_expiry=55))
        self.pool = ThreadPoolExecutor(64)
        self.ways: dict[str, list[str]] = {}   # mempool.space's servers and their addresses, the one to ask at first
        self.standing: dict[str, int] = {}
        self.find_servers()

    # --- how to ask -------------------------------------------------------------
    def find_servers(self) -> None:
        """Looks up mempool.space's servers. Each has an IPv4 address, which we call it by, and an IPv6 one that ends in
        the same number. On some lines only one of the two gets through (run log, section 26)."""
        try:
            found = {a[4][0] for a in socket.getaddrinfo(HOST, 443, type=socket.SOCK_STREAM)}
        except OSError:
            found = set()                      # no answer from DNS: the servers known so far
        same: dict[str, list[str]] = {}
        for address in sorted(found, key=lambda a: (":" in a, a)):
            same.setdefault(re.split("[.:]", address)[-1], []).append(address)
        ways = {w[0]: w for w in same.values()} or self.ways or {HOST: [HOST]}
        self.ways = {s: old if sorted(old := self.ways.get(s, [])) == sorted(w) else w for s, w in ways.items()}
        self.standing = {s: self.standing.get(s, DOUBTFUL) for s in ways}

    @property
    def servers(self) -> list[str]:
        """mempool.space's servers, the best first."""
        return sorted(self.standing, key=lambda s: (self.standing[s], s))

    def rate(self, server: str, standing: int) -> None:
        if server in self.standing:
            self.standing[server] = standing

    def ask(self, server: str, path: str, tries: int = 1, read: float = 5) -> bytes:
        """One mempool.space server's answer. `read`: how many seconds it may stay silent in the middle of it. If its
        address gives no answer at all, the next question goes to its other one."""
        for left in reversed(range(tries)):
            way = self.ways.get(server, [server])[0]
            try:
                r = self.client.get(f"https://{f'[{way}]' if ':' in way else way}/api/{path}", headers={"Host": HOST},
                                    timeout=httpx.Timeout(read, connect=8),
                                    extensions={"sni_hostname": HOST})     # so the certificate is still checked
                r.raise_for_status()
                break
            except httpx.HTTPError as e:
                if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 404:
                    raise                      # a block it does not know yet, which is no fault
                ways = self.ways.get(server, [])
                asked_now = ways[:1] == [way]              # False once another thread has turned to the other address
                if asked_now and isinstance(e, httpx.TransportError):
                    self.ways[server] = [*ways[1:], way]
                if not left:
                    if asked_now:              # a late failure at an address we have left says nothing of the one we ask now:
                        self.rate(server, SILENT)          # the server may have answered there since
                    raise
        if self.standing.get(server) == SILENT:
            self.rate(server, DOUBTFUL)
        return r.content

    def each(self, question: Callable[[str], Any], patience: float, first: int | None = None) -> Iterator[tuple[str, Any]]:
        """(server, answer) as the answers of mempool.space's servers come in, for at most `patience` seconds. With
        `first`, only that many of the best are asked at once, and the others if the caller is not done HEAD_START
        seconds later or none of the first has an answer. Servers that fail are left out."""
        servers = self.servers
        asked = {self.pool.submit(question, s): s for s in servers[:first]}
        later = servers[first:] if first else []
        start = time.monotonic()
        while asked or later:
            if later and (not asked or time.monotonic() - start >= HEAD_START):
                asked |= {self.pool.submit(question, s): s for s in later}
                later = []
            left = start + (HEAD_START if later else patience) - time.monotonic()
            done, _ = wait(asked, max(0, left), FIRST_COMPLETED)
            if not done and not later:
                return
            for f in done:
                server = asked.pop(f)
                if f.exception() is None:
                    yield server, f.result()

    def race(self, *calls: Callable[[], Any]) -> Any:
        """The answer of whichever call is through first."""
        running, last = {self.pool.submit(c) for c in calls}, None
        while running:
            done, running = wait(running, return_when=FIRST_COMPLETED)
            for f in done:
                if f.exception() is None:
                    return f.result()
                last = f.exception()
        raise NoAnswer(repr(last)) from last

    def big(self, path: str) -> Iterator[bytes]:
        """A big file from two of mempool.space's servers at once: one copy, then the other if the caller wants to see
        that too. The best server, and the best one unlike it: they behave alike in threes (.201, .204 and .207, say)."""
        for i in range(3):
            if i:
                time.sleep(2)          # a server may not know a fresh block yet
            best, *others = self.servers
            unlike = [s for s in others if s[-1:].isdigit() and int(s[-1]) % 3 != int(best[-1]) % 3] or others
            copies, came = [self.pool.submit(self.ask, s, path, read=20) for s in [best, *unlike[:1]]], False
            for f in as_completed(copies):
                if f.exception() is None:
                    came = True
                    yield f.result()
            if came:
                return
        raise NoAnswer(path)

    def fetch(self, url: str, tries: int = 3) -> bytes:
        """An answer from one of the other sites."""
        for i in range(tries):
            if i:
                time.sleep(1)
            try:
                r = self.client.get(url)
                r.raise_for_status()
                return r.content
            except httpx.HTTPError as e:
                last = e
        raise NoAnswer(f"{url}: {last!r}") from last

    # --- chain ----------------------------------------------------------------
    def tip_hash(self, server: str) -> str:
        return self.ask(server, "blocks/tip/hash").decode().strip()

    def tips(self) -> set[str]:
        """The newest block according to each server that answers."""
        return {h for _, h in self.each(self.tip_hash, patience=2.5)}

    def new_tip(self, known: set[str], everyone: bool = False) -> str | None:
        """The newest block according to our best server, or to any of them, if it is not a `known` one. Asking everyone
        finds a block our best server has missed, and keeps the connections open."""
        if everyone:
            self.pool.submit(self.esplora_height)
        answered = False
        for _, h in self.each(self.tip_hash, patience=2.5 if everyone else 12, first=None if everyone else 1):
            if h not in known:
                return h
            if not everyone:
                return None
            answered = True
        if not answered:
            self.pool.submit(self.find_servers)     # in case their addresses have changed
            raise NoAnswer("no mempool.space server answers")
        return None

    def block(self, block_hash: str) -> dict:
        """A block's facts, from the first server that knows it."""
        for _ in range(3):
            for _, raw in self.each(lambda s: self.ask(s, f"v1/block/{block_hash}"), patience=15, first=3):
                return json.loads(raw)
        raise NoAnswer(f"block {block_hash}")

    def hash_at(self, height: int) -> str:
        for _, raw in self.each(lambda s: self.ask(s, f"block-height/{height}"), patience=15, first=3):
            return raw.decode().strip()
        raise NoAnswer(f"block {height}")

    def quick_fees(self, block: dict) -> dict | None:
        """Fee figures for a block from mempool.space's own fee range, if any of its servers has it ("api")."""
        if not exact(block):
            for _, raw in self.each(lambda s: self.ask(s, f"v1/block/{block['id']}"), patience=2.5):
                block = json.loads(raw)
                if exact(block):
                    break
            else:
                return None
        fr = block["extras"]["feeRange"]
        return {"fee_min": fr[0], "fee_p10": fr[1], "fee_p25": fr[2], "fee_p50": fr[3], "fee_p75": fr[4], "fee_p90": fr[5],
                "fee_source": "api", "fee_range": fr}

    def fees(self, block: dict, rebuild: bool = False) -> dict:
        """Fee figures for a block, from the best source there is.

        1. "api": mempool.space's own fee range (quick_fees).
        2. "summary-effective": our own figures from the per-transaction summary. With effective rates these match
           the API's to within 1%.
        3. "summary-raw": on a fresh block the summary sometimes carries raw feerates only, and those are not usable:
           with today's chained transactions the raw 10th percentile was a median 0.43 times the effective one (Day 0
           sample). So a second server's summary is read too. If that is raw as well, the block is asked again later,
           and no bid is scored against it until it improves. With `rebuild`, "rebuilt" then holds the figures
           rebuilt from the raw block, for the models, if it can be had.
        """
        if (quick := self.quick_fees(block)) is not None:
            return quick
        for copy in self.big(f"v1/block/{block['id']}/summary"):
            summary = json.loads(copy)
            stats = fee_stats(summary)
            # One transaction beside the coinbase has no parent or child in the block, so its raw feerate
            # is its effective one. Such a block (980,099: one zero-fee transaction) would otherwise stay
            # "raw" for ever and keep the model from bidding while it is among the last six blocks.
            effective = stats["effective_txs"] > 0 or block["tx_count"] <= 2
            if effective:
                break
        stats |= {"fee_source": "summary-effective" if effective else "summary-raw", "fee_range": block.get("extras", {}).get("feeRange")}
        if rebuild and not effective:
            try:
                stats["rebuilt"] = self.rebuilt_fees(block["id"], summary)
            except Exception as e:     # the models then refuse the block
                stats["rebuild_error"] = repr(e)
        return stats

    def rebuilt_fees(self, block_hash: str, summary: list | None = None) -> dict:
        """Effective fee figures rebuilt from the raw block, for a block whose summary is still raw.

        Fees come from the summary; sizes and in-block parents from the raw block (core/effective.py).
        On the 35 blocks of 14 December 2026 with mempool.space's own effective figures, the rebuilt
        10th percentile was within 0.5% of theirs, and identical on most."""
        summary = summary or json.loads(next(self.big(f"v1/block/{block_hash}/summary")))
        return fee_stats(effective_summary(summary, next(self.big(f"block/{block_hash}/raw"))))

    # --- mempool and the other estimators ----------------------------------------
    def look(self, server: str, height: int) -> dict:
        """What one mempool.space server says about the queue, and its fee quotes, all asked within a second or two.

        "processed" is the newest block it has worked into both. Right after a block that takes it a few seconds, so
        it is asked until it has reached `height`, for a while."""
        start, processed = time.monotonic(), 0
        while processed < height and time.monotonic() - start < CATCH_UP:
            if processed:
                time.sleep(1)
            d = json.loads(self.ask(server, "v1/difficulty-adjustment", tries=2))
            processed = int(d["nextRetargetHeight"]) - int(d["remainingBlocks"])
        paths = {"mempool_blocks": "v1/fees/mempool-blocks", "mempool_precise": "v1/fees/precise",
                 "mempool_recommended": "v1/fees/recommended", "mempool": "mempool"}
        return {"server": server, "processed": processed,
                **{name: self.ask(server, path, tries=2).decode() for name, path in paths.items()}}

    def johoe_latest(self, rows: int = 3) -> str:
        """Newest rows of johoe's feed, the same source and buckets as the training history."""
        for i in range(2):
            try:
                text = self.race(*[lambda: self.fetch(JOHOE, tries=1)] * 2).decode()
                break
            except NoAnswer:
                if i:
                    raise
        lines = [ln.strip().rstrip(",") for ln in text.splitlines() if ln.startswith("[1")]
        return "[" + ",".join(lines[-rows:]) + "]"

    def esplora_height(self) -> int:
        """The newest block according to blockstream.info."""
        return int(self.fetch(f"{ESPLORA}/blocks/tip/height", tries=1))

    def core_estimates(self, height: int) -> str:
        """Bitcoin Core's estimatesmartfee as served by Blockstream's Esplora: {target: sat/vB}. Right after block
        `height` it is asked once blockstream.info knows that block, like mempool.space's quotes (look)."""
        start, known = time.monotonic(), 0
        while known < height and time.monotonic() - start < CATCH_UP:
            if known:
                time.sleep(1)
            try:
                known = self.esplora_height()
            except NoAnswer:
                break
        return self.fetch(f"{ESPLORA}/fee-estimates").decode()
