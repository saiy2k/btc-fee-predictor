"""Record what other fee services quote at every block, next to the collector's bids.

    uv run python -m live.quotes

A process and a database of its own (live/quotes.sqlite), so nothing here can slow down or break the bidding: it only
reads the bid log, to learn that a block came. Each service is asked once per block, right after the collector has
the block, and its whole answer is kept. An answer is never fetched later: a block we missed stays missing. What
an answer is worth is worked out when it is read (web/tools/board.py), so the record holds facts only.

Read on 22 December 2026, before recording:
* Strike publishes the endpoint, with a command to copy, on bitcoinchainfees.strike.me. Cached for up to 2 minutes.
* Augur (Block): no terms found for the endpoint. The estimator is open source (Apache 2.0).
* Bitcoiner.live: free for non-commercial use, data under CC BY-NC-SA 4.0. Renewed about every 5 minutes.
Left out: BitGo (its terms forbid collecting data by automated means without written permission) and BlockCypher
(its licence is for internal use, and its "high" fee has no stated target).
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from live.db import DB_PATH

QUOTES_PATH = Path(os.environ.get("BTC_LAB_QUOTES_DB", DB_PATH.parent / "quotes.sqlite"))
SERVICES = {
    "strike": "https://bitcoinchainfees.strike.me/v1/fee-estimates",
    "augur": "https://pricing.bitcoin.block.xyz/fees",
    "bitcoiner": "https://bitcoiner.live/api/fees/estimates/latest",
}
POLL_SECONDS = 2
TOO_OLD = 90         # seconds after which a block's quotes are no longer asked for: they would know too much
TIMEOUT = 10

SCHEMA = """
create table if not exists quotes (
    tip_height  integer not null,
    tip_hash    text not null,
    service     text not null,
    asked_at    real not null,
    answered_at real not null,
    raw         text,              -- the whole answer; null if there was none
    error       text,
    primary key (tip_hash, service)
);
"""


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def connect(path: Path = QUOTES_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.execute("pragma journal_mode=wal")
    con.executescript(SCHEMA)
    return con


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "fee-recorder/1.0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        text = r.read().decode()
    json.loads(text)      # an error page is no quote
    return text


def ask(service: str, url: str, fetch: Callable[[str], str]) -> tuple:
    asked = time.time()
    try:
        raw, error = fetch(url), None
    except Exception as e:
        raw, error = None, repr(e)
    return service, asked, time.time(), raw, error


def newest(bids: sqlite3.Connection) -> tuple[int, str, float] | None:
    """The newest block the collector saw arrive."""
    return bids.execute("select height, hash, first_seen from blocks where first_seen is not null order by height desc limit 1").fetchone()


def record(con: sqlite3.Connection, block: tuple[int, str, float], pool: ThreadPoolExecutor, fetch: Callable[[str], str] = fetch) -> bool:
    """Ask every service about this block, unless that was done or it is too late. True if they were asked."""
    height, tip_hash, first_seen = block
    if time.time() - first_seen > TOO_OLD or con.execute("select 1 from quotes where tip_hash = ?", (tip_hash,)).fetchone():
        return False
    answers = list(pool.map(lambda s: ask(s, SERVICES[s], fetch), SERVICES))
    con.executemany("insert or ignore into quotes values (?,?,?,?,?,?,?)", [(height, tip_hash, *a) for a in answers])
    con.commit()
    log(f"block {height}: " + ", ".join(
        f"{s} {error or f'{answered - first_seen:.1f}s after first seen'}" for s, _, answered, _, error in answers))
    return True


def run() -> None:
    bids, con, pool = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True), connect(), ThreadPoolExecutor(len(SERVICES))
    log(f"recording {', '.join(SERVICES)} from the next block")
    while True:
        try:
            if block := newest(bids):
                record(con, block, pool)
        except sqlite3.OperationalError as e:     # the bid log is busy for a moment
            log(f"will retry: {e}")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    run()
