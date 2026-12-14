"""SQLite state of the live fee benchmark (TECH_DESIGN section 4).

`bids` is append-only: a bid row is written once, when the bid is made. The
only later change to it is its status moving from on_time to late or reorged.
Outcomes live in `scores`, so a bid is never edited to fit a result.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

# BTC_LAB_DB points a test run of the collector at a copy, leaving the real log alone.
DB_PATH = Path(os.environ.get("BTC_LAB_DB", Path(__file__).parent / "bids.sqlite"))

SCHEMA = """
create table if not exists blocks (
    height        integer primary key,
    hash          text not null,
    prev_hash     text,
    timestamp     integer,          -- block header time
    first_seen    real,             -- our clock when the collector saw it; null if filled in later
    tx_count      integer,
    weight        integer,
    is_full       integer,
    fee_min real, fee_p10 real, fee_p25 real, fee_p50 real, fee_p75 real, fee_p90 real,
    threshold     real,             -- core.threshold.threshold()
    fee_source    text,             -- api, summary-effective or summary-raw (see sources.block_stats); never 'rebuilt'
    api_fee_range text              -- mempool.space's own feeRange, kept for audit
);
create table if not exists stale_blocks (
    height integer, hash text, noticed_at real
);
create table if not exists snapshots (
    tip_height     integer primary key,
    tip_hash       text,
    taken_at       real,
    mempool        text,            -- raw /api/mempool
    mempool_blocks text,            -- raw /api/v1/fees/mempool-blocks
    johoe          text             -- newest rows of johoe's 1-minute feed
);
create table if not exists bids (
    id           integer primary key autoincrement,
    tip_height   integer not null,
    tip_hash     text not null,
    contestant   text not null,
    version      text not null,
    horizon_k    integer not null,
    bid_feerate  real,              -- sat/vB; null on error
    bid_at       real not null,
    status       text not null,     -- on_time, late, error, reorged
    raw_response text,
    unique (tip_hash, contestant, horizon_k)
);
create table if not exists scores (
    bid_id        integer primary key references bids(id),
    scored_at     real,
    min_threshold real,             -- lowest threshold over blocks N+1 .. N+k
    on_time       integer,
    quoted_cost   real              -- bid_feerate x the fixed transaction size, in sats
);
create table if not exists gaps (
    noticed_at real, last_height integer, new_height integer
);
-- Effective fee figures rebuilt from the raw block (core/effective.py) while mempool.space still
-- serves a block's raw feerates. Model inputs only: scores always wait for mempool.space's own figures.
create table if not exists rebuilt_fees (
    hash        text primary key,
    height      integer,
    rebuilt_at  real,
    fee_min real, fee_p10 real, fee_p25 real, fee_p50 real, fee_p75 real, fee_p90 real,
    threshold   real
);
"""


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("pragma journal_mode=wal")
    con.executescript(SCHEMA)
    return con
