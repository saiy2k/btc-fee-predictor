"""Score matured bids (TECH_DESIGN section 4.4).

A bid made at block N for horizon k is on time if it is at or above the lowest
threshold of blocks N+1 .. N+k. This is a proxy built from observed blocks: it
cannot show whether a particular transaction would have confirmed.

A bid waits unscored while any block in its window only has raw feerates.
"""

from __future__ import annotations

import sqlite3
import time

from core.threshold import is_full, threshold

TX_VSIZE = 140  # the one transaction size every contestant is quoted for


def score_matured(con: sqlite3.Connection) -> int:
    pending = con.execute("""
        select b.id, b.tip_height, b.horizon_k, b.bid_feerate
        from bids b left join scores s on s.bid_id = b.id
        where s.bid_id is null and b.status = 'on_time'
    """).fetchall()
    done = 0
    for bid in pending:
        rows = con.execute(
            "select threshold from blocks where height > ? and height <= ? and threshold is not null"
            " and (fee_source is null or fee_source != 'summary-raw')",   # raw feerates understate the threshold
            (bid["tip_height"], bid["tip_height"] + bid["horizon_k"]),
        ).fetchall()
        if len(rows) < bid["horizon_k"]:
            continue
        low = min(r["threshold"] for r in rows)
        con.execute(
            "insert into scores (bid_id, scored_at, min_threshold, on_time, quoted_cost) values (?,?,?,?,?)",
            (bid["id"], time.time(), low, int(bid["bid_feerate"] >= low), bid["bid_feerate"] * TX_VSIZE),
        )
        done += 1
    con.commit()
    return done


def unscore_from(con: sqlite3.Connection, height: int, max_horizon: int) -> None:
    """After a reorganisation at `height`, drop scores that used the replaced block."""
    con.execute(
        "delete from scores where bid_id in (select id from bids where tip_height < ? and tip_height >= ?)",
        (height, height - max_horizon),
    )
    con.commit()


def rebuild(con: sqlite3.Connection) -> int:
    """Recompute every threshold and score with the current rule.

    Thresholds and scores are derived from stored block facts, so they can be
    rebuilt at any time. Bids are records and are never touched.
    """
    for r in con.execute("select height, weight, tx_count, fee_p10 from blocks").fetchall():
        con.execute("update blocks set threshold = ?, is_full = ? where height = ?",
                    (threshold(r["height"], r["weight"], r["tx_count"], r["fee_p10"]), int(is_full(r["weight"])), r["height"]))
    con.execute("delete from scores")
    con.commit()
    return score_matured(con)


if __name__ == "__main__":
    from live.db import connect
    print(f"{rebuild(connect())} bids scored")
