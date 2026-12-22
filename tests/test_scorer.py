import time

from core.cost import TX_VSIZE
from live.db import connect
from live.scorer import score_matured


def setup(thresholds):
    con = connect(":memory:")
    for i, t in enumerate(thresholds):
        con.execute("insert into blocks (height, hash, threshold) values (?,?,?)", (100 + i, f"h{100 + i}", t))
    return con


def bid(con, contestant, k, feerate, status="on_time", tip=100):
    con.execute("insert into bids (tip_height, tip_hash, contestant, version, horizon_k, bid_feerate, bid_at, status)"
                " values (?,?,?,?,?,?,?,?)", (tip, f"h{tip}", contestant, "v1", k, feerate, time.time(), status))


def result(con, contestant):
    return con.execute("select s.* from scores s join bids b on b.id = s.bid_id where b.contestant = ?",
                       (contestant,)).fetchone()


def test_known_sequence():
    #            N    N+1  N+2  N+3
    con = setup([2.0, 5.0, 1.5, 9.0])
    bid(con, "exact", 1, 5.0)        # equals the next block's threshold: on time
    bid(con, "low", 1, 4.99)         # just under: missed
    bid(con, "patient", 2, 1.5)      # block N+2 was cheap enough
    bid(con, "long", 6, 1.0)         # only 3 later blocks exist: not scored yet
    bid(con, "tardy", 1, 50.0, status="late")
    assert score_matured(con) == 3

    assert result(con, "exact")["on_time"] == 1 and result(con, "exact")["min_threshold"] == 5.0
    assert result(con, "low")["on_time"] == 0
    assert result(con, "low")["quoted_cost"] == 4.99 * TX_VSIZE   # a miss still counts in the cost average
    assert result(con, "patient")["on_time"] == 1 and result(con, "patient")["min_threshold"] == 1.5
    assert result(con, "long") is None and result(con, "tardy") is None
    assert score_matured(con) == 0    # scoring twice changes nothing


def test_bid_waits_while_a_block_only_has_raw_feerates():
    con = setup([2.0, 5.0])
    con.execute("update blocks set fee_source = 'summary-raw' where height = 101")
    bid(con, "waiting", 1, 6.0)
    assert score_matured(con) == 0
    con.execute("update blocks set fee_source = 'api', threshold = 7.0 where height = 101")
    assert score_matured(con) == 1
    assert result(con, "waiting")["on_time"] == 0      # scored against the corrected figure
