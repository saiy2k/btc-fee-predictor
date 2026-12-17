"""experiments.audit: a race small enough to count by hand, and the mistakes it must notice."""
import json

import pandas as pd

from experiments.audit import recount, seats_of
from live.db import connect

START = 1_797_577_200
ME, OPP = "final/h2-vs-core2", "bitcoin-core/target-2"


def blocks() -> pd.DataFrame:
    """Cheapest seats, from 980,000 on: 1.0 (room to spare, so 3.0 does not count), 2.0, none (empty), 0.1 (the floor), 1.5, unknown."""
    rows = [(3.0, 3_000_000, 900, "float"), (2.0, 3_990_000, 900, "float"), (0.0, 1_000, 1, "int"), (0.05, 3_990_000, 900, "float"),
            (1.5, 3_950_000, 900, "float"), (1.0, 3_990_000, 900, "int")]
    return pd.DataFrame([{"height": 980_000 + i, "hash": f"b{i}", "fee_p10": p, "weight": w, "tx_count": n, "fee_precision": how}
                         for i, (p, w, n, how) in enumerate(rows)])


def race(tmp_path, bids: list[tuple], seen=(0, 600, 1200, 1800, 2400, 3000)):
    """bids: (block, our bid, their quote, seconds after that block came, the answer their site gave)."""
    con = connect(tmp_path / "bids.sqlite")
    for i, s in enumerate(seen):
        con.execute("insert into blocks (height, hash, first_seen) values (?,?,?)", (980_000 + i, f"b{i}", None if s is None else START + s))
    for i, ours, theirs, after, answer in bids:
        for who, bid, raw in ((ME, ours, {"opp_quote": theirs}), (OPP, theirs, {"2": answer})):
            con.execute("insert into bids (tip_height, tip_hash, contestant, version, horizon_k, bid_feerate, bid_at, status, raw_response)"
                        " values (?,?,?,'v',2,?,?,'on_time',?)", (980_000 + i, f"b{i}", who, bid, START + (seen[i] or 0) + after, json.dumps(raw)))
    return con


def test_it_counts_seats_costs_and_waiting_blocks(tmp_path):
    con = race(tmp_path, [(0, 2.0, 1.9, 12, 1.9),        # the next two blocks: 2.0 and an empty one; a tie with the seat is on time
                          (1, 0.1, 0.5, 12, 0.5),        # an empty one and the floor: both on time
                          (2, 0.1, 1.0, 12, 1.0),        # the floor and 1.5: both on time
                          (3, 1.0, 1.0, 12, 1.0)])       # block 980,005 has no exact figures: waits
    r = recount(con, seats_of(blocks()), ME, OPP, 2, START, START + 86400)
    assert (r["n"], r["ours_on"], r["theirs_on"], r["missing"]) == (3, 3, 2, 1)
    assert r["ours_cost"] == round(2.2 / 3 * 140, 1) and r["theirs_cost"] == round(3.4 / 3 * 140, 1) and r["wins"]
    assert r["wrong"] == [] and r["flips"] == []


def test_it_notices_wrong_times_prices_blocks_and_scores(tmp_path):
    con = race(tmp_path, [(0, 2.0, 2.0, 700, 2.0),       # after the next block
                          (1, 1.0, 1.0, 12, 1.1),        # their site said 1.1
                          (2, 1.0, 1.0, 12, 1.0)], seen=(0, 600, 1200, None, 2400, 3000))
    con.execute("update bids set tip_hash = 'other' where tip_height = 980002")
    con.execute("insert into scores (bid_id, on_time) select id, 0 from bids where tip_height = 980001")
    r = recount(con, seats_of(blocks()), ME, OPP, 2, START, START + 86400)
    assert [w.split(":")[0] for w in r["wrong"]] == ["980000", "980001", "980002"]
    assert "time" in r["wrong"][0] and "price" in r["wrong"][1] and "chain" in r["wrong"][2]
    assert [f.split(":")[0] for f in r["flips"]] == ["980001"]                                # scored late, but it was on time


def test_a_block_never_seen_alone_is_no_mistake(tmp_path):
    con = race(tmp_path, [(0, 2.0, 2.0, 700, 2.0)], seen=(0, None, 1200, 1800, 2400, 3000))
    assert recount(con, seats_of(blocks()), ME, OPP, 2, START, START + 86400)["wrong"] == []
