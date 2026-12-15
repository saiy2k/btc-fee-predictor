"""The verdict's arithmetic on a race small enough to check by hand."""
import json

from experiments.verdict import DAY, report
from live.db import connect

START = 1_797_577_200


def race(tmp_path, bids: list[tuple]):
    """bids: (contestant, seconds after the start, bid, on time or None while waiting, the raw answer)."""
    con = connect(tmp_path / "bids.sqlite")
    for name, at, bid, ok, raw in bids:
        tip = 980_000 + at // 600
        cur = con.execute("insert into bids (tip_height, tip_hash, contestant, version, horizon_k, bid_feerate, bid_at, status, raw_response)"
                          " values (?,?,?,'v',1,?,?,'on_time',?)", (tip, f"t{tip}", name, bid, START + at, json.dumps(raw)))
        if ok is not None:
            con.execute("insert into scores (bid_id, min_threshold, on_time) values (?,1.0,?)", (cur.lastrowid, ok))
    return con


def test_the_verdict_counts_only_the_race_and_judges_by_the_agreed_rule(tmp_path):
    me, opp = "final/h1-vs-fastestFee", "mempool.space/fastestFee"
    con = race(tmp_path, [
        (me, -600, 9.0, 1, {}), (opp, -600, 1.0, 0, {}),                       # before the start: not counted
        (me, 0, 1.0, 1, {}), (opp, 0, 2.0, 1, {}),
        (me, 600, 1.0, 0, {}), (opp, 600, 2.0, 1, {}),                         # only they caught it
        (me, DAY, 2.0, 1, {"fallback": "opponent quote"}), (opp, DAY, 2.0, 1, {}),
        (me, DAY + 600, 3.0, 1, {}), (opp, DAY + 600, 1.0, 0, {}),             # only we caught it
        (me, DAY + 1200, 1.0, None, {}), (opp, DAY + 1200, 1.0, None, {}),     # its block is not in yet
        ("duel3/h1-vs-fastestFee", 0, 1.5, 1, {}),
    ])
    text, (r,) = report(con, [{"name": me, "policy": {"opponent": opp}}], ["duel3"], START, START + 2 * DAY)
    assert (r["n"], r["ours_on"], r["theirs_on"], r["only_us"], r["only_them"]) == (4, 3, 3, 1, 1)
    assert r["ours_cost"] == round(7 / 4 * 140, 1) and r["theirs_cost"] == round(7 / 4 * 140, 1)
    assert not r["wins"] and "0 of 1 duels won" in text                        # as dear as they are: not a win
    assert r["waiting"] == 1 and "1 bids still wait" in text and r["fallbacks"] == 1
    assert [(d["n"], d["lead"], d["wins"]) for d in r["days"]] == [(2, -1, False), (2, 1, False)]
    assert r["teams"]["duel3"]["wins"] and r["teams"]["duel3"]["saving"] == 0.25


def test_a_cheaper_race_level_on_time_is_won(tmp_path):
    me, opp = "final/h2-vs-core2", "bitcoin-core/target-2"
    con = race(tmp_path, [(me, 0, 1.0, 1, {}), (opp, 0, 1.5, 1, {})])
    text, (r,) = report(con, [{"name": me, "policy": {"opponent": opp}}], [], START, START + DAY)
    assert r["wins"] and r["lead"] == 0 and "1 of 1 duels won" in text and "Not final" not in text
