import json
import math

import numpy as np
import pytest

from live.contestants import race_bid, race_so_far
from live.db import connect
from model_a.duel_policy import PRICES, Race, Rolling, chance_at, outlook, plan, replay_race, replay_rolling, way

GRID = np.round(np.exp(np.linspace(math.log(0.1), math.log(8), 60)), 4)


def market(n: int, seed: int = 0):
    """Curves, quotes and outcomes: cheap blocks at 0.17, dear ones at 1 to 3 sat/vB, each tip with its own odds."""
    rng = np.random.default_rng(seed)
    p_cheap = rng.uniform(0.4, 0.95, n)
    F = np.array([np.where(GRID >= 0.17, p + (1 - p) * np.clip((GRID - 0.9) / 2.1, 0, 1), 0.0) for p in p_cheap]).round(4)
    thr = np.where(rng.random(n) < p_cheap, 0.17, 0.9 + 2.1 * rng.random(n))
    q = rng.choice([1.0, 1.5, 2.0], n)
    return F, q, thr


def test_outlook_lists_the_bid_and_the_expected_lead_at_every_price():
    F, q, _ = market(5)
    bids, lead = outlook(GRID, F, q, 0.5)
    assert bids.shape == lead.shape == (5, len(PRICES))
    assert (np.diff(bids, axis=1) >= 0).all() and (np.diff(lead, axis=1) >= 0).all()      # dearer lateness, higher bids
    j = 40
    assert bids[2, j] == GRID[np.argmin(GRID - PRICES[j] * math.sqrt(q[2]) * F[2])]
    at = lambda g: F[2, np.searchsorted(GRID, g + 1e-9, side="right") - 1]
    assert math.isclose(lead[2, j], at(bids[2, j]) - at(q[2])) and math.isclose(chance_at(GRID, F, q)[2], at(q[2]))


def test_a_risk_weight_keeps_us_nearer_to_the_opponent():
    F, q, _ = market(60)
    bids, lead = outlook(GRID, F, q, 0.5, (0.0, 0.3))
    n = len(PRICES)
    assert bids.shape == (60, 2 * n) and np.array_equal(bids[:, :n], outlook(GRID, F, q, 0.5)[0])
    assert np.abs(lead[:, n:]).mean() < np.abs(lead[:, :n]).mean()                     # the score swings less
    assert way(n + 3, (0.0, 0.3)) == (PRICES[3], 0.3)
    g, a, lam = bids[7, n + 40], 0.3, PRICES[40] * math.sqrt(q[7])                     # by hand: gains x 0.7, losses x 1.3
    ahead = F[7] - chance_at(GRID, F, q)[7]
    assert g == GRID[np.argmin(GRID - lam * np.where(ahead > 0, 0.7, 1.3) * ahead)]


def decide(S=0, saved=0.0, left=200.0, n=200):
    F, q, thr = market(n)
    bids, lead = outlook(GRID, F, q, 0.5)
    thr = np.where(np.arange(n) < n - 1, thr, np.nan)
    i, log = plan(Race(), 1, bids, lead, q, thr, np.arange(n)[::-1], left, S, saved, 100.0, 0, 0.0)
    return i, log


def test_the_plan_pays_more_when_behind_and_less_when_the_saving_is_thin():
    prices = [decide(S=s)[0] for s in (-6, -2, 2, 6, 12)]
    assert prices == sorted(prices, reverse=True) and prices[0] > prices[-1]
    assert decide(S=0, saved=-120.0)[0] < decide(S=0, saved=0.0)[0]                # dearer than them so far: save
    assert decide(S=12)[1]["win"] > 0.99 > decide(S=-8, left=20.0)[1]["win"]


def test_a_losing_race_is_not_given_up():
    """Far behind with few blocks left, it still pays for reliability instead of cashing in on cheap bids."""
    hopeless, log = decide(S=-12, saved=5.0, left=8.0)
    assert log["win"] < 0.01 and hopeless >= decide(S=-4, saved=5.0, left=8.0)[0] > decide(S=12)[0]


@pytest.mark.parametrize("rolling", [False, True])
@pytest.mark.parametrize("risks", [(0.0,), (0.0, 0.1, 0.35)])
def test_live_race_bids_are_the_replays(tmp_path, risks, rolling):
    """The live contestant, fed block by block through the database, bids exactly what the simulator's replay bids."""
    k, n, first = 2, 150, 90
    F, q, thr_block = market(n + k)
    low = np.array([min(thr_block[i + 1:i + 1 + k]) for i in range(n)])              # lowest of the next k blocks
    F, q, pol = F[:n], q[:n], Race(half=40.0, back=70, risks=risks)
    heights, t0 = 900_000 + np.arange(n), 1_797_000_000
    left = np.maximum((n - np.arange(n)) * 1.0, 1.0)
    want = replay_race(pol, k, GRID, F, q, low, heights, left, first=first)
    if rolling:
        want = replay_rolling(Rolling(half=40.0, back=70, risks=risks, memory=20, ahead=15), k, GRID, F, q, low, heights, first=first)

    con = connect(tmp_path / "bids.sqlite")
    spec = {"name": "duel4/x", "policy": {"type": "race", "opponent": "them", "start": t0 + 600 * first, "end": t0 + 600 * n,
                                          "lookback": ["duel4/x", "duel3/x"], "half": 40, "back": 70, "risks": list(risks)}}
    if rolling:
        del spec["policy"]["start"], spec["policy"]["end"]
        spec["policy"] |= {"type": "rolling", "memory": 20, "ahead": 15}

    def put(i, name, bid, raw):
        con.execute("insert into bids (tip_height, tip_hash, contestant, version, horizon_k, bid_feerate, bid_at, status, raw_response)"
                    " values (?,?,?,?,?,?,?,?,?)", (int(heights[i]), f"h{i}", name, "v", k, float(bid), t0 + 600 * i + 5, "on_time", json.dumps(raw)))

    got = np.full(n, np.nan)
    for i in range(n):
        for bid_id, tip, bid in con.execute("select b.id, b.tip_height, b.bid_feerate from bids b left join scores s on s.bid_id = b.id"
                                            " where s.bid_id is null and b.tip_height + ? <= ?", (k, int(heights[i]))).fetchall():
            m = float(low[tip - 900_000])
            con.execute("insert into scores (bid_id, scored_at, min_threshold, on_time, quoted_cost) values (?,0,?,?,0)", (bid_id, m, int(bid >= m)))
        put(i, "them", q[i], {})
        put(i, "duel3/x", 0.5, {"F": F[i].tolist(), "opp_quote": float(q[i])})
        if i >= first:
            got[i], log = race_bid(con, spec, k, int(heights[i]), t0 + 600 * i, GRID, F[i], float(q[i]))
            put(i, "duel4/x", got[i], {"F": F[i].tolist(), "opp_quote": float(q[i]), "expected_lead": log["expected_lead"]})
    assert np.allclose(got[first:], want[first:])
    state = race_so_far(con, "duel4/x", "them", k, t0 + 600 * first)
    done = np.arange(first, n - k)
    assert state["S"] == int(sum((want[done] >= low[done]).astype(int) - (q[done] >= low[done]).astype(int)))
    assert math.isclose(state["saved"], float(np.sum(q[first:] - want[first:]))) and state["waiting"] == k


def test_a_fallback_bid_in_the_lookback_is_skipped(tmp_path):
    from live.contestants import recent_tips
    con = connect(tmp_path / "bids.sqlite")
    F, q, _ = market(3)
    for i, (name, raw) in enumerate([("duel3/x", {"F": F[0].tolist(), "opp_quote": 1.0}), ("duel3/x", {"fallback": "opponent quote"}),
                                     ("duel2/x", {"F": F[2].tolist(), "opp_quote": 2.0})]):
        con.execute("insert into bids (tip_height, tip_hash, contestant, version, horizon_k, bid_feerate, bid_at, status, raw_response)"
                    " values (?,?,?,'v',1,1.0,0,'on_time',?)", (10 + i, f"t{i}", name, json.dumps(raw)))
    rows = recent_tips(con, ["duel3/x", "duel2/x"], 1, 13, GRID, Race())
    assert [(r[0], r[2]) for r in rows] == [(10, 1.0), (12, 2.0)] and all(math.isnan(r[1]) for r in rows)


def test_a_rolling_bid_does_not_depend_on_bids_older_than_its_memory():
    F, q, thr = market(160)
    h, pol = 900_000 + np.arange(160), Rolling(back=40, memory=30, ahead=15)
    whole = replay_rolling(pol, 1, GRID, F, q, thr, h, first=40)
    behind = np.where((np.arange(160) >= 60) & (np.arange(160) < 90), 0.11, q)         # another opponent for a while
    other = replay_rolling(pol, 1, GRID, F, behind, thr, h, first=40)
    assert not np.allclose(whole[60:100], other[60:100])
    # Once those tips are out of both the memory and the look back, only our own later bids can differ, and they settle.
    assert np.allclose(whole[-10:], other[-10:])


def test_every_contestant_that_bids_for_the_page_has_no_end():
    from live.contestants import SPEC
    specs = {c["name"]: c for c in json.loads(SPEC.read_text())["contestants"]}
    steady = [c for n, c in specs.items() if n.startswith("steady/")]
    assert len(steady) == 5 and all(c["policy"]["type"] == "rolling" and "end" not in c["policy"] for c in steady)
    assert all(not c.get("enabled", True) for n, c in specs.items() if n.startswith("final/"))
