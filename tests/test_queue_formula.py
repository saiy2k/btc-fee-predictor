import json
import math

import numpy as np

from core.features import History
from core.mempool import FEE_BUCKETS
from model_a import queue_formula as qf
from model_a import stage2
from model_a.duel import WALL_GRID


def test_chance_follows_the_queue_the_arrivals_and_the_horizon():
    q = np.array([0.0, 0.4, 0.8, 1.2, 3.0])
    slow, fast = (qf.chance(q, np.full(5, r), 1) for r in (0.02, 0.1))
    assert (np.diff(slow) <= 0).all() and (np.diff(fast) <= 0).all()      # a longer queue never helps
    assert (slow >= fast).all()                                           # nor do faster arrivals
    for k in (2, 3):
        assert (qf.chance(q, np.full(5, 0.05), k) >= qf.chance(q, np.full(5, 0.05), k - 1) - 0.02).all()


def test_without_its_doubts_the_chance_is_a_block_coming_before_the_queue_fills(monkeypatch):
    monkeypatch.setattr(qf, "Q_ERR", 0.0)
    monkeypatch.setattr(qf, "R_ERR", 0.0)
    q, r = np.array([0.5, 0.0, 0.8, 1.0]), np.array([0.04, 0.03, 0.02, 0.02])
    minutes = np.array([10.0, 30.0, 5.0, 0.0])                             # until each queue reaches 0.9 MvB
    assert np.allclose(qf.chance(q, r, 1), 1 - np.exp(-minutes / 10), atol=0.005)
    monkeypatch.undo()
    # With them it is less sure of itself, in both directions.
    assert 0.5 < qf.chance(q, r, 1)[0] < 1 - math.exp(-1) and 0.05 < qf.chance(q, r, 1)[3] < 0.5


def history(per_minute: dict[float, float], start: dict[float, float], minutes: int = 90) -> History:
    """A live-like History: one 4 MWU block at the end, and a queue growing steadily in some buckets."""
    n = len(FEE_BUCKETS)
    vb = np.zeros((minutes, n))
    for f, v in start.items():
        vb[:, FEE_BUCKETS.index(f)] += v
    for f, v in per_minute.items():
        vb[:, FEE_BUCKETS.index(f)] += v * np.arange(minutes)
    t0 = 1_797_000_000
    taken = t0 + 60 * np.arange(minutes)
    ts = int(taken[-1])
    blocks = {"height": np.array([900_000]), "timestamp": np.array([ts]), "weight": np.array([4_000_000]),
              "tx_count": np.array([3000]), "fee_p50": np.array([1.0]), "fee_p90": np.array([2.0]),
              "threshold": np.array([0.2]), "clean": np.array([True])}
    return History(blocks, taken, vb.sum(axis=1).astype(np.int64), vb.astype(np.int64), now=ts + 5)


def test_levels_read_the_queue_left_after_the_tip_and_the_hourly_rate():
    h = history(per_minute={1.0: 10_000, 0.1: 40_000}, start={2.0: 300_000, 0.1: 2_000_000})
    s = h.snapshot_index(900_000)
    q, r = qf.levels(h, 0, s)
    e = {g: int(np.argmin(np.abs(qf.EDGES - g))) for g in (0.1, 0.2, 1.0, 2.0)}
    grown = s * 10_000                                                       # what arrived at 1 sat/vB by then
    assert math.isclose(q[e[2.0]], 0.0)                                      # the tip took the 0.3 MvB above 2
    assert math.isclose(q[e[1.0]], max(0, 300_000 + grown - 1_000_000) / 1e6, abs_tol=1e-9)
    assert math.isclose(r[e[1.0]], 0.010, rel_tol=1e-6) and math.isclose(r[e[2.0]], 0.0)
    assert math.isclose(r[e[0.1]], 0.050, rel_tol=1e-6) and math.isclose(r[e[0.2]], 0.010, rel_tol=1e-6)


def test_mix_averages_above_the_split_and_keeps_the_models_shape_below():
    grid = WALL_GRID
    F = np.clip((np.log(grid) - math.log(0.1)) / 6, 0, 1)[None]
    lv = np.zeros((1, 2, len(qf.EDGES)))
    lv[0, 0] = np.linspace(1.5, 0, len(qf.EDGES))
    lv[0, 1] = np.linspace(0.08, 0.001, len(qf.EDGES))
    M, P = qf.mix(F, lv, grid, 1, 0.6)[0], qf.curve(lv, grid, 1)[0]
    j = int(np.searchsorted(grid, qf.SPLIT))
    assert (np.diff(M) >= -1e-12).all() and M.min() >= 0 and M.max() <= 1
    assert np.allclose(M[j:], np.maximum.accumulate(0.4 * F[0, j:] + 0.6 * P[j:]))
    assert np.allclose(M[1:j] / M[j], F[0, 1:j] / F[0, j])
    assert np.allclose(qf.mix(F, lv, grid, 1, 0.0)[0], F[0])


def test_bucket_shares_follow_where_cheapest_seats_fell():
    grid = WALL_GRID
    at = lambda g: int(np.argmin(np.abs(grid - g)))
    thr = np.array([1.0, 1.0, 1.0, 1.005, 1.1, 1.5, math.nan])
    s = qf.bucket_shares(thr, grid)
    assert math.isclose(s[at(1.0)], 3 / 8)                                    # 5 seats in the bucket from 1.0 to 1.2, and 3 spread evenly
    assert 4 / 8 < s[at(1.005)] < 4.2 / 8 and s[at(1.1613)] > 7 / 8
    inside = lambda lo, hi: s[(grid >= lo - 1e-9) & (grid < hi - 1e-9)]
    assert all((np.diff(inside(a, b)) >= 0).all() for a, b in zip(qf.EDGES, qf.EDGES[1:]))
    assert np.allclose(inside(0.5, 0.6), np.log(grid[(grid >= 0.5) & (grid < 0.6)] / 0.5) / math.log(0.6 / 0.5))   # nothing fell here


def test_with_bucket_shares_the_chance_jumps_where_the_seats_are():
    grid = WALL_GRID
    lv = np.zeros((1, 2, len(qf.EDGES)))
    lv[0, 0] = np.where(qf.EDGES <= 1.0, 1.5, 0.2)                            # over a block waits between 1.0 and 1.2
    lv[0, 1] = 0.01
    even, real = (qf.curve(lv, grid, 1, s)[0] for s in (None, qf.bucket_shares(np.array([1.0] * 30 + [1.1] * 10), grid)))
    j = int(np.searchsorted(grid, 1.0))
    below, top = even[j - 1], even[int(np.searchsorted(grid, 1.2))]
    assert math.isclose(even[j], below, abs_tol=1e-9) and top - below > 0.5   # evenly: at 1.0 no better than just below it
    assert math.isclose(real[j], below + (top - below) * 30 / 43, abs_tol=1e-6)
    assert (np.diff(real) >= -1e-12).all() and np.allclose(real[grid >= 1.2], even[grid >= 1.2]) and np.allclose(real[:j], even[:j])


def proj(p10, med=0.2):
    return {**{f"p10_{i}": p10 for i in (1, 2, 3)}, **{f"med_{i}": med for i in (1, 2, 3)}, "n_blocks": 8}


def test_landing_curve_spreads_stage_1s_cheap_chance_around_the_projected_seat():
    grid = WALL_GRID
    F1 = np.where(grid < 0.2, 0.3, np.where(grid < 1.0, 0.7, 0.95))
    past = [stage2.landing(0.160 * (1 + d), proj(0.160), 1) for d in (-0.004, 0.0, 0.0, 0.002, 0.01)]
    assert all(p is not None for p in past) and stage2.landing(1.2, proj(0.160), 1) is None
    F2 = stage2.land(F1, grid, proj(0.168), 1, past)
    j = int(np.searchsorted(grid, stage2.split_of(0.168)))
    assert (np.diff(F2) >= 0).all() and np.array_equal(F2[j:], F1[j:])      # untouched above the cheap camp
    at = lambda g: F2[int(np.searchsorted(grid, g))]
    assert at(0.160) < 0.1 and at(0.172) > 0.6                              # it turns where this tip's seat is
    assert np.array_equal(stage2.land(F1, grid, proj(1.0), 1, past), F1)    # no cheap camp in sight: stage 1's


def test_saved_stage_2_averages_in_the_landings_only_if_its_file_has_them(tmp_path):
    grid = WALL_GRID
    F1 = np.clip(np.log(grid / 0.1) / 5, 0.01, 0.99)
    X = stage2.design(F1, grid, proj(0.168), 1)
    y = (grid >= 0.17).astype(float)
    m = stage2.fit(np.vstack([X, X]), np.concatenate([y, y]))
    stage2.save(m, tmp_path / "a.json", k=1)
    stage2.save(m, tmp_path / "b.json", k=1, landings=[0.0, 0.004])
    a, b = (stage2.Saved(json.loads((tmp_path / f).read_text())) for f in ("a.json", "b.json"))
    plain = stage2.apply(a, F1, grid, proj(0.168), 1, a.landings)
    assert np.allclose(plain, stage2.apply(m, F1, grid, proj(0.168), 1), atol=1e-9)
    both = stage2.apply(b, F1, grid, proj(0.168), 1, b.landings)
    want = np.maximum.accumulate((m.predict_proba(X)[:, 1] + stage2.land(F1, grid, proj(0.168), 1, [0.0, 0.004])) / 2)
    assert np.allclose(both, want, atol=1e-9)
