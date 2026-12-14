import math
import sqlite3

import numpy as np
import pandas as pd

from experiments.standings import strict_min
from model_a.duel import FINE_GRID, LIVE_FEATURES, RECIPES, WALL_GRID, chances, grid_of, train


def test_wall_grid_adds_points_just_above_whole_numbers():
    assert set(np.round(FINE_GRID, 9)) <= set(np.round(WALL_GRID, 9))
    for g in (1.0, 1.0025, 1.005, 1.01, 1.02, 1.03, 2.0, 2.02):
        assert np.isclose(WALL_GRID, g).any()
    assert grid_of(RECIPES["r14w"]) is WALL_GRID and grid_of(RECIPES["r14"]) is FINE_GRID


def synthetic_rows(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(LIVE_FEATURES))), columns=LIVE_FEATURES)
    # Half the blocks clear at exactly 1.0, half at 1.008: only a bid of 1.008 or more catches both.
    df["thr_next1"] = np.where(rng.random(n) < 0.5, 1.0, 1.008)
    df["log_thr_last"] = 0.0
    df["timestamp"] = 1_797_000_000 + np.arange(n) * 600
    return df


def test_wall_samples_let_the_model_see_steps_between_grid_points():
    rows = synthetic_rows()
    b = train(rows, 1, {**RECIPES["r14w"], "wall_per_row": 8}, int(rows.timestamp.max()), seed=0)
    X = rows[LIVE_FEATURES].to_numpy()[:20]
    grid = np.array([0.9, 1.0, 1.005, 1.01, 1.044])
    F = chances([b], X, np.zeros(len(X)), grid).mean(axis=0)
    assert (np.diff(F) >= 0).all()
    assert F[1] < 0.75 and F[3] > 0.9          # 1.0 catches about half, 1.01 nearly all


def test_strict_line_uses_the_25th_percentile_of_each_block():
    con = sqlite3.connect(":memory:")
    con.execute("create table blocks (height integer, weight integer, tx_count integer, fee_p25 real, fee_source text)")
    con.executemany("insert into blocks values (?,?,?,?,?)", [
        (101, 3_990_000, 3000, 2.0, "api"), (102, 3_990_000, 3000, 1.5, "api"), (103, 3_990_000, 3000, 1.2, "summary-raw")])
    assert strict_min(con, 100, 2) == 1.5
    assert math.isnan(strict_min(con, 100, 3))   # a raw block in the window: not scored


def test_scale_of_partial_power():
    from model_a.duel_policy import scale_of
    assert scale_of("opp", 2.0, 4.0) == 4.0
    assert scale_of("one", 2.0, 4.0) == 1.0
    assert abs(scale_of("opp^0.5", 2.0, 4.0) - 2.0) < 1e-12
    assert scale_of("opp^0.5", 9.0, float("nan")) == 3.0   # a missing quote falls back to our own 90% bid


def test_tune_floor_hits_target():
    import numpy as np
    from experiments.duel_sim_hist import tune_floor
    rng = np.random.default_rng(0)
    thr = np.exp(rng.normal(0.0, 1.0, 5000))
    base = thr * np.exp(rng.normal(0.0, 0.3, 5000))
    m = tune_floor(base, 1.0, thr, 0.8)
    assert abs(np.mean(np.maximum(1.0, base * m) >= thr) - 0.8) < 0.01


def test_live_scale_matches_replay():
    from live.contestants import scale_of as live_scale
    from model_a.duel_policy import scale_of
    for name in ("opp", "opp^0.75", "opp^0.5", "one", "self_g90"):
        for q in (0.5, 1.0, 2.7):
            assert abs(live_scale(name, 1.3, q) - scale_of(name, 1.3, q)) < 1e-12
    assert live_scale("opp^0.75", 1.3, None) == scale_of("opp^0.75", 1.3, float("nan"))
