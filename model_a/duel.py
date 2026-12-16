"""CDF models for the duels with mempool.space and Bitcoin Core, trained and walked forward day by day.

A CDF model answers "what is the chance a bid of g sat/vB is on time within k blocks?" for every g
on a grid (docs/training-log.md, section 3). This module holds the recipes, trains one on the rows
known before a moment, and walks a recipe forward through history one UTC day at a time, as the live
board does: each day is bid by a model trained only on labels known before that day began.

    from model_a.duel import RECIPES, walk
    w = walk(k=1, recipe="r14", start="2026-12-08")    # cached in experiments/results/walk_*.npz
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from core.features import FEATURE_NAMES
from model_a import queue_formula
from model_a.models import DEFAULT_LGB, GRID
from model_a.wide import PENDING_LEVELS, PHYSICS_NAMES, load_wide

DAY = 86400
RESULTS = Path(__file__).resolve().parent.parent / "experiments" / "results"
# The cheap camp sits at 0.12-0.2 sat/vB, so the grid is fine there (as the 14 Dec run's 6-block model).
FINE_GRID = np.unique(np.round(np.concatenate([GRID, np.linspace(0.1, 0.2, 101)]), 9))
# Just above whole numbers. A block full of "1 sat/vB" transactions has its cheapest seat anywhere from
# 1.000 to about 1.03 (wallets round sizes up): 7% of blocks since height 970,000 fell between 1.0 and
# 1.044, two neighbouring points of the fine grid, and as many sat at exactly 1.0.
WALLS = np.array([n * (1 + d) for n in (1, 2, 3, 4, 5) for d in (0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03)])
WALL_GRID = np.unique(np.round(np.concatenate([FINE_GRID, WALLS]), 9))
LIVE_FEATURES = FEATURE_NAMES + [n for n in PHYSICS_NAMES if not n.endswith("_180")]

# The queue at each feerate level, arrival rates and the queue projected a few minutes ahead: all
# computed from the same johoe snapshot by model_a.wide.snapshot_inputs, live and in training.
QUEUE_FEATURES = [*[f"log_pending_{lv}" for lv in PENDING_LEVELS], *[f"log_inflow_1plus_{m}" for m in (30, 60)],
                  *[f"log_inflow_all_{m}" for m in (30, 60)], *[f"log_proj_fee_{w}m_abs" for w in (5, 10, 20)],
                  "log_inflow_2plus_60", "log_inflow_5plus_60"]
# Longer block windows (how often recent blocks were cheap, the camps' levels, streaks). Live these need
# more blocks than the collector keeps, so they are tried on history first.
REGIME_FEATURES = ["cheap_share_12", "cheap_share_36", "cheap_share_144", "cheap_share_432", "mid_share_36",
                   "mid_share_144", "log_cheap_level_p50_144", "log_cheap_level_p90_144", "log_prem_level_p50_36",
                   "log_prem_level_p90_36", "tip_cheap", "streak_same_camp", "log_min_since_cheap",
                   "log_q10_36_rel", "log_q50_36_rel", "log_q90_36_rel", "log_max_12_rel", "log_min_12_rel"]

_BASE = {"features": LIVE_FEATURES, "half_life": 4.0, "rounds": 300, "per_row": 12, "params": {},
         "grid": "fine", "era": "2026"}
RECIPES: dict[str, dict] = {
    # The 14 Dec run's live recipe (its round 9-10 winner), on the fine grid.
    "r14": _BASE,
    "r14q": {**_BASE, "features": LIVE_FEATURES + QUEUE_FEATURES},
    "r14r": {**_BASE, "features": LIVE_FEATURES + REGIME_FEATURES},
    "r14qr": {**_BASE, "features": LIVE_FEATURES + QUEUE_FEATURES + REGIME_FEATURES},
    "r14_hl2": {**_BASE, "half_life": 2.0},
    "r14_hl8": {**_BASE, "half_life": 8.0},
    "r14_big": {**_BASE, "rounds": 600, "per_row": 24, "params": {"num_leaves": 31, "learning_rate": 0.03}},
    # The wall grid, and 4 extra training bids per row at the walls (whole numbers and just above), so the
    # trees can split between 1.000, 1.005 and 1.01. Chosen without looking at the labels: no bias.
    "r14w": {**_BASE, "grid": "wall", "wall_per_row": 4},
    "r14w_hl6": {**_BASE, "grid": "wall", "wall_per_row": 4, "half_life": 6.0},
    "r14w_hl8": {**_BASE, "grid": "wall", "wall_per_row": 4, "half_life": 8.0},
    "r14wq": {**_BASE, "grid": "wall", "wall_per_row": 4, "features": LIVE_FEATURES + QUEUE_FEATURES},
    # r14w_hl8 plus 4 training bids per row in the cheap camp (0.12-0.25 sat/vB), where the fine grid has
    # 0.001 steps but uniform samples are too sparse for the trees to split between 0.149 and 0.153.
    "r14wc_hl8": {**_BASE, "grid": "wall", "wall_per_row": 4, "cheap_per_row": 4, "half_life": 8.0},
}
# The same trained models, their curves averaged with the queue formula's (model_a/queue_formula.py): no
# models of their own, only a base recipe and the formula's weight. "share_days": inside johoe's buckets the
# formula follows where cheapest seats fell in the last so many days before the walk starts (its bucket_shares).
MIXED: dict[str, dict] = {"r14w_hl8_q": {"base": "r14w_hl8", "weight": queue_formula.WEIGHT},
                          "r14w_hl8_b": {"base": "r14w_hl8", "weight": queue_formula.WEIGHT, "share_days": 50}}


def grid_of(recipe: dict) -> np.ndarray:
    return {"fine": FINE_GRID, "wall": WALL_GRID}.get(recipe["grid"], GRID)


def known_before(df: pd.DataFrame, t: int, k: int) -> pd.DataFrame:
    """Rows whose k-block label was known before time t (latest header time up to N+k, as on the scoreboard)."""
    lab = df[f"label_ts{k}"]
    rows = df[(lab >= 0) & (lab < t) & df[f"thr_next{k}"].notna()]
    return rows[np.isfinite(rows[f"thr_next{k}"])]


def train(rows: pd.DataFrame, k: int, recipe: dict, ref_ts: int, seed: int) -> lgb.Booster:
    """A classifier for "is a bid of g on time?", g entered as log g and log g minus the last threshold."""
    rng = np.random.default_rng(seed)
    feats = recipe["features"]
    thr = rows[f"thr_next{k}"].to_numpy()
    age = (ref_ts - rows.timestamp.to_numpy()) / DAY
    w = 0.5 ** (np.clip(age, 0, None) / recipe["half_life"]) if recipe["half_life"] else np.ones(len(rows))
    X = rows[feats].to_numpy()
    last = rows["log_thr_last"].to_numpy()
    n_per = recipe["per_row"]
    rel = rng.uniform(-4.0, 4.0, size=(len(X), n_per))
    logg = last[:, None] + rel
    if recipe.get("wall_per_row"):
        pts = np.log(np.concatenate([WALLS, np.arange(1.0, 6.0)]))
        logg = np.concatenate([logg, rng.choice(pts, size=(len(X), recipe["wall_per_row"]))], axis=1)
        rel = logg - last[:, None]
        n_per = logg.shape[1]
    if recipe.get("cheap_per_row"):
        extra = rng.uniform(np.log(0.12), np.log(0.25), size=(len(X), recipe["cheap_per_row"]))
        logg = np.concatenate([logg, extra], axis=1)
        rel = logg - last[:, None]
        n_per = logg.shape[1]
    Xa = np.column_stack([np.repeat(X, n_per, axis=0), logg.ravel(), rel.ravel()])
    ya = (np.exp(logg) >= thr[:, None]).ravel().astype(float)
    p = {"objective": "binary", "verbose": -1, "seed": seed, "num_threads": 4,
         "monotone_constraints": [0] * len(feats) + [1, 1], **DEFAULT_LGB, **recipe["params"]}
    return lgb.train(p, lgb.Dataset(Xa, ya, weight=np.repeat(w, n_per)), recipe["rounds"])


def chances(boosters: list, X: np.ndarray, log_last: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Chance each grid bid is on time, per row: (rows, grid), made non-decreasing in g."""
    lg = np.log(grid)
    J = len(grid)
    Xq = np.column_stack([np.repeat(X, J, axis=0), np.tile(lg, len(X)), (lg[None, :] - log_last[:, None]).ravel()])
    F = np.mean([b.predict(Xq) for b in boosters], axis=0).reshape(len(X), J)
    return np.maximum.accumulate(F, axis=1)


def _key(k: int, recipe_name: str, start: int, end: int, seeds: tuple, data_end: int) -> str:
    r = json.dumps(RECIPES[recipe_name], sort_keys=True, default=str)
    h = hashlib.sha1(f"{k}|{r}|{start}|{end}|{seeds}|{data_end}".encode()).hexdigest()[:10]
    return f"walk_{recipe_name}_h{k}_{h}"


def utc(day: str) -> int:
    return int(dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.UTC).timestamp())


def queue_levels(heights: np.ndarray) -> np.ndarray:
    """queue_formula.levels for each of these 2026 tips, from the tables on disk: (len(heights), 2, edges)."""
    from model_a.dataset import ERAS, load_history
    h = load_history(max(ERAS["2026"].start_height, int(np.min(heights)) - 12), None)
    return np.array([queue_formula.levels(h, h.index(int(x)), h.snapshot_index(int(x))) for x in heights])


def walk(k: int, recipe: str = "r14", start: str = "2026-10-18", end: int | None = None, seeds: tuple = (0,),
         df: pd.DataFrame | None = None, cache: bool = True) -> dict:
    """Bid every 2026 row from `start` to `end` with a model retrained at the start of each UTC day.

    Returns {"height", "timestamp", "thr" (label), "label_ts", "grid", "F"} as arrays, cached on disk; and the
    "shares" of a mixed recipe that uses them."""
    if recipe in MIXED:
        m = MIXED[recipe]
        w = walk(k, m["base"], start, end, seeds, df, cache)
        shares = None
        if "share_days" in m:
            rows = known_before(load_wide(unseal=True) if df is None else df, utc(start), k)
            rows = rows[(rows.era == "2026") & (rows.timestamp >= utc(start) - m["share_days"] * DAY)]
            shares = queue_formula.bucket_shares(rows[f"thr_next{k}"].to_numpy(), w["grid"])
        F = queue_formula.mix(w["F"].astype(float), queue_levels(w["height"]), w["grid"], k, m["weight"], shares)
        return {**w, "F": F.astype(np.float32), **({} if shares is None else {"shares": shares})}
    df = load_wide(unseal=True) if df is None else df
    rec = RECIPES[recipe]
    df = df[df.era == rec["era"]] if rec.get("era") else df
    t0 = utc(start)
    t1 = int(df.timestamp.max()) + 1 if end is None else end
    # A fixed end gives the same rows and labels whatever data arrived since, so it keeps its cache.
    path = RESULTS / (_key(k, recipe, t0, t1, seeds, 0 if end is not None else int(df.timestamp.max())) + ".npz")
    if cache and path.exists():
        z = np.load(path)
        return {n: z[n] for n in z.files}
    grid = grid_of(rec)
    parts = []
    for day0 in range(t0 // DAY * DAY, t1, DAY):
        today = df[(df.timestamp >= day0) & (df.timestamp < min(day0 + DAY, t1))]
        if today.empty:
            continue
        rows = known_before(df, day0, k)
        boosters = [train(rows, k, rec, day0, s) for s in seeds]
        F = chances(boosters, today[rec["features"]].to_numpy(), today["log_thr_last"].to_numpy(), grid)
        parts.append((today, F))
    today = pd.concat([p[0] for p in parts])
    out = {"height": today.height.to_numpy(), "timestamp": today.timestamp.to_numpy(),
           "thr": today[f"thr_next{k}"].to_numpy(), "label_ts": today[f"label_ts{k}"].to_numpy(),
           "grid": grid, "F": np.concatenate([p[1] for p in parts]).astype(np.float32)}
    if cache:
        RESULTS.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **out)
    return out
