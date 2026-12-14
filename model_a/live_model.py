"""Train the next-block model for the live board, and set its knob from days it never trained on.

    uv run python -m model_a.live_model            # next block: writes models/model_a_h1/
    uv run python -m model_a.live_model --k 6      # within 6 blocks: writes models/model_a_h6/

The live bidder is the round-9 contestant (docs/training-log.md): the CDF curve on the 22 core
inputs plus the queue physics a 2-hour feed allows, a 4-day half-life, retrained daily, three seeds averaged.

It follows the scoreboard's daily protocol: lambda (the price of being on time) comes from the last
KNOB_DAYS days, each bid by a model trained only on what was known before that day; then the live
model is trained on everything known now. The same days set the margin of the "last block x margin"
rival that races it live. Rows from the sealed test period (15 November - 8 December) are used as
training data only: no score is computed there.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from core.features import FEATURE_NAMES
from model_a.models import DEFAULT_LGB, GRID
from model_a.walkforward import DAY, TARGET, Bids, outcome, tune
from model_a.wide import PHYSICS_NAMES, load_wide

MODELS = Path(__file__).resolve().parent.parent / "models"
# Horizon 6 bids finer in the cheap camp, where nearly all its bids land (docs/training-log.md).
GRIDS = {1: GRID, 6: np.unique(np.round(np.concatenate([GRID, np.linspace(0.1, 0.2, 101)]), 9))}
RIVALS = {1: "thr_last", 6: "min6"}     # the rule each horizon's model races live: last block / lowest of 6, x margin
FEATURES = FEATURE_NAMES + [n for n in PHYSICS_NAMES if not n.endswith("_180")]
SEEDS = (0, 1, 2)
HALF_LIFE = 4
ROUNDS = 300
PER_ROW = 12
KNOB_DAYS = 3


def train_one(train, seed, half_life, ref_ts, k=1):
    rng = np.random.default_rng(seed)
    thr = train[f"thr_next{k}"].to_numpy()
    age = (ref_ts - train.timestamp.to_numpy()) / DAY
    w = 0.5 ** (np.clip(age, 0, None) / half_life)
    X = train[FEATURES].to_numpy()
    last = train["log_thr_last"].to_numpy()
    rel = rng.uniform(-4.0, 4.0, size=(len(X), PER_ROW))
    logg = last[:, None] + rel
    Xa = np.column_stack([np.repeat(X, PER_ROW, axis=0), logg.ravel(), rel.ravel()])
    ya = (np.exp(logg) >= thr[:, None]).ravel().astype(float)
    p = {"objective": "binary", "verbose": -1, "seed": seed,
         "monotone_constraints": [0] * len(FEATURES) + [1, 1], **DEFAULT_LGB}
    return lgb.train(p, lgb.Dataset(Xa, ya, weight=np.repeat(w, PER_ROW)), ROUNDS)


def chances(boosters, X: np.ndarray, log_last: np.ndarray, grid: np.ndarray = GRID) -> np.ndarray:
    """Chance each bid on the grid is on time, for every row: (rows, grid)."""
    lg = np.log(grid)
    J = len(grid)
    Xq = np.column_stack([np.repeat(X, J, axis=0), np.tile(lg, len(X)), (lg[None, :] - log_last[:, None]).ravel()])
    F = np.mean([b.predict(Xq) for b in boosters], axis=0).reshape(len(X), J)
    return np.maximum.accumulate(F, axis=1)


def _known_before(df, t, k=1):
    rows = df[(df[f"label_ts{k}"] >= 0) & (df[f"label_ts{k}"] < t) & df[f"thr_next{k}"].notna()]
    return rows[np.isfinite(rows[f"thr_next{k}"])]


def main(k: int = 1) -> None:
    """Daily protocol, as on the scoreboard: for each of the last KNOB_DAYS days, a model trained on what was
    known before that day bids through it; lambda is the knob that would have put 76% of those bids on time.
    The live model is then trained on everything known now."""
    grid, y, out = GRIDS[k], f"thr_next{k}", MODELS / f"model_a_h{k}"
    df = load_wide(unseal=True)
    df = df[(df.era == "2026")]
    newest = int(df.timestamp.max())
    today = newest // DAY * DAY
    days = [today - d * DAY for d in range(KNOB_DAYS, -1, -1)]          # 3 full days and today so far
    parts, Fs = [], []
    for start in days:
        day_rows = df[(df.timestamp >= start) & (df.timestamp < start + DAY) & df[y].notna()]
        if day_rows.empty:
            continue
        boosters = [train_one(_known_before(df, start, k), s, HALF_LIFE, start, k) for s in SEEDS]
        Fs.append(chances(boosters, day_rows[FEATURES].to_numpy(), day_rows["log_thr_last"].to_numpy(), grid))
        parts.append(day_rows)
    knob = pd.concat(parts)
    F = np.concatenate(Fs)
    bids = Bids("curve", B=np.tile(grid, (len(knob), 1)), F=F)
    thr = knob[y].to_numpy()
    lam = tune(bids, thr, TARGET)
    margin = tune(Bids("margin", base=knob[RIVALS[k]].to_numpy()), thr, TARGET)
    model_out = outcome(bids.at(lam), thr)
    rule_out = outcome(knob[RIVALS[k]].to_numpy() * margin, thr)

    train = _known_before(df, newest + 1, k)
    boosters = [train_one(train, s, HALF_LIFE, newest, k) for s in SEEDS]
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("seed*.txt"):
        old.unlink()
    for s, b in zip(SEEDS, boosters):
        b.save_model(str(out / f"seed{s}.txt"))
    meta = {"version": f"cdf-h{k}-{time.strftime('%Y%m%d%H', time.gmtime(newest))}-hl{HALF_LIFE}-daily",
            "horizon": k, "features": FEATURES, "grid": grid.tolist(), "lam": lam, "rival": RIVALS[k],
            "rival_margin": margin, "target": TARGET, "half_life_days": HALF_LIFE, "train_rows": len(train),
            "trained_until": newest, "knob_rows": len(knob), "knob_from": days[0], "knob_to": newest,
            "knob_model": model_out, "knob_rule": rule_out}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("features", "grid")}, indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1, choices=sorted(GRIDS))
    main(ap.parse_args().k)
