"""Train the next-block model for the live board, and set its knob from days it never trained on.

    uv run python -m model_a.live_model            # writes models/model_a_h1/

The live bidder is the round-5 contestant (docs/training-log.md): the CDF curve on the 22 core
inputs plus the queue physics a 2-hour feed allows, a two-week half-life, three seeds averaged.

It trains on every row whose answer was known by CUTOFF (the newest data minus KNOB_DAYS), then
bids on the KNOB_DAYS after it, which it has not seen, and picks lambda (the price of being on time)
that would have put 76% of those bids on time. The same days set the margin of the
"last block x margin" rival that races it live. This reads rows from the sealed test period as
training data only: no score is computed there.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from core.features import FEATURE_NAMES
from model_a.models import DEFAULT_LGB, GRID, recency_weights
from model_a.walkforward import DAY, TARGET, Bids, outcome, tune
from model_a.wide import PHYSICS_NAMES, load_wide

OUT = Path(__file__).resolve().parent.parent / "models" / "model_a_h1"
FEATURES = FEATURE_NAMES + [n for n in PHYSICS_NAMES if not n.endswith("_180")]
SEEDS = (0, 1, 2)
HALF_LIFE = 14
ROUNDS = 300
PER_ROW = 12
KNOB_DAYS = 3


def train_one(train, seed, half_life, ref_ts):
    rng = np.random.default_rng(seed)
    thr = train["thr_next1"].to_numpy()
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


def main() -> None:
    df = load_wide(unseal=True)
    df = df[(df.era == "2026")]
    newest = int(df.timestamp.max())
    cutoff = newest - KNOB_DAYS * DAY
    train = df[(df.label_ts1 >= 0) & (df.label_ts1 < cutoff) & df.thr_next1.notna()]
    train = train[np.isfinite(train.thr_next1)]
    knob = df[(df.timestamp >= cutoff) & df.thr_next1.notna()]
    boosters = [train_one(train, s, HALF_LIFE, cutoff) for s in SEEDS]
    F = chances(boosters, knob[FEATURES].to_numpy(), knob["log_thr_last"].to_numpy())
    bids = Bids("curve", B=np.tile(GRID, (len(knob), 1)), F=F)
    thr = knob.thr_next1.to_numpy()
    lam = tune(bids, thr, TARGET)
    margin = tune(Bids("margin", base=knob.thr_last.to_numpy()), thr, TARGET)
    model_out = outcome(bids.at(lam), thr)
    rule_out = outcome(knob.thr_last.to_numpy() * margin, thr)
    OUT.mkdir(parents=True, exist_ok=True)
    for s, b in zip(SEEDS, boosters):
        b.save_model(str(OUT / f"seed{s}.txt"))
    meta = {"version": f"cdf-h1-{time.strftime('%Y%m%d', time.gmtime(cutoff))}-grid2", "features": FEATURES,
            "grid": GRID.tolist(), "lam": lam, "rival_margin": margin, "target": TARGET,
            "train_rows": len(train), "trained_until": cutoff, "knob_rows": len(knob),
            "knob_from": cutoff, "knob_to": newest, "knob_model": model_out, "knob_rule": rule_out}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("features", "grid")}, indent=1))


if __name__ == "__main__":
    main()
