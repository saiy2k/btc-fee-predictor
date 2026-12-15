"""Is the queue formula (model_a/queue_formula.py) worth mixing into the trained model? Two months of history.

Every 2026 block from 18 October to 13 December, the model's curves walked forward day by day (two seeds
averaged). The formula has nothing to train. Three figures per mix: the log loss of the chances, every price
region counted the same; and the cost at a fixed on-time rate, as in experiments/scoreboard2.py, over the
whole stretch and over each half, so a gain has to show up twice.

    uv run python -m experiments.formula_eval [--weights 0,0.3,0.5,0.6,0.7,0.85,1] [--k 1,2,3]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.scoreboard2 import END, START, TARGETS
from model_a import queue_formula
from model_a.duel import queue_levels, utc, walk
from model_a.walkforward import Bids, tune

OUT = Path(__file__).resolve().parent / "results" / "formula_eval.json"
MIDDLE = utc("2026-11-15")
REGIONS = (0.1, 0.13, 0.16, 0.2, 0.3, 0.6, 0.99, 1.06, 1.3, 2.01, 3.1, 6, 12, 60.001)
PRICES = (0.2, 0.3, 0.5, 1.0, 1.2, 2.0, 3.0, 5.0)


def region_loss(F: np.ndarray, grid: np.ndarray, thr: np.ndarray) -> float:
    """Log loss per price region, summed, so the fine cheap grid does not drown out the rest."""
    tot = 0.0
    for lo, hi in zip(REGIONS, REGIONS[1:]):
        g = np.flatnonzero((grid >= lo) & (grid < hi))
        p = np.clip(F[:, g], 1e-4, 1 - 1e-4)
        tot += float(-np.where(grid[None, g] >= thr[:, None], np.log(p), np.log(1 - p)).mean())
    return tot


def score(k: int, F: np.ndarray, grid: np.ndarray, thr: np.ndarray, ts: np.ndarray) -> dict:
    out = {"loss": region_loss(F, grid, thr)}
    for name, sel in (("all", ts > 0), ("first", ts < MIDDLE), ("second", ts >= MIDDLE)):
        bids = Bids("curve", B=np.broadcast_to(grid, F[sel].shape), F=F[sel])
        out[name] = {f"{t:.2f}": float(bids.at(tune(bids, thr[sel], t)).mean() * 140) for t in TARGETS[k]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="0,0.3,0.5,0.6,0.7,0.85,1")
    ap.add_argument("--k", default="1,2,3")
    a = ap.parse_args()
    rows = []
    for k in (int(x) for x in a.k.split(",")):
        ws = [walk(k, "r14w_hl8", start=START, end=END, seeds=(s,)) for s in (0, 1)]
        w, ok = ws[0], np.isfinite(ws[0]["thr"])
        F = np.mean([x["F"][ok].astype(float) for x in ws], axis=0)
        grid, thr, ts, lv = w["grid"], w["thr"][ok], w["timestamp"][ok], queue_levels(w["height"][ok])
        print(f"\n== within {k}: {len(thr)} blocks; loss, then cost (sats) at {', '.join(f'{t:.0%}' for t in TARGETS[k])}"
              " on time: all | first half | second half ==")
        for weight in (float(x) for x in a.weights.split(",")):
            r = score(k, queue_formula.mix(F, lv, grid, k, weight), grid, thr, ts)
            rows.append({"k": k, "weight": weight, **r})
            print(f"formula {weight:4.0%} {r['loss']:8.3f}" + "".join(
                f"{r[p][f'{t:.2f}']:8.1f}" for p in ("all", "first", "second") for t in TARGETS[k]), flush=True)
        P = queue_formula.curve(lv, grid, k)
        print("log loss at one price, formula / model / knowing only the on-time rate:")
        for g in PRICES:
            j = int(np.argmin(np.abs(grid - g)))
            y = grid[j] >= thr
            ll = lambda p: float(-np.where(y, np.log(np.clip(p, 0.01, 0.99)), np.log(1 - np.clip(p, 0.01, 0.99))).mean())
            print(f"   {grid[j]:6.3f} sat/vB  {ll(P[:, j]):.3f} / {ll(F[:, j]):.3f} / {ll(np.full(len(y), y.mean())):.3f}")
    OUT.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
