"""Fit stage 2 (model_a/stage2.py) on every live-board tip so far, for the live contestants.

    uv run python -m model_a.stage2_live            # writes models/stage2_h{1,2,3}.json and stage2q_h{1,2,3}.json

stage2_h{k}.json corrects the trained model's own chances. stage2q_h{k}.json corrects the model mixed with
the queue formula (recipe MIXED_RECIPE) and also remembers how cheap blocks landed around the projected seat.

Stage 1's chances at past tips come from model_a.duel.walk: each day bid by a model trained only on
what was known before that day, as the live stage 1 would have bid. Labels are the live board's own
outcomes (lowest threshold of the next k blocks, raw-only blocks excluded).
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import numpy as np

from experiments.opponents import DB, load
from model_a import stage2
from model_a.duel import walk
from model_a.duel_live import LIVE_RECIPES

MODELS = Path(__file__).resolve().parent.parent / "models"
MIXED_RECIPE = "r14w_hl8_q"
START = "2026-12-08"      # the live board recorded mempool.space's projected blocks from 8 December


def training_pairs(k: int, recipe: str, db: Path = DB):
    opp = load(db)
    w = walk(k, recipe, start=START)
    pos = {h: i for i, h in enumerate(w["height"])}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    projs = stage2.snapshots(con)
    Xs, ys, landings, tips = [], [], [], 0
    for r in opp.itertuples():
        thr = getattr(r, f"min_next_{k}")
        p = projs.get(r.tip_height)
        if r.tip_height not in pos or p is None or not np.isfinite(thr):
            continue
        F1 = w["F"][pos[r.tip_height]].astype(float)
        grid = w["grid"]
        X = stage2.design(F1, grid, p, k)
        p10 = min(p[f"p10_{i}"] for i in range(1, k + 1))
        keep = ((F1 > 0.02) & (F1 < 0.995)) | (np.abs(np.log(grid / p10)) < 0.25)
        Xs.append(X[keep])
        ys.append((grid[keep] >= thr).astype(float))
        if (d := stage2.landing(thr, p, k)) is not None:
            landings.append(round(d, 6))
        tips += 1
    return np.vstack(Xs), np.concatenate(ys), tips, landings


def main() -> None:
    jobs = [("stage2", "s2", k, recipe) for k, recipe in sorted(LIVE_RECIPES.items())]
    jobs += [("stage2q", "s2q", k, MIXED_RECIPE) for k in sorted(LIVE_RECIPES)]
    for name, short, k, recipe in jobs:
        t0 = time.time()
        X, y, tips, landings = training_pairs(k, recipe)
        model = stage2.fit(X, y)
        extra = {"landings": landings} if name == "stage2q" else {}
        stage2.save(model, MODELS / f"{name}_h{k}.json", k=k, stage1_recipe=recipe, tips=tips, pairs=len(y), **extra,
                    version=f"{short}-h{k}-{time.strftime('%Y%m%d%H%M', time.gmtime())}")
        print(f"k={k}: {name} on {tips} tips ({len(y)} pairs), {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
