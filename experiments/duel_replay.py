"""Replay the duel policies on the blocks where the live board recorded mempool.space and Core.

Each day's CDF curves come from a model trained only on labels known before that day began
(model_a.duel.walk); the opponents' quotes and the outcomes are the live board's own
(model_a.opponents). The policy only sees outcomes of tips whose window had closed.

    uv run python -m experiments.duel_replay [--db live/bids.sqlite] [--recipe r14] [--seeds 0]
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.opponents import DUELS
from model_a.duel import walk
from model_a.duel_policy import Duel, compare, hindsight_lam, replay
from model_a.opponents import DB, load

OUT = Path(__file__).resolve().parent / "results"


def aligned(k: int, recipe: str, seeds: tuple, db: Path, start: str = "2026-12-08"):
    opp = load(db)
    w = walk(k, recipe, start=start, seeds=seeds)
    pos = {h: i for i, h in enumerate(w["height"])}
    keep = opp[opp.tip_height.isin(pos)].reset_index(drop=True)
    idx = np.array([pos[h] for h in keep.tip_height])
    return keep, w["grid"], w["F"][idx].astype(float)


def sweep(k: int, col: str, keep: pd.DataFrame, grid, F, policies) -> list[dict]:
    thr = keep[f"min_next_{k}"].to_numpy()
    opp = keep[col].to_numpy()
    h = keep.tip_height.to_numpy()
    rows = []
    for pol in policies:
        r = replay(grid, F, opp, thr, h, k, pol)
        c = compare(r["bid"], opp, thr)
        rows.append({"opponent": col, "k": k, **pol.__dict__, **c})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DB)
    ap.add_argument("--recipe", default="r14")
    ap.add_argument("--seeds", default="0")
    a = ap.parse_args()
    seeds = tuple(int(s) for s in a.seeds.split(","))
    policies = [Duel(kappa0=k0, eta=eta, eps=eps, scale=sc)
                for k0, eta, eps, sc in itertools.product((2.0, 4.0, 8.0), (0.15, 0.3, 0.6), (0.0, 0.02), ("self_g90", "opp"))]
    out = []
    for col, k in DUELS:
        keep, grid, F = aligned(k, a.recipe, seeds, a.db)
        rows = sweep(k, col, keep, grid, F, policies)
        thr = keep[f"min_next_{k}"].to_numpy()
        opp = keep[col].to_numpy()
        ok = np.isfinite(thr) & np.isfinite(opp)
        need = int((opp[ok] >= thr[ok]).sum())
        lam = hindsight_lam(grid, F[ok], thr[ok], need)
        b = grid[np.argmin(grid[None, :] - lam * F[ok], axis=1)]
        yard = {"n": int(ok.sum()), "opp_on": need, "ours_on": int((b >= thr[ok]).sum()),
                "ours_cost": float(b.mean() * 140), "opp_cost": float(opp[ok].mean() * 140)}
        df = pd.DataFrame(rows).sort_values(["wins", "saving"], ascending=[False, False])
        print(f"\n== {col} within {k}: {yard['n']} tips, opponent on time {need} for {yard['opp_cost']:.1f} sats;"
              f" one fixed lam with hindsight: {yard['ours_on']} on time for {yard['ours_cost']:.1f} sats ==")
        with pd.option_context("display.width", 200):
            print(df[["kappa0", "eta", "eps", "scale", "n", "ours_on", "opp_on", "lead", "ours_cost", "opp_cost",
                      "saving", "wins"]].head(12).to_string(index=False))
        out.append({"opponent": col, "k": k, "yardstick": yard, "rows": rows})
    OUT.mkdir(exist_ok=True)
    (OUT / f"duel_replay_{a.recipe}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
