"""How often would a duel policy win a 3-day verdict? A day-block bootstrap on the live blocks.

One replay of ~200 blocks is one draw: a setting can win it by luck. Here each trial strings together
3 days drawn (with replacement) from the days the live board recorded the opponents, replays the
policy from a fresh start through them, and checks the verdict rule: on time at least as often as the
opponent, and cheaper. The chance of winning and the typical saving are what the knob is chosen on.

Each day's chance curves come from a model trained only on what was known before that day
(model_a.duel.walk), as in experiments/duel_replay.py.

    uv run python -m experiments.duel_sim [--db ...] [--recipe r14] [--trials 400]
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.duel_replay import aligned
from experiments.opponents import DB, DUELS
from model_a.duel_policy import Duel, compare, replay

OUT = Path(__file__).resolve().parent / "results"


def day_blocks(keep: pd.DataFrame, min_tips: int = 40) -> list[np.ndarray]:
    days = [g.index.to_numpy() for _, g in keep.groupby("day")]
    return [d for d in days if len(d) >= min_tips]


def simulate(keep, grid, F, col, k, pol: Duel, trials: int, days_per_trial: int = 3, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    blocks = day_blocks(keep)
    thr_all, opp_all = keep[f"min_next_{k}"].to_numpy(), keep[col].to_numpy()
    wins, savings, leads = [], [], []
    for _ in range(trials):
        pick = [blocks[i] for i in rng.integers(0, len(blocks), days_per_trial)]
        idx = np.concatenate(pick)
        # Heights must increase through the trial for the maturity rule: lay the days end to end.
        h = np.concatenate([keep.tip_height.to_numpy()[d] - keep.tip_height.to_numpy()[d][0] + j * 10_000
                            for j, d in enumerate(pick)])
        r = replay(grid, F[idx], opp_all[idx], thr_all[idx], h, k, pol)
        c = compare(r["bid"], opp_all[idx], thr_all[idx])
        wins.append(c["wins"])
        savings.append(c["saving"])
        leads.append(c["lead"])
    return {"p_win": float(np.mean(wins)), "saving_mean": float(np.mean(savings)),
            "saving_p10": float(np.quantile(savings, 0.1)), "lead_mean": float(np.mean(leads)),
            "p_behind": float(np.mean(np.array(leads) < 0)), "days": len(blocks)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DB)
    ap.add_argument("--recipe", default="r14")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--duels", default=None, help="comma list of opponent columns, default all")
    a = ap.parse_args()
    grid_k0 = (2.0, 4.0, 8.0, 16.0)
    policies = [Duel(kappa0=k0, eta=eta, eps=eps, scale="opp")
                for k0, eta, eps in itertools.product(grid_k0, (0.2, 0.4, 0.8), (0.0, 0.02, 0.04))]
    out = []
    for col, k in DUELS:
        if a.duels and col not in a.duels.split(","):
            continue
        keep, grid, F = aligned(k, a.recipe, (0,), a.db)
        rows = [{"kappa0": p.kappa0, "eta": p.eta, "eps": p.eps,
                 **simulate(keep, grid, F, col, k, p, a.trials)} for p in policies]
        df = pd.DataFrame(rows).sort_values(["p_win", "saving_mean"], ascending=False)
        print(f"\n== {col} within {k} ({rows[0]['days']} days) ==")
        print(df.head(8).to_string(index=False, float_format="{:.3f}".format))
        out.append({"opponent": col, "k": k, "recipe": a.recipe, "rows": rows})
    OUT.mkdir(exist_ok=True)
    (OUT / f"duel_sim_{a.recipe}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
