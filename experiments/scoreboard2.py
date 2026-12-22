"""How good is a recipe for the duels? Two yardsticks (docs/beat-mempool-core-log.md, section 4).

1. History: every 2026 block from 18 October to 13 December, each day bid by a model trained only on
   labels known before it (model_a.duel.walk). The cost at a fixed on-time rate (one knob for the whole
   stretch, so it measures the model's curve, not the knob), at the high rates the duels need:
   next block 75-90%, within 2 or 3 blocks 85-95%. The simple rules are shown at the same rates.
2. Live: on the blocks where the live board recorded mempool.space and Core, the cost at exactly each
   opponent's on-time count, with one knob chosen with hindsight (as experiments/duel_replay.py).

    uv run python -m experiments.scoreboard2 --recipes r14,r14q --k 1,2,3 [--db ...]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.opponents import DUELS
from model_a.duel import utc, walk
from model_a.duel_policy import hindsight_lam
from model_a.opponents import DB
from model_a.walkforward import Bids, tune
from model_a.wide import load_wide

TARGETS = {1: (0.75, 0.85, 0.90), 2: (0.85, 0.90, 0.95), 3: (0.85, 0.90, 0.95)}
START, END = "2026-10-18", utc("2026-12-14")
RULES = {"last x m": "thr_last", "lowest of 6 x m": "min6", "median of 6 x m": "med6"}
OUT = Path(__file__).resolve().parent / "results"


def history_costs(k: int, w: dict) -> dict:
    ok = np.isfinite(w["thr"])
    F, thr, grid = w["F"][ok].astype(float), w["thr"][ok], w["grid"]
    bids = Bids("curve", B=np.broadcast_to(grid, F.shape), F=F)
    out = {}
    for t in TARGETS[k]:
        lam = tune(bids, thr, t)
        b = bids.at(lam)
        out[f"{t:.2f}"] = float(b.mean() * 140)
    return out


def rule_costs(k: int, df) -> dict:
    d = df[(df.era == "2026") & (df.timestamp >= utc(START)) & (df.timestamp < END) & np.isfinite(df[f"thr_next{k}"])]
    thr = d[f"thr_next{k}"].to_numpy()
    res = {}
    for name, col in RULES.items():
        b = Bids("margin", base=d[col].to_numpy())
        res[name] = {f"{t:.2f}": float(b.at(tune(b, thr, t)).mean() * 140) for t in TARGETS[k]}
    return res


def live_yardstick(k: int, recipe: str, db: Path) -> dict:
    from experiments.duel_replay import aligned
    keep, grid, F = aligned(k, recipe, (0,), db)
    res = {}
    for col, kk in DUELS:
        if kk != k:
            continue
        thr, opp = keep[f"min_next_{k}"].to_numpy(), keep[col].to_numpy()
        ok = np.isfinite(thr) & np.isfinite(opp)
        need = int((opp[ok] >= thr[ok]).sum())
        lam = hindsight_lam(grid, F[ok], thr[ok], need)
        b = grid[np.argmin(grid[None, :] - lam * F[ok], axis=1)]
        res[col] = {"n": int(ok.sum()), "opp_on": need, "opp_cost": float(opp[ok].mean() * 140),
                    "ours_cost": float(b.mean() * 140), "saving": float(1 - b.mean() / opp[ok].mean())}
    return res


def one(args) -> dict:
    recipe, k, db = args
    w = walk(k, recipe, start=START, end=END)
    return {"recipe": recipe, "k": k, "history": history_costs(k, w), "live": live_yardstick(k, recipe, db)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipes", default="r14")
    ap.add_argument("--k", default="1,2,3")
    ap.add_argument("--db", type=Path, default=DB)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    ks = [int(x) for x in a.k.split(",")]
    jobs = [(r, k, a.db) for r in a.recipes.split(",") for k in ks]
    with ProcessPoolExecutor(a.jobs) as ex:
        results = list(ex.map(one, jobs))
    df = load_wide(unseal=True)
    for k in ks:
        print(f"\n== within {k} block{'s' if k > 1 else ''}: cost (sats) at a fixed on-time rate, 18 Oct - 13 Dec ==")
        print(f"{'':24s}" + "".join(f"{t:>9.0%}" for t in TARGETS[k]) + "   live: saving vs opponent at its own on-time count")
        for name, c in rule_costs(k, df).items():
            print(f"{name:24s}" + "".join(f"{c[f'{t:.2f}']:9.1f}" for t in TARGETS[k]))
        for r in results:
            if r["k"] != k:
                continue
            live = "  ".join(f"{o}: {v['saving']:+.1%} ({v['n']})" for o, v in r["live"].items())
            print(f"{r['recipe']:24s}" + "".join(f"{r['history'][f'{t:.2f}']:9.1f}" for t in TARGETS[k]) + f"   {live}")
    OUT.mkdir(exist_ok=True)
    for r in results:
        (OUT / f"scoreboard2_{r['recipe']}_h{r['k']}.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
