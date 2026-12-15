"""Stress-test the duel knob on two months of history, against stand-in opponents.

The live board has recorded mempool.space and Core for only a few days, none with a fee spike. The
history (18 October to 13 December 2026) has spikes and regime changes but no recorded estimates. So
here the opponents are of two kinds:

* mempool.space itself, its quotes rebuilt from johoe's log by its own published rule
  (experiments/mempool_rule.py), for the next-block duels and `halfHourFee`;
* simple causal rules, for want of a way to rebuild Core: last block x m, lowest of 6 x m, median of 6 x m,
  with m set so each is on time about as often as a real opponent (`TARGETS`). The margin is fixed in
  advance over the whole stretch, so it is a little hindsight-tuned, which only makes the rule stronger.

Every 3-day window starting on a 6-hour boundary is one race (they overlap). The duel contestant is
replayed from a fresh start through each window with each setting, on chance curves from the
walked-forward model (stage 1 only: stage 2 needs mempool.space's projections, which history lacks).
What this measures is the policy's dynamics: does it keep up through spikes and quiet spells? A `Race` may also
look back on the tips before its window (the first windows have few or none).

    uv run python -m experiments.duel_sim_hist [--recipe r14w_hl8] [--k 1,2,3] [--opponents rebuilt|rules|all]
                                               [--grid "kappa0=4;eta=0.4;eps=0.01;scale=opp"] [--races "taste=0.15"]
"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.duel_sim import named, races
from experiments.mempool_rule import rebuilt
from experiments.scoreboard2 import END, START
from model_a.duel import utc, walk
from model_a.duel_policy import Duel, Race, compare, outlook, replay, replay_race
from model_a.walkforward import Bids, tune
from model_a.wide import load_wide

OUT = Path(__file__).resolve().parent / "results"
WINDOW = 3 * 86400
STEP = 6 * 3600
# On-time rates of the real opponents on the live board (run log, section 2), per horizon.
TARGETS = {1: (0.75,), 2: (0.90,), 3: (0.83, 0.90)}
RULES = {"last x m": "thr_last", "lowest of 6 x m": "min6", "median of 6 x m": "med6"}
# mempool.space never quotes below these (fastestFee 1 sat/vB, halfHourFee 0.5 when the mempool is cheap),
# so it pays the floor on cheap stretches but is never late to a block whose cheapest seat is at the floor.
# Each rule is also run with the floor: max(floor, base x m), with m set again to hit the target.
FLOORS = {1: (1.0,), 2: (), 3: (0.5,)}
REBUILT = {1: ("mp_fastest", "mp_fastest_int"), 2: (), 3: ("mp_halfhour",)}


def tune_floor(base: np.ndarray, floor: float, thr: np.ndarray, target: float) -> float:
    """The margin m at which max(floor, base x m) is on time `target` of the time (bisection; on-time rises with m)."""
    ok = np.isfinite(base) & np.isfinite(thr)
    rate = lambda m: float(np.mean(np.maximum(floor, base[ok] * m) >= thr[ok]))
    lo, hi = 0.05, 20.0
    if rate(lo) >= target:
        return lo
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        lo, hi = (lo, mid) if rate(mid) >= target else (mid, hi)
    return hi


DEFAULT_GRID = "kappa0=2,4,8,16;eta=0.1,0.2,0.4;eps=0,0.01,0.02,0.04;scale=opp,one"


def policies(grid: str = DEFAULT_GRID) -> list[Duel]:
    """Every combination of the knob values in `grid`, e.g. "kappa0=4,8;eta=0.4,0.6;eps=0.01;scale=opp"."""
    g = dict(part.split("=") for part in grid.split(";"))
    return [Duel(kappa0=k0, eta=eta, eps=eps, scale=sc)
            for sc, k0, eta, eps in itertools.product(g["scale"].split(","), *[[float(v) for v in g[n].split(",")]
                                                                               for n in ("kappa0", "eta", "eps")])]


def one_k(args) -> list[dict]:
    k, recipe, grid_spec, race_spec, kinds = args
    w = walk(k, recipe, start=START, end=END)
    df = load_wide(unseal=True)
    df = df[(df.era == "2026") & (df.timestamp >= utc(START)) & (df.timestamp < END)]
    pos = {h: i for i, h in enumerate(w["height"])}
    df = df[df.height.isin(pos) & np.isfinite(df[f"thr_next{k}"])].sort_values("height")
    idx = np.array([pos[h] for h in df.height])
    F, grid = w["F"][idx].astype(float), w["grid"]
    thr, ts, h = df[f"thr_next{k}"].to_numpy(), df.timestamp.to_numpy(), df.height.to_numpy()
    opponents = []          # (target on-time rate, name, margin, bids)
    if REBUILT[k] and kinds != "rules":
        real = rebuilt(h)
        opponents += [(None, f"{c}, rebuilt", None, real[c].to_numpy()) for c in REBUILT[k]]
    for target in TARGETS[k] if kinds != "rebuilt" else ():
        for (rule, col), floor in itertools.product(RULES.items(), (None, *FLOORS[k])):
            base = df[col].to_numpy()
            if floor is None:
                m = tune(Bids("margin", base=base), thr, target)
                opponents.append((target, rule, float(m), base * m))
            else:
                m = tune_floor(base, floor, thr, target)
                opponents.append((target, f"{rule}, floor {floor:g}", float(m), np.maximum(floor, base * m)))
    starts = np.arange(ts[0] // STEP * STEP, ts[-1] - WINDOW, STEP)
    wins = [np.flatnonzero((ts >= s) & (ts < s + WINDOW)) for s in starts]
    starts, wins = zip(*[(s, x) for s, x in zip(starts, wins) if len(x) > 300])
    out = []
    for target, rule, m, opp in opponents:
        for pol in policies(grid_spec) + races(race_spec):
            if isinstance(pol, Race):
                both = outlook(grid, F, np.where(np.isfinite(opp), opp, 1.0), pol.power, pol.risks)
                res = []
                for s, x in zip(starts, wins):
                    y = np.r_[np.arange(max(0, x[0] - pol.back), x[0]), x]      # block times are not always in height order
                    bid = replay_race(pol, k, grid, F[y], opp[y], thr[y], h[y], np.maximum((s + WINDOW - ts[y]) / 600, 1.0),
                                      first=len(y) - len(x), tables=(both[0][y], both[1][y]))
                    res.append(compare(bid[-len(x):], opp[x], thr[x]))
            else:
                res = [compare(replay(grid, F[x], opp[x], thr[x], h[x], k, pol)["bid"], opp[x], thr[x]) for x in wins]
            out.append({"k": k, "target": target or float(np.mean((opp >= thr)[np.isfinite(opp)])), "rule": rule, "m": m,
                        **named(pol), "windows": len(wins),
                        "p_win": float(np.mean([r["wins"] for r in res])),
                        "p_behind": float(np.mean([r["lead"] < 0 for r in res])),
                        "p_dearer": float(np.mean([r["saving"] <= 0 for r in res])),
                        "saving_mean": float(np.mean([r["saving"] for r in res])),
                        "saving_p10": float(np.quantile([r["saving"] for r in res], 0.1)),
                        "lead_mean": float(np.mean([r["lead"] for r in res])),
                        "races": [[int(ts[x[0]]), r["lead"], round(r["saving"], 4)] for x, r in zip(wins, res)] if m is None else None})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="r14w_hl8")
    ap.add_argument("--k", default="1,2,3")
    ap.add_argument("--grid", default=DEFAULT_GRID)
    ap.add_argument("--races", help='Race settings to try too, e.g. "taste=0.05,0.15" (see experiments.duel_sim.races)')
    ap.add_argument("--opponents", default="all", choices=("all", "rebuilt", "rules"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ks = [int(x) for x in a.k.split(",")]
    with ProcessPoolExecutor(len(ks)) as ex:
        rows = [r for part in ex.map(one_k, [(k, a.recipe, a.grid, a.races, a.opponents) for k in ks]) for r in part]
    df = pd.DataFrame(rows)
    df["setting"] = [f"{r.kappa0:g}/{r.eta:g}/{r.eps:g}/{r.scale}" if r.policy == "duel" else f"race {r.taste:g}/{r.half:g}/{r.power:g}"
                     for r in df.itertuples()]
    with pd.option_context("display.width", 200):
        cols = ["setting", "p_win", "p_behind", "p_dearer", "saving_mean", "saving_p10", "lead_mean"]
        for (k, target, rule), g in df.groupby(["k", "target", "rule"], sort=False):
            print(f"\n== within {k}: {rule}, on time {target:.0%} ({int(g.windows.iloc[0])} windows) ==")
            print(g.sort_values(["p_win", "saving_mean"], ascending=False)[cols].head(12).round(3).to_string(index=False))
    OUT.mkdir(exist_ok=True)
    (OUT / f"duel_sim_hist_{a.recipe}{a.tag}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
