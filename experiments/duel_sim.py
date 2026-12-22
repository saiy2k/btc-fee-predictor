"""How often would a duel policy win a 3-day verdict? A block bootstrap on the live blocks.

One replay of ~200 blocks is one draw: a setting can win it by luck. Here each trial strings together
chunks of live blocks drawn with replacement (whole UTC days by default, or shorter chunks while few
days exist) until it spans about 3 days, replays the policy from a fresh start through them, and checks
the verdict rule: on time at least as often as the opponent, and cheaper. The chance of winning and the
typical saving are what the knob is chosen on.

Each day's chance curves come from a model trained only on what was known before that day
(model_a.duel.walk), as in experiments/duel_replay.py. With --stage2 they are sharpened by a stage 2
fitted on the other live days (experiments.stage2_eval.cross_stage2).

Every setting of both kinds of policy runs the same strings of chunks. A `Race` also looks back on tips from
before the race, so it gets a warm-up string of its own, bid by nobody.

    uv run python -m experiments.duel_sim [--db ...] [--recipe r14] [--stage2] [--trials 300] [--chunk-hours 24]
                                          [--grid "kappa0=4;eta=0.4;eps=0.01;scale=opp"] [--races "taste=0.05,0.15"]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.duel_replay import aligned
from experiments.opponents import DUELS
from model_a.duel_policy import Duel, Race, compare, outlook, replay, replay_race
from model_a.opponents import DB

OUT = Path(__file__).resolve().parent / "results"
TRIAL_TIPS = 430          # about 3 days of blocks, the frozen race
WARM_TIPS = 300           # tips a Race can look back on when it starts


def chunks(keep: pd.DataFrame, hours: float, min_tips: int) -> list[np.ndarray]:
    t = keep.first_seen.to_numpy()
    key = (t // (hours * 3600)).astype(np.int64)
    out = [np.flatnonzero(key == v) for v in np.unique(key)]
    return [c for c in out if len(c) >= min_tips]


def string(blocks: list[np.ndarray], tip: np.ndarray, length: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """(tip indices, heights) of random chunks laid end to end until `length` tips; heights always increase."""
    pick, n = [], 0
    while n < length:
        c = blocks[rng.integers(0, len(blocks))]
        pick.append(c)
        n += len(c)
    return np.concatenate(pick), np.concatenate([tip[c] - tip[c][0] + j * 10_000 for j, c in enumerate(pick)])


def simulate(keep, grid, F, col, k, pol: Duel | Race, trials: int, hours: float, seed: int = 0) -> dict:
    rng, warm_rng = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
    blocks = chunks(keep, hours, min_tips=int(hours * 6 * 0.4))
    thr_all, opp_all = keep[f"min_next_{k}"].to_numpy(), keep[col].to_numpy()
    tip = keep.tip_height.to_numpy()
    tables = outlook(grid, F, np.where(np.isfinite(opp_all), opp_all, 1.0), pol.power, pol.risks) if isinstance(pol, Race) else None
    wins, savings, leads = [], [], []
    for _ in range(trials):
        idx, h = string(blocks, tip, TRIAL_TIPS, rng)
        if tables:
            warm, wh = string(blocks, tip, WARM_TIPS, warm_rng)
            y, n0 = np.concatenate([warm, idx]), len(warm)
            left = np.r_[np.zeros(n0), np.arange(len(idx), 0, -1)]
            bid = replay_race(pol, k, grid, F[y], opp_all[y], thr_all[y], np.concatenate([wh, h + 10_000_000]), left, first=n0,
                              tables=(tables[0][y], tables[1][y]))[n0:]
        else:
            bid = replay(grid, F[idx], opp_all[idx], thr_all[idx], h, k, pol)["bid"]
        c = compare(bid, opp_all[idx], thr_all[idx])
        wins.append(c["wins"])
        savings.append(c["saving"])
        leads.append(c["lead"])
    return {"p_win": float(np.mean(wins)), "saving_mean": float(np.mean(savings)),
            "saving_p10": float(np.quantile(savings, 0.1)), "lead_mean": float(np.mean(leads)),
            "p_behind": float(np.mean(np.array(leads) < 0)), "chunks": len(blocks)}


DEFAULT_GRID = "kappa0=2,4,8,16;eta=0.1,0.2,0.4;eps=0,0.01,0.02,0.04;scale=opp,one"


def policies(grid: str = DEFAULT_GRID) -> list[Duel]:
    """Every combination of the knob values in `grid`, e.g. "kappa0=4,8;eta=0.4,0.6;eps=0.01;scale=opp"."""
    g = dict(part.split("=") for part in grid.split(";"))
    return [Duel(kappa0=k0, eta=eta, eps=eps, scale=sc)
            for sc, k0, eta, eps in itertools.product(g["scale"].split(","), *[[float(v) for v in g[n].split(",")]
                                                                               for n in ("kappa0", "eta", "eps")])]


def races(spec: str | None) -> list[Race]:
    """Every combination of the Race settings in `spec`, e.g. "taste=0.05,0.15;risks=0,0|0.1|0.2|0.35"; none without a
    spec. One setting of `risks` is a whole list, its weights joined with |."""
    if not spec:
        return []
    read = {"back": int, "risks": lambda v: tuple(float(x) for x in v.split("|"))}
    names, values = zip(*[(n, [read.get(n, float)(v) for v in vs.split(",")]) for n, vs in (part.split("=") for part in spec.split(";"))])
    return [Race(**dict(zip(names, combo))) for combo in itertools.product(*values)]


def named(pol: Duel | Race) -> dict:
    return {"policy": type(pol).__name__.lower(), **pol.__dict__}


def one_duel(args) -> dict:
    col, k, recipe, db, use_stage2, trials, hours, grid, race_spec = args
    keep, grid_, F = aligned(k, recipe, (0,), db)
    if use_stage2:
        from experiments.stage2_eval import cross_stage2
        from model_a import stage2
        from model_a.duel import MIXED
        projs = stage2.snapshots(sqlite3.connect(f"file:{db}?mode=ro", uri=True))
        F = cross_stage2(keep, grid_, F, projs, k, land=recipe in MIXED)
    rows = [{**named(p), **simulate(keep, grid_, F, col, k, p, trials, hours)} for p in policies(grid) + races(race_spec)]
    return {"opponent": col, "k": k, "recipe": recipe, "stage2": use_stage2, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DB)
    ap.add_argument("--recipe", default="r14")
    ap.add_argument("--stage2", action="store_true")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--chunk-hours", type=float, default=24)
    ap.add_argument("--duels", default=None, help="comma list of opponent columns, default all")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--grid", default=DEFAULT_GRID)
    ap.add_argument("--races", help='Race settings to try too, e.g. "taste=0.05,0.15" (see races)')
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    todo = [(col, k, a.recipe, a.db, a.stage2, a.trials, a.chunk_hours, a.grid, a.races) for col, k in DUELS
            if not a.duels or col in a.duels.split(",")]
    with ProcessPoolExecutor(a.jobs) as ex:
        out = list(ex.map(one_duel, todo))
    for o in out:
        df = pd.DataFrame(o["rows"]).sort_values(["p_win", "saving_mean"], ascending=False)
        print(f"\n== {o['opponent']} within {o['k']} ({o['rows'][0]['chunks']} chunks of {a.chunk_hours:g} h) ==")
        with pd.option_context("display.width", 200):
            print(df.head(10).dropna(axis=1, how="all").to_string(index=False, float_format="{:.3f}".format, na_rep=""))
    OUT.mkdir(exist_ok=True)
    tag = f"{a.recipe}{'_s2' if a.stage2 else ''}{a.tag}"
    (OUT / f"duel_sim_{tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
