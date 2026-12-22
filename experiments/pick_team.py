"""Which team should race in the frozen days? Every team in simulated three-day races, on all live days so far.

Each team's chances are rebuilt for every live tip as if it had bid there all along: trained models that only know the
days before, stage 2 fitted on the other days (as in experiments/duel_sim.py). Its policy is the one it runs with in
live/contestants.json. The races are strings of 4-hour stretches of live blocks, with the opponents' real quotes. A
stretch is busy if at least 60% of its blocks had their cheapest seat at 1 sat/vB or more, calm if less than 40%. A team
first looks back on one kind of stretch, then races on one kind, because the market may turn as the race starts.

    uv run python -m experiments.pick_team [--teams duel4,duel5,duel6] [--trials 300] [--db live/bids.sqlite]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.duel_replay import aligned
from experiments.duel_sim import TRIAL_TIPS, WARM_TIPS, chunks, string
from experiments.opponents import DUELS
from experiments.stage2_eval import cross_stage2
from live.contestants import SPEC
from model_a import stage2
from model_a.duel_policy import Duel, Race, compare, hindsight_lam, outlook, replay, replay_race
from model_a.opponents import DB
from model_a.stage2_live import MIXED_RECIPES

OUT = Path(__file__).resolve().parent / "results"
HOURS = 4
MARKETS = [("all", "all"), ("busy", "busy"), ("calm", "calm"), ("busy", "calm"), ("calm", "busy")]   # looks back on, races in
NAMES = {("mp_fastest", 1): "h1-vs-fastestFee", ("mp_fastest_int", 1): "h1-vs-fastestFee-integer", ("core_2", 2): "h2-vs-core2",
         ("core_3", 3): "h3-vs-core3", ("mp_halfhour", 3): "h3-vs-halfHourFee"}


def curves(k: int, db: Path) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """The live tips, the grid, and the chances of each set of steps a team can be made of."""
    projs = stage2.snapshots(sqlite3.connect(f"file:{db}?mode=ro", uri=True))
    keep, grid, F = aligned(k, "r14w_hl8", (0,), db)
    sets = {"": F, "True": cross_stage2(keep, grid, F, projs, k)}
    for kind, recipe in MIXED_RECIPES.items():
        sets[kind] = cross_stage2(keep, grid, aligned(k, recipe, (0,), db)[2], projs, k, land=True)
    return keep, grid, sets


def chances(spec: dict, sets: dict) -> np.ndarray:
    parts = spec.get("average") or [spec]
    return np.mean([sets[str(p.get("stage2") or "")] for p in parts], axis=0)


def policy(spec: dict) -> Duel | Race:
    p = dict(spec["policy"])
    kind = {"race": Race, "duel": Duel}[p.pop("type")]
    return kind(**{f: tuple(v) if isinstance(v, list) else v for f, v in p.items() if f in kind.__dataclass_fields__})


def kinds(keep: pd.DataFrame) -> dict[str, np.ndarray]:
    stretch = (keep.first_seen.to_numpy() // (HOURS * 3600)).astype(int)
    busy = pd.Series(keep["min_next_1"].to_numpy() >= 1.0).groupby(stretch).transform("mean").to_numpy()
    return {"all": np.ones(len(keep), bool), "busy": busy >= 0.6, "calm": busy < 0.4}


def races(keep, grid, F, opp, thr, k, pol, back: np.ndarray, race: np.ndarray, trials: int, seed: int = 0) -> dict:
    rng, warm_rng = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
    tip, least = keep.tip_height.to_numpy(), int(HOURS * 6 * 0.4)
    pieces = [[np.flatnonzero(m)[c] for c in chunks(keep[m], HOURS, least)] for m in (back, race)]
    plan = isinstance(pol, Race)
    tab = outlook(grid, F, np.where(np.isfinite(opp), opp, 1.0), pol.power, pol.risks) if plan else None
    out = []
    for _ in range(trials):
        idx, heights = string(pieces[1], tip, TRIAL_TIPS, rng)
        if plan:
            warm, warm_h = string(pieces[0], tip, WARM_TIPS, warm_rng)
            y, n = np.concatenate([warm, idx]), len(warm)
            left = np.r_[np.zeros(n), np.arange(len(idx), 0, -1)]
            bid = replay_race(pol, k, grid, F[y], opp[y], thr[y], np.concatenate([warm_h, heights + 10_000_000]), left,
                              first=n, tables=(tab[0][y], tab[1][y]))[n:]
        else:
            bid = replay(grid, F[idx], opp[idx], thr[idx], heights, k, pol)["bid"]
        out.append(compare(bid, opp[idx], thr[idx]))
    return {"won": float(np.mean([r["wins"] for r in out])), "saving": float(np.mean([r["saving"] for r in out])),
            "lead": float(np.mean([r["lead"] for r in out])), "stretches": [len(p) for p in pieces]}


def job(a: tuple) -> dict:
    (col, k), spec, (back, race), trials, sets = a
    keep, grid, F = sets
    opp, thr, m = keep[col].to_numpy(), keep[f"min_next_{k}"].to_numpy(), kinds(keep)
    return {"duel": spec["name"].split("/")[1], "team": spec["name"].split("/")[0], "looks back on": back, "races in": race,
            **races(keep, grid, F, opp, thr, k, policy(spec), m[back], m[race], trials)}


def same_on_time(keep, grid, F, col, k) -> float:
    """Our cost against the opponent's with the one price that makes us on time as often, known only afterwards."""
    opp, thr = keep[col].to_numpy(), keep[f"min_next_{k}"].to_numpy()
    ok = np.isfinite(opp) & np.isfinite(thr)
    lam = hindsight_lam(grid, F[ok], thr[ok], int((opp[ok] >= thr[ok]).sum()))
    return float(grid[np.argmin(grid[None] - lam * F[ok], axis=1)].mean() / opp[ok].mean() - 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teams", default="duel4,duel5,duel6")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--db", type=Path, default=DB)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    specs = {c["name"]: c for c in json.loads(SPEC.read_text())["contestants"]}
    teams = a.teams.split(",")
    sets = {k: curves(k, a.db) for k in (1, 2, 3)}
    print({k: f"{len(s[0])} tips, " + ", ".join(f"{m.sum()} {n}" for n, m in kinds(s[0]).items() if n != "all") for k, s in sets.items()}, flush=True)
    jobs = []
    for col, k in DUELS:
        keep, grid, S = sets[k]
        for t in teams:
            spec = specs[f"{t}/{NAMES[col, k]}"]
            F = chances(spec, S)
            print(f"{NAMES[col, k]:26s} {t:6s} cost at the opponent's on-time count {same_on_time(keep, grid, F, col, k):+.1%}", flush=True)
            jobs += [((col, k), spec, m, a.trials, (keep, grid, F)) for m in MARKETS]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = pd.DataFrame(list(ex.map(job, jobs)))
    (OUT / f"pick_team_{time.strftime('%Y%m%d%H%M', time.gmtime())}.json").write_text(rows.to_json(orient="records", indent=1))
    rows["market"] = np.where(rows["looks back on"] == rows["races in"], rows["races in"], rows["looks back on"] + ">" + rows["races in"])
    for v in ("won", "saving", "lead"):
        print(f"\n{v}:")
        print(rows.pivot_table(index=["duel", "team"], columns="market", values=v, sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
