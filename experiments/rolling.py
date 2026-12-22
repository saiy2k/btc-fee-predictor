"""Steady bids: which rolling plan keeps up with each opponent on time, and cheaper, over any stretch of days?

The race plan (model_a.duel_policy.Race) plans for one finish line, and has nothing left to plan for after it. `Rolling`
plans a fixed number of blocks ahead and counts only its last few hundred bids. This replays it, without a break:

* hist: 18 October to 13 December 2026, chances from the walked-forward model with the queue formula (no stage 2), against
  mempool.space's quotes rebuilt from johoe's log and, for Core, against the stand-in rules of experiments.duel_sim_hist;
* live: the live board's own curves and the real quotes. The settings were chosen on `hist` and on the blocks before
  18 December 07:00 UTC (`--until 980637`); the blocks since were looked at once, with `--since 980637`.

For comparison: "ended", the race plan long after its finish line (one block left at every tip), and "restart", a new
three-day race every 432 blocks. A window is won if we are on time at least as often as the opponent and cheaper.

    uv run python -m experiments.rolling hist|live [--memory 0,144,432] [--ahead 144,432] [--since H] [--until H]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one process per opponent already fills the machine

import argparse
import json
import math
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.opponents import DB, min_next, thresholds
from live.scorer import TX_VSIZE
from model_a.duel_policy import Rolling, outlook, prospects_of, replay_race, replay_rolling

OUT = Path(__file__).resolve().parent / "results"
TEAMS = ("duel6", "duel5", "duel4", "duel3", "duel2")
LIVE_DUELS = {"h1-vs-fastestFee": 1, "h1-vs-fastestFee-integer": 1, "h2-vs-core2": 2, "h3-vs-core3": 3, "h3-vs-halfHourFee": 3}
HIST_DUELS = [(1, "mp_fastest"), (1, "mp_fastest_int"), (1, "last x m"), (2, "last x m"), (2, "lowest of 6 x m"),
              (2, "median of 6 x m"), (3, "mp_halfhour"), (3, "lowest of 6 x m"), (3, "median of 6 x m")]
BASE = Rolling(risks=(0.0, 0.1, 0.2, 0.35))
WARM = 300                 # tips only looked back on before the first bid
RACE = 432                 # blocks in a three-day race


def hist(k: int, name: str) -> tuple:
    """(grid, F, quotes, lowest threshold of the next k, heights) of one stand-in duel over the two months; kept on disk,
    since the stretch is fixed (delete rolling_input_*.npz after rebuilding the tables)."""
    path = OUT / f"rolling_input_{k}_{name.replace(' ', '-')}.npz"
    if path.exists():
        z = np.load(path)
        return tuple(z[n] for n in ("grid", "F", "opp", "thr", "h"))
    from experiments.duel_sim_hist import RULES, TARGETS
    from experiments.mempool_rule import rebuilt
    from experiments.scoreboard2 import END, START
    from model_a.duel import utc, walk
    from model_a.walkforward import Bids, tune
    from model_a.wide import load_wide
    w = walk(k, "r14w_hl8_q", start=START, end=END)
    df = load_wide(unseal=True)
    df = df[(df.era == "2026") & (df.timestamp >= utc(START)) & (df.timestamp < END)]
    pos = {h: i for i, h in enumerate(w["height"])}
    df = df[df.height.isin(pos) & np.isfinite(df[f"thr_next{k}"])].sort_values("height")
    F, thr, h = w["F"][[pos[x] for x in df.height]].astype(float), df[f"thr_next{k}"].to_numpy(), df.height.to_numpy()
    if name in RULES:
        base = df[RULES[name]].to_numpy()
        opp = base * tune(Bids("margin", base=base), thr, TARGETS[k][-1])
    else:
        opp = rebuilt(h)[name].to_numpy()
    np.savez(path, grid=w["grid"], F=F, opp=opp, thr=thr, h=h)
    return w["grid"], F, opp, thr, h


def live(k: int, name: str, db: Path = DB) -> tuple:
    """The same from the live log: at each tip the curve of the newest team that logged one, and the real quote."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    model = f"cdf_h{k}"
    grid = np.array(json.loads((Path(__file__).resolve().parent.parent / "models" / model / "meta.json").read_text())["grid"])
    best: dict[int, tuple] = {}
    for team in TEAMS:
        for r in con.execute("select tip_height, raw_response from bids where contestant = ? and horizon_k = ? and status = 'on_time'"
                             " order by tip_height", (f"{team}/{name}", k)):
            raw = json.loads(r["raw_response"])
            if r["tip_height"] not in best and raw.get("F") and raw.get("opp_quote") and len(raw["F"]) == len(grid):
                best[r["tip_height"]] = (raw["F"], raw["opp_quote"])
    h = np.array(sorted(best))
    return grid, np.array([best[x][0] for x in h], dtype=float), np.array([best[x][1] for x in h], dtype=float), min_next(thresholds(con), h, k), h


def verdicts(bid: np.ndarray, opp: np.ndarray, thr: np.ndarray, count: np.ndarray) -> dict:
    """The whole stretch and every window of one and three days in it."""
    ok = count & np.isfinite(bid) & np.isfinite(opp) & np.isfinite(thr)
    d = (bid[ok] >= thr[ok]).astype(int) - (opp[ok] >= thr[ok]).astype(int)
    b, o = bid[ok], opp[ok]
    out = {"n": int(ok.sum()), "on": float(np.mean(b >= thr[ok])), "opp_on": float(np.mean(o >= thr[ok])), "lead": int(d.sum()),
           "cost": float(b.mean() * TX_VSIZE), "opp_cost": float(o.mean() * TX_VSIZE), "saving": float(1 - b.sum() / o.sum())}
    for days, size in ((1, 144), (3, RACE)):
        at = range(0, len(d) - size + 1, 12)
        lead = np.array([d[i:i + size].sum() for i in at])
        save = np.array([1 - b[i:i + size].sum() / o[i:i + size].sum() for i in at])
        if len(lead):
            out |= {f"won{days}": float(np.mean((lead >= 0) & (save > 0))), f"behind{days}": float(np.mean(lead < 0)),
                    f"dearer{days}": float(np.mean(save <= 0)), f"worst{days}": int(lead.min())}
    return out


def one(args) -> list[dict]:
    source, k, name, settings, since, until, baselines = args
    grid, F, opp, thr, h = (hist if source == "hist" else live)(k, name)
    keep = h < until
    F, opp, thr, h = F[keep], opp[keep], thr[keep], h[keep]
    thr = np.where(h + k < until, thr, np.nan)             # an outcome that needs a block past the end stays unknown
    first = min(WARM, len(h) // 4)
    count = np.arange(len(h)) >= first
    count &= h >= since
    tables = outlook(grid, F, np.where(np.isfinite(opp), opp, 1.0), BASE.power, BASE.risks)
    seen = prospects_of(BASE, k, *tables, opp, thr, h, first)
    rows = [{"setting": f"{m}/{a}", "memory": m, "ahead": a,
             **verdicts(replay_rolling(replace(BASE, memory=m, ahead=a), k, grid, F, opp, thr, h, first, tables, seen), opp, thr, count)}
            for m, a in settings]
    if not baselines:
        return [{"source": source, "k": k, "duel": name, **r} for r in rows]
    n = len(h)
    rows.append({"setting": "ended", **verdicts(replay_rolling(replace(BASE, memory=n, ahead=1.0), k, grid, F, opp, thr, h, first,
                                                               tables, seen), opp, thr, count)})
    bid = np.full(n, np.nan)
    for lo in range(first, n, RACE):
        hi = min(n, lo + RACE)
        y = np.arange(max(0, lo - BASE.back), hi)
        bid[lo:hi] = replay_race(BASE, k, grid, F[y], opp[y], thr[y], h[y], np.maximum(lo + RACE - y, 1.0), first=lo - y[0],
                                 tables=(tables[0][y], tables[1][y]))[lo - y[0]:]
    rows.append({"setting": "restart", **verdicts(bid, opp, thr, count)})
    return [{"source": source, "k": k, "duel": name, **r} for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", choices=("hist", "live"))
    ap.add_argument("--memory", default="0,72,144,288,432,864")
    ap.add_argument("--ahead", default="72,144,288,432,864")
    ap.add_argument("--since", type=int, default=0, help="score only the tips from this height on")
    ap.add_argument("--until", type=int, default=10**9, help="use nothing from this height on")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--no-baselines", action="store_true", help="skip the two rows for comparison, which are slow")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    settings = [(int(m), int(x)) for m in a.memory.split(",") for x in a.ahead.split(",")]
    duels = HIST_DUELS if a.source == "hist" else [(k, d) for d, k in LIVE_DUELS.items()]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = [r for part in ex.map(one, [(a.source, k, d, settings, a.since, a.until, not a.no_baselines) for k, d in duels]) for r in part]
    df = pd.DataFrame(rows)
    cols = [c for c in ("setting", "n", "on", "opp_on", "lead", "cost", "opp_cost", "saving", "won1", "won3", "behind3", "dearer3", "worst1", "worst3") if c in df]
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        if len(settings) <= 6:
            for (k, d), g in df.groupby(["k", "duel"], sort=False):
                print(f"\n== within {k}: {d} ==\n{g[cols].round(3).to_string(index=False)}")
        mean = [c for c in ("saving", "won1", "won3", "behind3", "dearer3") if c in df]
        agg = df.groupby("setting", sort=False)[mean].mean()
        agg["duels won"] = df.assign(w=(df.lead >= 0) & (df.saving > 0)).groupby("setting").w.sum()
        agg["lead/1000"] = df.assign(x=1000 * df.lead / df.n).groupby("setting").x.mean()
        agg["min won3" if "won3" in df else "min won1"] = df.groupby("setting")["won3" if "won3" in df else "won1"].min()
        for c in ("worst1", "worst3"):
            if c in df:
                agg[c] = df.groupby("setting")[c].min()
        print(f"\n== mean over {len(duels)} duels ==\n{agg.round(3).to_string()}")
    OUT.mkdir(exist_ok=True)
    (OUT / f"rolling_{a.source}{a.tag}.json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    main()
