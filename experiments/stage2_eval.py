"""Does stage 2 (model_a/stage2.py) beat stage 1 on live blocks it never trained on?

Walk forward by UTC day over the live board's days: stage 2 for day D is fitted on earlier days only.
Scored on the days that have an earlier day to learn from, three ways:
* log loss of the chances on the bids that matter (stage 1 between 2% and 99.5%, or near the cheap level)
* the duel yardstick: cost at exactly the opponent's on-time count, one knob with hindsight
* the duel replay with the live knob (experiments/duel_replay.py's policy)

    uv run python -m experiments.stage2_eval [--db ...] [--recipe r14]
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np

from experiments.duel_replay import aligned
from experiments.opponents import DUELS
from model_a import stage2
from model_a.duel import MIXED
from model_a.duel_policy import Duel, compare, hindsight_lam, replay
from model_a.opponents import DB


def pairs(F1, grid, proj, k, thr):
    X = stage2.design(F1, grid, proj, k)
    p10 = min(proj[f"p10_{i}"] for i in range(1, k + 1))
    near = np.abs(np.log(grid / p10)) < 0.25
    keep = ((F1 > 0.02) & (F1 < 0.995)) | near
    return X[keep], (grid[keep] >= thr).astype(float)


def landings_of(keep, rows, projs, k, thr_all):
    """What stage2.land remembers from these tips: where their cheap blocks landed around the projected seat."""
    out = []
    for i in rows:
        p = projs.get(int(keep.tip_height.iat[i]))
        if p is not None and np.isfinite(thr_all[i]) and (d := stage2.landing(thr_all[i], p, k)) is not None:
            out.append(d)
    return out


def walk_stage2(keep, grid, F, projs, k, C=1.0, land=False):
    """F2 for every tip whose day has earlier days to learn from; NaN rows elsewhere.
    With land, the regression's curve is averaged with the landing curve, as for the live duel3/ team."""
    F2 = np.full_like(F, np.nan)
    days = sorted(keep.day.unique())
    thr_all = keep[f"min_next_{k}"].to_numpy()
    for d in days[1:]:
        train_idx = np.flatnonzero((keep.day < d).to_numpy() & np.isfinite(thr_all))
        Xs, ys = [], []
        for i in train_idx:
            p = projs.get(int(keep.tip_height.iat[i]))
            if p is None:
                continue
            X, y = pairs(F[i], grid, p, k, thr_all[i])
            Xs.append(X)
            ys.append(y)
        if not Xs:
            continue
        model = stage2.fit(np.vstack(Xs), np.concatenate(ys), C=C)
        past = landings_of(keep, train_idx, projs, k, thr_all) if land else None
        for i in np.flatnonzero((keep.day == d).to_numpy()):
            F2[i] = stage2.apply(model, F[i], grid, projs.get(int(keep.tip_height.iat[i])), k, past)
    return F2


def cross_stage2(keep, grid, F, projs, k, C=1.0, land=False):
    """F2 for every tip, each day's from a stage 2 fitted on all the *other* days (later ones too).

    Not a fair test of stage 2 itself (walk_stage2 is), but it gives stage-2 curves on every live day,
    out of sample, for choosing the duel knob (experiments/duel_sim.py), which is about the controller."""
    F2 = F.copy()
    thr_all = keep[f"min_next_{k}"].to_numpy()
    per_tip = {}
    for i in np.flatnonzero(np.isfinite(thr_all)):
        p = projs.get(int(keep.tip_height.iat[i]))
        if p is not None:
            per_tip[i] = pairs(F[i], grid, p, k, thr_all[i])
    day = keep.day.to_numpy()
    for d in sorted(set(day)):
        tr = [i for i in per_tip if day[i] != d]
        if not tr:
            continue
        model = stage2.fit(np.vstack([per_tip[i][0] for i in tr]), np.concatenate([per_tip[i][1] for i in tr]), C=C)
        past = landings_of(keep, tr, projs, k, thr_all) if land else None
        for i in np.flatnonzero(day == d):
            F2[i] = stage2.apply(model, F[i], grid, projs.get(int(keep.tip_height.iat[i])), k, past)
    return F2


def logloss(Fx, grid, thr, mask_F1):
    tot, n = 0.0, 0
    for i in range(len(Fx)):
        if not np.isfinite(thr[i]) or not np.isfinite(Fx[i]).all():
            continue
        m = mask_F1[i]
        y = grid[m] >= thr[i]
        p = np.clip(Fx[i][m], 1e-4, 1 - 1e-4)
        tot += float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
        n += int(m.sum())
    return tot / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DB)
    ap.add_argument("--recipe", default="r14")
    ap.add_argument("--C", type=float, default=1.0)
    a = ap.parse_args()
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    projs = stage2.snapshots(con)
    for k in (1, 2, 3):
        pol = Duel(kappa0=4.0 if k == 1 else 8.0, eta=0.4, eps=0.01, scale="opp")      # the live knob
        keep, grid, F = aligned(k, a.recipe, (0,), a.db)
        F2 = walk_stage2(keep, grid, F, projs, k, a.C, land=a.recipe in MIXED)
        ok = np.isfinite(F2).all(axis=1)
        thr = keep[f"min_next_{k}"].to_numpy()
        mask = (F > 0.02) & (F < 0.995)
        print(f"\nk={k}: {ok.sum()} tips scored by stage 2 (days {sorted(keep.day[ok].unique())})")
        print(f"  log loss stage 1 {logloss(F[ok], grid, thr[ok], mask[ok]):.4f}   stage 2 {logloss(F2[ok], grid, thr[ok], mask[ok]):.4f}")
        for col, kk in DUELS:
            if kk != k:
                continue
            opp = keep[col].to_numpy()
            sel = ok & np.isfinite(thr) & np.isfinite(opp)
            need = int((opp[sel] >= thr[sel]).sum())
            line = f"  {col:15s} n={sel.sum():3d} opp on time {need:3d} cost {opp[sel].mean() * 140:6.1f}"
            for name, Fx in (("stage1", F), ("stage2", F2)):
                lam = hindsight_lam(grid, Fx[sel], thr[sel], need)
                b = grid[np.argmin(grid[None, :] - lam * Fx[sel], axis=1)]
                r = replay(grid, Fx[sel], opp[sel], thr[sel], keep.tip_height.to_numpy()[sel], k, pol)
                c = compare(r["bid"], opp[sel], thr[sel])
                line += (f" | {name}: hindsight {b.mean() * 140:6.1f} ({1 - b.mean() / opp[sel].mean():+.1%})"
                         f" replay {c['ours_on']}/{c['opp_on']} {c['ours_cost']:6.1f} {'W' if c['wins'] else 'L'}")
            print(line)


if __name__ == "__main__":
    main()
