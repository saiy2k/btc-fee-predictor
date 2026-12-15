"""Checks a retrained model must pass before it goes live (model_a/duel_live.py).

Every six hours the live models are refitted on data fetched minutes before, with nobody watching. If that
data were damaged, every team would bid with the result for six hours. So:

1. The newest blocks' outcomes must match what the collector recorded itself when those blocks came in.
2. The newest blocks' inputs must not stand still, as they do when a feed came back empty.
3. On those same blocks, the new model's chances must be no worse than the live model's.

A failed check raises Refused: nothing is written, the live model keeps bidding, and the retrain loop tries
again 15 minutes later. How far a model *moves* is no guide: in October's fee shift, healthy retrains moved as
far as damaged ones (run log, section 21).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REGIONS = (0.1, 0.13, 0.16, 0.2, 0.3, 0.6, 0.99, 1.06, 1.3, 2.01, 3.1, 6, 12, 60.001)   # sat/vB
TIPS = 144                  # the newest blocks looked at, about a day
OFF, OFF_SHARE = 0.03, 0.05 # check 1: at most 5% of outcomes may be over 3% off (normally none is even 1% off)
ENOUGH = 24                 # ... if the collector saw at least this many of them; else there is nothing to compare
STILL = 36                  # check 2: over this many blocks at most half of the inputs may stand still (normally 8 of 28)
WORSE = 1.02                # check 3: 160 healthy retrains, through both fee shifts, were at most 1.6% worse


class Refused(RuntimeError):
    pass


def region_loss(F: np.ndarray, grid: np.ndarray, thr: np.ndarray) -> float:
    """Log loss per price region, summed, so the fine cheap grid does not drown out the rest."""
    tot = 0.0
    for lo, hi in zip(REGIONS, REGIONS[1:]):
        g = np.flatnonzero((grid >= lo) & (grid < hi))
        p = np.clip(F[:, g], 1e-4, 1 - 1e-4)
        tot += float(-np.where(grid[None, g] >= thr[:, None], np.log(p), np.log(1 - p)).mean())
    return tot


def check_data(rows: pd.DataFrame, k: int, features: list[str], own: pd.Series) -> None:
    """Checks 1 and 2 on the newest training rows. `own` is the collector's record: the lowest threshold of the next
    k blocks, by tip height."""
    newest = rows.sort_values("timestamp").tail(TIPS)
    ours, theirs = own.reindex(newest.height).to_numpy(), newest[f"thr_next{k}"].to_numpy()
    both = np.isfinite(ours)
    off = np.abs(np.log(theirs[both] / ours[both])) > OFF
    if both.sum() >= ENOUGH and off.mean() > OFF_SHARE:
        raise Refused(f"{off.sum()} of the newest {both.sum()} blocks' outcomes differ from the collector's own record")
    still = int((newest[features].tail(STILL).nunique() <= 1).sum())
    if still > len(features) / 2:
        raise Refused(f"{still} of {len(features)} inputs stood still over the newest {STILL} blocks")


def check_model(new: np.ndarray, live: np.ndarray | None, grid: np.ndarray, thr: np.ndarray) -> str:
    """Check 3 on the newest blocks' curves, (blocks, grid). Returns what to write in the retrain log."""
    if not np.isfinite(new).all():
        raise Refused("its chances are not all numbers")
    a = region_loss(new, grid, thr)
    if live is None:
        return f"loss {a:.3f}, no live model to compare with"
    b = region_loss(live, grid, thr)
    if a > b * WORSE:
        raise Refused(f"loss {a:.3f} on the newest {len(thr)} blocks, worse than the live model's {b:.3f}")
    return f"loss {a:.3f}, live model {b:.3f}"
