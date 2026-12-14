"""Duel policies: turn a CDF model's curve into one bid per block so that, over a window, we are on
time at least as often as an opponent while paying less (docs/beat-mempool-core-log.md).

The replay here mirrors live/contestants.py: at tip t the policy only knows the outcomes of tips
whose k following blocks had arrived (s + k <= t), never the current one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from live.scorer import TX_VSIZE


@dataclass(frozen=True)
class Duel:
    kappa0: float = 4.0       # price on being on time, in units of the model's own 90% bid
    eta: float = 0.3          # how hard each matured block moves kappa
    eps: float = 0.01         # the lead (per block) we aim to keep over the opponent's on-time count
    clip: float = 3.0         # kappa stays within kappa0 x e^(+-clip)
    scale: str = "self_g90"   # see scale_of: "opp", "opp^a", "one" or "self_g90"


def g_at(grid: np.ndarray, F: np.ndarray, p: float) -> np.ndarray:
    """Per row: cheapest grid bid with chance at least p (top of the grid if none)."""
    ok = F >= p
    j = np.where(ok.any(axis=1), ok.argmax(axis=1), len(grid) - 1)
    return grid[j]


def scale_of(name: str, g90: float, opp: float) -> float:
    """lam's unit: "opp" the opponent's quote, "opp^a" that quote to the power a (0 < a < 1 sits between
    "opp" and "one"), "one" 1 sat/vB, "self_g90" our own 90% bid. A missing quote falls back to g90."""
    o = opp if np.isfinite(opp) else g90
    if name.startswith("opp^"):
        return float(o) ** float(name[4:])
    return {"self_g90": g90, "opp": o, "one": 1.0}[name]


def replay(grid: np.ndarray, F: np.ndarray, opp: np.ndarray, thr: np.ndarray, heights: np.ndarray, k: int,
           pol: Duel) -> dict:
    """Run the policy through tips in height order. thr is the lowest threshold of the next k blocks (NaN if
    unknown: such a tip is bid but never scored, like a live bid whose window has a raw-only block)."""
    order = np.argsort(heights)
    grid = np.asarray(grid)
    bids = np.full(len(heights), np.nan)
    kap = np.full(len(heights), np.nan)
    g90 = g_at(grid, F, 0.9)
    n = s = 0
    pending: list[int] = []          # tips bid but not yet matured, in height order
    for i in order:
        h = heights[i]
        still = []
        for j in pending:              # tip j matures once block j + k is known, i.e. before tip h if j + k <= h
            if heights[j] + k <= h:
                if np.isfinite(thr[j]) and np.isfinite(opp[j]):
                    n += 1
                    s += int(bids[j] >= thr[j]) - int(opp[j] >= thr[j])
            else:
                still.append(j)
        pending = still
        e = float(np.clip(pol.eta * (pol.eps * n - s), -pol.clip, pol.clip))
        kappa = pol.kappa0 * math.exp(e)
        scale = scale_of(pol.scale, g90[i], opp[i])
        lam = kappa * scale
        bids[i] = grid[int(np.argmin(grid - lam * F[i]))]
        kap[i] = kappa
        pending.append(i)
    return {"bid": bids, "kappa": kap}


def compare(bid: np.ndarray, opp: np.ndarray, thr: np.ndarray) -> dict:
    """Head to head on the tips where both bids and the outcome exist."""
    ok = np.isfinite(bid) & np.isfinite(opp) & np.isfinite(thr)
    b, o, t = bid[ok], opp[ok], thr[ok]
    ours, theirs = int((b >= t).sum()), int((o >= t).sum())
    return {"n": int(ok.sum()), "ours_on": ours, "opp_on": theirs, "lead": ours - theirs,
            "ours_cost": float(b.mean() * TX_VSIZE), "opp_cost": float(o.mean() * TX_VSIZE),
            "saving": float(1 - b.mean() / o.mean()), "wins": bool(ours >= theirs and b.mean() < o.mean())}


def hindsight_lam(grid: np.ndarray, F: np.ndarray, thr: np.ndarray, on_needed: int) -> float:
    """Smallest fixed lam (no controller) whose bids reach `on_needed` on-time bids: the best a constant
    knob could have done with hindsight, as a yardstick for the controller."""
    lo, hi = -8.0, 10.0
    for _ in range(50):
        mid = (lo + hi) / 2
        b = grid[np.argmin(grid[None, :] - math.exp(mid) * F, axis=1)]
        if int((b >= thr).sum()) >= on_needed:
            hi = mid
        else:
            lo = mid
    return math.exp(hi)
