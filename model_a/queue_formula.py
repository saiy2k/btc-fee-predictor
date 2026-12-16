"""The queue formula: the chance a bid is on time, from how fast the queue above it fills (no training).

Blocks rarely turn expensive because their miner refused cheap transactions. They turn expensive when the
gap since the last block was long enough for a full block's worth of better-paying transactions to
arrive (docs/beat-mempool-core-log.md, section 18). johoe's log says how much waits at each feerate and
how fast more arrives. So for a bid of g sat/vB:

* q(g): vbytes waiting at g or more once the tip's own are gone, in blocks of 1 MvB
* r(g): vbytes arriving at g or more per minute, over the last hour
* a block mined t minutes from now has room for the bid if q + r t < ROOM. Blocks come after exponential
  waits (mean 10 minutes), and one that had no room takes 1 MvB of that queue with it.

The chance is taken over the waits and over what the log cannot tell: the queue is off by about Q_ERR MvB
(other miners see other mempools) and the next minutes' arrivals by about R_ERR. The four constants were
read off two months of history, where they barely matter.

`mix` averages this with the trained model's curve. At a bucket's lower edge the formula gives the chance
that a block's cheapest seat is below that edge. Inside the bucket the chance rises to the next edge's either
evenly in log g, or along `bucket_shares`: where blocks whose cheapest seat fell in that bucket really had it.
Half of those between 1.0 and 1.2 sat/vB sit at exactly 1.0, and a bid that ties with the cheapest seat is on
time (section 25). Below SPLIT, where one bucket (0.1-0.2) holds the whole cheap camp and the log has no
detail, the model keeps its own shape, scaled to meet the average at SPLIT.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

from core.features import History
from core.mempool import BLOCK_VSIZE, FEE_BUCKETS

FIRST, LAST = FEE_BUCKETS.index(0.1), FEE_BUCKETS.index(100)
EDGES = np.array(FEE_BUCKETS[FIRST:LAST + 1], dtype=float)
LOG_EDGES = np.log(EDGES)
ROOM, Q_ERR, R_ERR, MEAN_WAIT = 0.9, 0.3, 0.3, 10.0
DRAWS = 1024
SPLIT = 0.2
WEIGHT = 0.6                # the formula's share in `mix`; 0.5 to 0.7 scored the same on history


def levels(h: History, i: int, s: int) -> np.ndarray:
    """(2, edges) for tip index i and its decision snapshot s: q (MvB waiting), then r (MvB a minute)."""
    b = h.blocks
    tip_vsize = 0.0 if b["tx_count"][i] <= 1 else b["weight"][i] / 4
    above = np.cumsum(h.vsize_by_bucket[s][::-1].astype(float))[::-1]
    q = np.clip(above[FIRST:LAST + 1] - tip_vsize, 0, None)
    t = h.taken_at[s]
    lo = int(np.searchsorted(h.taken_at, t - 3600, side="left"))
    rise = np.clip(np.diff(h.vsize_by_bucket[lo:s + 1].astype(float), axis=0), 0, None)   # blocks only take away
    rise[np.diff(h.taken_at[lo:s + 1]) > 300] = 0.0                                        # a gap in the feed
    rate = rise.sum(axis=0) / max((t - h.taken_at[lo]) / 60, 1.0)
    return np.array([q, np.cumsum(rate[::-1])[::-1][FIRST:LAST + 1]]) / BLOCK_VSIZE


def _draws(k: int) -> tuple[np.ndarray, np.ndarray]:
    """Evenly spread draws, the same for every row and price: minutes until each of the next k blocks, times the
    error in the arrival rate; and the error in the queue, less the blocks already mined by then."""
    d = k + 2
    root = 2.0
    for _ in range(60):                                  # the generalised golden ratio: root**(d + 1) = root + 1
        root = (1 + root) ** (1 / (d + 1))
    u = (0.5 + np.outer(np.arange(1, DRAWS + 1), root ** -np.arange(1.0, d + 1))) % 1
    normal = np.vectorize(NormalDist().inv_cdf)
    waits = np.cumsum(-MEAN_WAIT * np.log(1 - u[:, :k]), axis=1)
    rate = np.exp(R_ERR * normal(u[:, k + 1]) - R_ERR**2 / 2)
    return waits * rate[:, None], Q_ERR * normal(u[:, k])[:, None] - np.arange(k)[None, :]


def chance(q: np.ndarray, r: np.ndarray, k: int) -> np.ndarray:
    """Chance that at least one of the next k blocks has room, for queues q filling at rates r."""
    minutes, shift = _draws(k)
    out = np.empty(len(q))
    for lo in range(0, len(q), 5_000):
        s = slice(lo, lo + 5_000)
        queued = q[s, None, None] + np.maximum(r[s], 1e-5)[:, None, None] * minutes + shift
        out[s] = (queued < ROOM).any(axis=2).mean(axis=1)
    return out


def _bucket(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every bid: its bucket, and how far up it the bid is, evenly in log g."""
    lg = np.log(grid)
    j = np.clip(np.searchsorted(LOG_EDGES, lg + 1e-9, side="right") - 1, 0, len(EDGES) - 2)
    return j, np.clip((lg - LOG_EDGES[j]) / (LOG_EDGES[j + 1] - LOG_EDGES[j]), 0, 1)


def bucket_shares(thr: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """For every bid, the share of its bucket's cheapest seats (those in `thr`) at or below it. Three more seats spread
    evenly over the bucket keep the share sensible where few blocks landed."""
    j, even = _bucket(grid)
    seats = np.sort(thr[np.isfinite(thr)])
    below = lambda x: np.searchsorted(seats, x)
    start, end = below(EDGES[j] - 1e-9), below(EDGES[j + 1] - 1e-9)
    upto = np.clip(np.searchsorted(seats, grid + 1e-9, side="right"), start, end)
    return (upto - start + 3 * even) / (end - start + 3)


def curve(lv: np.ndarray, grid: np.ndarray, k: int, shares: np.ndarray | None = None) -> np.ndarray:
    """The formula's chance for every row of levels (rows, 2, edges) and every bid: (rows, grid), rising in the bid.
    shares (see `bucket_shares`): how the chance rises inside a bucket; evenly in log g without them."""
    n, _, e = lv.shape
    at_edge = np.maximum.accumulate(chance(lv[:, 0].ravel(), lv[:, 1].ravel(), k).reshape(n, e), axis=1)
    j, even = _bucket(grid)
    a = even if shares is None else shares
    return at_edge[:, j] * (1 - a) + at_edge[:, j + 1] * a


def mix(F: np.ndarray, lv: np.ndarray, grid: np.ndarray, k: int, weight: float = WEIGHT,
        shares: np.ndarray | None = None) -> np.ndarray:
    """The trained model's curves F (rows, grid) averaged with the formula's (module docstring)."""
    M = (1 - weight) * F + weight * curve(lv, grid, k, shares)
    j = int(np.searchsorted(grid, SPLIT))
    M[:, :j] = F[:, :j] * (M[:, j] / np.clip(F[:, j], 1e-3, None))[:, None]
    return np.maximum.accumulate(np.clip(M, 0, 1), axis=1)
