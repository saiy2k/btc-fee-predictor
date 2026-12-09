"""Jochen Hoenicke's 1-minute mempool snapshots: feerate depth and block arrival.

Each snapshot holds the pending vbytes in fixed feerate buckets (FEE_BUCKETS).
Training reads them from data/processed/mempool_snapshots.parquet; the live
collector reads the same feed's newest rows, so both see one source.

When did a block arrive? History has no first_seen, only header timestamps,
and those are poor clocks. Of the first 160 blocks the live collector saw, a
quarter carried a header time *after* the collector had already seen the block,
by up to 468 seconds; the rest were 0-90 seconds before it. Taking "the last
snapshot at or before the header time" would therefore often hand the model a
mempool from after the block arrived, which the leakage rule forbids.

The mempool itself records the arrival: when a block lands, johoe's node drops
its transactions and the total falls within one snapshot step, typically by
0.7-0.97 of the block's size against +20-120 kvB of inflow a minute in late
2026. The fall is smaller when johoe's node never had some of the block's
transactions, which is common for blocks that dig deep into sub-1 sat/vB
fees, and two blocks a minute apart can share one fall.

`match_arrivals` pairs blocks with falls, cautiously: a block that cannot be
matched with confidence gets None rather than a guess. `decision_snapshots`
then picks, for every block, a snapshot that is from before its arrival: the
one before its fall when matched, otherwise an older one that is certainly
early enough. No block is dropped for lack of a match, because unmatched
blocks are not a random sample: they are mostly cheap ones (checked on the
June-December 2026 data, 9 December 2026).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# Lower edge of each feerate bucket in johoe's log, sat/vB. Bucket i holds
# transactions paying at least FEE_BUCKETS[i] and less than FEE_BUCKETS[i+1].
FEE_BUCKETS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1, 1.2, 1.4, 1.7, 2, 2.5, 3, 4, 5, 6, 7, 8,
               10, 12, 14, 17, 20, 25, 30, 40, 50, 60, 70, 80, 100, 120, 140, 170, 200, 250, 300,
               400, 500, 600, 700, 800, 1000, 1200, 1400, 1700, 2000, 2500, 3000, 4000, 5000, 6000,
               7000, 8000, 10000]

BLOCK_VSIZE = 1_000_000          # vbytes in a full block (4,000,000 weight units)

# Arrival matching.
DROP_MIN = 100_000               # inflow keeps the mempool growing, so a net fall this large is a block or
                                 # a purge. Falls too small to match still stop the search (see match_arrivals).
DROP_MAX = 6 * BLOCK_VSIZE       # a larger fall is a node restart or purge, not blocks
MAX_STEP = 180                   # seconds; across a longer gap the arrival minute is unknown
MIN_MATCH_VSIZE = 600_000        # smaller blocks are not matched: their fall can hide in the inflow
MATCH_SHARE = 0.4                # a block takes a fall only if this share of its size is left in it
MERGE_ROOM = 0.05                # more than this share left in the previous block's fall: it may hold part of this block
ARRIVAL_BEFORE_HEADER = 600      # a block may arrive this long before its header time (header stamped ahead)...
ARRIVAL_AFTER_HEADER = 120       # ...or this long after it. Seen: 583 before, 89 after.


def fee_at_depth(vsize_by_bucket: Sequence[float], depth_vb: float, floor: float) -> float:
    """Lowest feerate that sits within the top `depth_vb` vbytes of the mempool.

    Buckets are walked from the highest feerate down. Inside the bucket where
    the running total reaches the depth, the feerate is interpolated linearly
    between the bucket's edges. A mempool shallower than the depth returns the
    relay floor, as does any depth that lands below it.
    """
    cum = 0.0
    for i in range(len(FEE_BUCKETS) - 1, -1, -1):
        v = float(vsize_by_bucket[i])
        if v > 0 and cum + v >= depth_vb:
            lo = FEE_BUCKETS[i]
            hi = FEE_BUCKETS[i + 1] if i + 1 < len(FEE_BUCKETS) else lo
            frac = (depth_vb - cum) / v          # share of this bucket needed, from its top
            return max(floor, hi - frac * (hi - lo))
        cum += v
    return floor


def vsize_at_or_above(vsize_by_bucket: Sequence[float], feerate: float) -> float:
    """Pending vbytes paying at least `feerate`, which must be a bucket edge."""
    i = FEE_BUCKETS.index(feerate)
    return float(np.sum(vsize_by_bucket[i:]))


def find_falls(taken_at: np.ndarray, total_vsize: np.ndarray) -> np.ndarray:
    """Indices of snapshots whose total fell by DROP_MIN..DROP_MAX since the previous one."""
    delta = np.diff(np.asarray(total_vsize, dtype=float), prepend=np.nan)
    step = np.diff(np.asarray(taken_at), prepend=-10**9)
    return np.flatnonzero((delta <= -DROP_MIN) & (delta >= -DROP_MAX) & (step <= MAX_STEP))


def match_arrivals(taken_at: np.ndarray, total_vsize: np.ndarray,
                   block_ts: Sequence[int], block_vsize: Sequence[float]) -> list[int | None]:
    """For each block, in height order, the index of the first snapshot after it arrived, or None.

    Errors in one direction are harmless and in the other they leak: a block
    matched to an earlier fall only gets a staler snapshot, while a block
    matched to the next block's fall would see the mempool after it arrived.
    So a block is matched only where that cannot happen through a skipped
    fall:

    * If the previous block's fall has more than MERGE_ROOM of this block's
      size left over, the two may have arrived together. The block shares that
      fall if MATCH_SHARE of its size is left, and is unmatched otherwise.
    * Otherwise it may take only the first fall after the previous match that
      lies in its window around the header time. If that fall is too small to
      hold MATCH_SHARE of the block, the block is unmatched; it never skips a
      fall to take a later one.
    * Blocks under MIN_MATCH_VSIZE are unmatched.

    Only earlier blocks and the snapshots around a block's own arrival are
    read, so adding later blocks cannot change a block's match.
    """
    taken_at = np.asarray(taken_at)
    delta = np.diff(np.asarray(total_vsize, dtype=float), prepend=np.nan)
    drops = find_falls(taken_at, total_vsize)
    room = {int(i): -float(delta[i]) for i in drops}

    out: list[int | None] = []
    last = -1                       # index of the most recent matched fall
    prev_matched = False
    for ts, v in zip(block_ts, block_vsize):
        found = None
        if v < MIN_MATCH_VSIZE:
            pass
        elif prev_matched and room[last] > MERGE_ROOM * v:
            if room[last] >= MATCH_SHARE * v:
                found = last
        else:
            lo, hi = ts - ARRIVAL_BEFORE_HEADER, ts + ARRIVAL_AFTER_HEADER + 60   # the fall shows up to a step later
            for i in drops[int(np.searchsorted(drops, last, side="right")):]:
                i = int(i)
                if taken_at[i] < lo:
                    continue
                if taken_at[i] <= hi and room[i] >= MATCH_SHARE * v:
                    found = i
                break
        if found is not None:
            room[found] -= v
            last = found
        prev_matched = found is not None
        out.append(found)
    return out


def decision_snapshots(taken_at: np.ndarray, block_ts: Sequence[int],
                       arrivals: Sequence[int | None]) -> list[int | None]:
    """For each block, the newest snapshot certainly taken before it arrived (history).

    Matched block: the snapshot before its fall, and no later than its header
    time. Unmatched block: the newest snapshot no later than both its header
    time and the latest moment known to precede its arrival, which is the
    later of the previous matched block's pre-fall snapshot and the header time
    minus ARRIVAL_BEFORE_HEADER. None where the feed has nothing that early.
    """
    taken_at = np.asarray(taken_at)
    out: list[int | None] = []
    bound = -np.inf                  # a time known to precede the current block's arrival
    for ts, a in zip(block_ts, arrivals):
        if a is not None:
            i = min(a - 1, int(np.searchsorted(taken_at, ts, side="right")) - 1)
            if a >= 1:
                bound = max(bound, float(taken_at[a - 1]))
        else:
            cutoff = min(float(ts), max(bound, float(ts) - ARRIVAL_BEFORE_HEADER))
            i = int(np.searchsorted(taken_at, cutoff, side="right")) - 1
            bound = max(bound, float(ts) - ARRIVAL_BEFORE_HEADER)
        out.append(i if i >= 0 else None)
    return out


def live_snapshot(taken_at: np.ndarray, block_ts: int, arrival: int | None, now: float) -> int | None:
    """The snapshot for a block first seen at `now` (live).

    The newest row no later than `now` and the header time, and before the
    block's fall if the feed already shows it.
    """
    i = int(np.searchsorted(np.asarray(taken_at), min(now, float(block_ts)), side="right")) - 1
    if arrival is not None:
        i = min(i, arrival - 1)
    return i if i >= 0 else None
