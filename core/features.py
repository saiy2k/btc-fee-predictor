"""Model A's inputs: one feature vector per block, the same code in training and live.

    build_features(history, tip_height) -> np.ndarray of len(FEATURE_NAMES)

The decision is made when block N (the tip) arrives. The vector reads only
blocks at or below the tip and one mempool snapshot from before the tip
arrived (core.mempool.snapshot_for_block). `History` holds those inputs; it
is filled from the Parquet tables in training (model_a/dataset.py) and from
the collector's database and johoe's live feed on the live benchmark.

Levels are relative to the last non-empty block's threshold, except that
threshold itself. Fees fell from a median 0.68 to 0.13 sat/vB in the cheaper
group of blocks over June-December 2026, so relative inputs hold up better
across that drift; the one absolute input lets the network see the
1 sat/vB line that some miners still refuse to go below.

The snapshot is the mempool just *before* the tip arrived, so it still holds
the tip's own transactions. The projected next blocks therefore start below
the tip's vsize: "next block 1" is the feerate at depth vsize(tip) + 1 MvB.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from core.mempool import (BLOCK_VSIZE, decision_snapshots, fee_at_depth, live_snapshot, match_arrivals,
                          vsize_at_or_above)
from core.threshold import relay_floor

WINDOW = 12            # blocks read, ending at the tip
LEVELS = 6             # recent thresholds used
DEPTHS = (1, 2, 4)     # projected next blocks whose bottom feerate is an input
MAX_SNAPSHOT_AGE = 900 # seconds before the header time; older means a gap in the feed
MAX_GAP_MIN = 120.0

FEATURE_NAMES = [
    "log_thr_last",                                     # log sat/vB, last non-empty block
    *[f"log_thr_lag{i}_rel" for i in range(1, LEVELS)], # earlier non-empty blocks, minus log_thr_last
    "share_last6_at_1plus",                             # share of those six at 1 sat/vB or more
    "tip_empty",
    "tip_fullness",                                     # weight / 4,000,000
    "log_tip_p50_rel", "log_tip_p90_rel",               # tip's median and 90th percentile over its threshold
    "log_gap_last_min",                                 # log1p of minutes between the last two header times
    "log_gap_avg6_min",                                 # log1p of the average over the last six
    *[f"log_fee_next{d}_rel" for d in DEPTHS],          # projected next blocks' bottom feerate, minus log_thr_last
    "log_mempool_blocks",                               # log1p of the whole mempool in blocks
    "log_pending_1plus_blocks",                         # log1p of what pays 1 sat/vB or more, tip removed, in blocks
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",       # UTC, from the tip's header time
]


class MissingInput(Exception):
    """The inputs for this block are incomplete; the reason is the message."""


@dataclass
class History:
    """Blocks and mempool snapshots, as available at decision time.

    `blocks` maps column name to an array sorted by height: height, timestamp,
    weight, tx_count, fee_p50, fee_p90, threshold, and clean (False where the
    fee figures are whole-number or raw-feerate ones and cannot be trusted).
    Snapshots are johoe rows sorted by time: taken_at, total_vsize and
    vsize_by_bucket (one row per snapshot, one column per FEE_BUCKETS entry).

    `now` is None in training, where every block's snapshot comes from
    core.mempool.decision_snapshots. Live, `now` is the moment the newest
    block (the tip) was first seen; no snapshot after it may exist, and the
    tip's snapshot comes from core.mempool.live_snapshot.
    """

    blocks: dict[str, np.ndarray]
    taken_at: np.ndarray
    total_vsize: np.ndarray
    vsize_by_bucket: np.ndarray
    now: float | None = None

    def __post_init__(self) -> None:
        h = self.blocks["height"]
        self._pos = {int(x): i for i, x in enumerate(h)}
        if self.now is not None and len(self.taken_at) and self.taken_at[-1] > self.now:
            raise ValueError("a live history cannot hold snapshots from after the decision")
        ts = self.blocks["timestamp"]
        self.arrival = match_arrivals(self.taken_at, self.total_vsize, ts, self.blocks["weight"] / 4)
        self.snapshots = decision_snapshots(self.taken_at, ts, self.arrival)
        if self.now is not None and len(h):
            self.snapshots[-1] = live_snapshot(self.taken_at, int(ts[-1]), self.arrival[-1], self.now)

    def index(self, height: int) -> int:
        try:
            return self._pos[height]
        except KeyError:
            raise MissingInput("block not on record") from None

    def snapshot_index(self, tip_height: int) -> int:
        i = self.index(tip_height)
        s = self.snapshots[i]
        if s is None:
            raise MissingInput("no snapshot before the tip arrived")
        if self.taken_at[s] < int(self.blocks["timestamp"][i]) - MAX_SNAPSHOT_AGE:
            raise MissingInput("snapshot too old")
        return s


def build_features(h: History, tip_height: int) -> np.ndarray:
    b = h.blocks
    i = h.index(tip_height)
    lo = i - WINDOW + 1
    if lo < 0 or b["height"][lo] != tip_height - WINDOW + 1:
        raise MissingInput("window incomplete")
    thr = b["threshold"][lo:i + 1]
    fin = np.flatnonzero(np.isfinite(thr))
    if len(fin) < LEVELS:
        raise MissingInput("too few non-empty blocks in window")
    # Only the blocks whose figures are inputs must be trustworthy: the last LEVELS non-empty ones and
    # the tip (until 14 Dec 2026 any untrusted block in the 12-block window refused the row, which on the
    # live board left about a fifth of tips without a model bid while fresh blocks waited for their
    # effective feerates).
    used = np.append(fin[-LEVELS:], WINDOW - 1)
    if not b["clean"][lo:i + 1][used].all():
        raise MissingInput("untrusted fee figures in window")
    recent = thr[fin[-LEVELS:]]
    log_last = math.log(recent[-1])
    lags = [math.log(x) - log_last for x in recent[-2::-1]]     # lag 1 is the block before the last
    share_1plus = float(np.mean(recent >= 1.0))

    floor = relay_floor(tip_height)
    tip_empty = b["tx_count"][i] <= 1
    tip_vsize = 0.0 if tip_empty else b["weight"][i] / 4
    if tip_empty:
        p50_rel = p90_rel = 0.0
    else:
        t = b["threshold"][i]
        p50_rel = math.log(max(b["fee_p50"][i], floor) / t)
        p90_rel = math.log(max(b["fee_p90"][i], floor) / t)

    ts = b["timestamp"][i - LEVELS:i + 1].astype(float)
    gap_last = min(max((ts[-1] - ts[-2]) / 60, 0.0), MAX_GAP_MIN)
    gap_avg = min(max((ts[-1] - ts[0]) / LEVELS / 60, 0.0), MAX_GAP_MIN)

    s = h.snapshot_index(tip_height)
    vb = h.vsize_by_bucket[s]
    next_rel = [math.log(fee_at_depth(vb, tip_vsize + d * BLOCK_VSIZE, floor)) - log_last for d in DEPTHS]
    pending_1plus = max(0.0, vsize_at_or_above(vb, 1) - tip_vsize)

    t_tip = int(b["timestamp"][i])
    hour = (t_tip % 86400) / 3600
    dow = ((t_tip // 86400) + 3) % 7          # 1 January 1970 was a Thursday; Monday is 0
    return np.array([
        log_last, *lags, share_1plus,
        float(tip_empty), b["weight"][i] / 4_000_000, p50_rel, p90_rel,
        math.log1p(gap_last), math.log1p(gap_avg),
        *next_rel,
        math.log1p(h.total_vsize[s] / BLOCK_VSIZE), math.log1p(pending_1plus / BLOCK_VSIZE),
        math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24),
        math.sin(2 * math.pi * dow / 7), math.cos(2 * math.pi * dow / 7),
    ])
