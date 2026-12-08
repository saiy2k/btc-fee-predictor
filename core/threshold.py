"""The marginal feerate of a block: the single definition used everywhere.

Model A's labels, the simulator's confirmation rule and the live scorer all
call `threshold()`. A transaction broadcast before a block confirms in it if
its feerate is at or above the block's threshold.

    coinbase-only block     -> nothing confirms (infinity)
    well short of full      -> the 10th-percentile feerate, capped at 1 sat/vB
    otherwise               -> the 10th-percentile feerate
    and never below the relay floor

The 10th percentile is of *effective* feerates (a low-fee parent is rated with
the child that pays for it), by transaction count, as mempool.space reports it.

PLAN.md first said "if the block is not full, the minimum relay feerate".
Day 0 checked that against the data and found three cases it gets wrong:

* Empty blocks. About 0.3% of blocks hold only the coinbase. They confirm
  nothing, but the original rule let any transaction into them at the floor,
  and a hindsight oracle picks exactly those blocks.
* Pools with smaller templates. Some pools stop at 3.94-3.99 million weight
  units. Their blocks are full by their own limit, with the lowest feerate at
  90+ sat/vB in a spike. A weight test just under 4,000,000 called them "not
  full" and priced them at the floor. So only blocks below 3,900,000 are
  treated as not full here; the band in between keeps its 10th percentile.
* Miners that refuse sub-1 sat/vB. Since mid-2025 nodes relay down to
  0.1 sat/vB, but a not-full block mined while tens of vMB waited at
  0.1-0.2 sat/vB shows its miner took none of it. Its 10th percentile (1 or
  more) is the evidence; the relay floor of 0.1 is not.

The cap at 1 sat/vB on not-full blocks keeps the original intent: when a
block had room to spare, anything at 1 sat/vB would have got in, even if the
cheapest transactions it happened to contain paid more.
"""

from __future__ import annotations

import math

MAX_BLOCK_WEIGHT = 4_000_000

# Below this weight a block clearly had room to spare. Blocks between this and
# the limit are treated as full: pools reserve different amounts of space, and
# calling a full block "not full" is the costly mistake.
NOT_FULL_BELOW = 3_900_000

# Relay floor in sat/vB. Sub-1 sat/vB blocks first appear around height
# 900,000-904,000 (June-July 2025). The switch height is approximate; it only
# matters if 2025 data is added later.
SUB_1_ERA_START_HEIGHT = 902_000
LEGACY_FLOOR = 1.0
SUB_1_FLOOR = 0.1

NOTHING_CONFIRMS = math.inf


def relay_floor(height: int) -> float:
    return LEGACY_FLOOR if height < SUB_1_ERA_START_HEIGHT else SUB_1_FLOOR


def is_full(weight: int) -> bool:
    return weight >= NOT_FULL_BELOW


def threshold(height: int, weight: int, tx_count: int, fee_p10: float) -> float:
    """Marginal feerate of a block in sat/vB; infinity if it confirms nothing."""
    if tx_count <= 1:
        return NOTHING_CONFIRMS
    floor = relay_floor(height)
    if is_full(weight):
        return max(fee_p10, floor)
    return max(floor, min(fee_p10, LEGACY_FLOOR))


def plan_threshold(height: int, weight: int, fee_p10: float, cutoff: int = 3_990_000) -> float:
    """The rule as PLAN.md first stated it, kept to measure what the change is worth."""
    return fee_p10 if weight >= cutoff else relay_floor(height)
