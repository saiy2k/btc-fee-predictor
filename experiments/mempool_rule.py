"""mempool.space's fee quotes, rebuilt for any past block from johoe's mempool log.

The live board has recorded the real quotes only since 8 December. But mempool.space publishes how it makes
them: cut the queue into projected blocks, take the median feerate of each, then apply a few floors and
offsets (its backend, src/api/fee-api.ts). `rule` is that recipe. Fed with the projected blocks recorded live
it gives back the quotes recorded live. Fed with projected blocks cut from johoe's log, it gives an
opponent for history that behaves like mempool.space through spikes and quiet spells, instead of a stand-in
(experiments/duel_sim_hist.py).

Core's estimate cannot be rebuilt this way: it follows single transactions, which johoe's log does not have.

    uv run python -m experiments.mempool_rule          # check both steps against the live board
"""

from __future__ import annotations

import json
import math
import sqlite3

import numpy as np
import pandas as pd

from core.features import History, MissingInput
from core.mempool import FEE_BUCKETS
from experiments.opponents import DB

BUCKETS = np.array(FEE_BUCKETS, dtype=float)
BLOCK = 997_900.0       # vbytes in a projected block, as recorded
N_BLOCKS = 8            # the last one holds the rest of the queue
LEAN = 2.0              # inside a bucket feerates crowd at its lower edge (1, 2, 3 sat/vB): position ** LEAN


def _median(b: dict, following: dict | None, previous: float | None, step: float, floor: float) -> float:
    fee = (b["medianFee"] + previous) / 2 if previous else b["medianFee"]
    if b["blockVSize"] <= 500_000:
        return floor
    if b["blockVSize"] <= 950_000 and following is None:
        return max(round(fee * (b["blockVSize"] - 500_000) / 500_000 / step) * step, floor)
    return math.ceil(fee / step - 1e-9) * step


def rule(blocks: list[dict], step: float) -> tuple[float, float]:
    """(fastestFee, halfHourFee) before the precise quotes' offsets, rounded up to `step` sat/vB."""
    floor = max(step, 0.001)
    f, prev = [], None
    for i in range(3):
        prev = _median(blocks[i], blocks[i + 1] if i + 1 < len(blocks) else None, prev, step, floor) if i < len(blocks) else floor
        f.append(prev)
    hour = max(f[2], floor)
    half = max(f[1], hour)
    return max(f[0], half), half


def quotes(blocks: list[dict]) -> dict[str, float]:
    """The three quotes of this run's duels, named as in experiments/opponents.py."""
    fast, half = rule(blocks, 0.001)
    return {"mp_fastest": max(fast + 0.5, 1.0), "mp_fastest_int": rule(blocks, 1.0)[0], "mp_halfhour": max(half + 0.25, 0.5)}


def projected(h: History, i: int, s: int) -> list[dict]:
    """Projected blocks cut from johoe's queue at snapshot s, once tip i has taken its own vbytes off the top."""
    b = h.blocks
    tip = 0.0 if b["tx_count"][i] <= 1 else b["weight"][i] / 4
    above = np.r_[np.cumsum(h.vsize_by_bucket[s][::-1].astype(float))[::-1], 0.0]
    left = max(above[0] - tip, 0.0)
    out = []
    for j in range(N_BLOCKS):
        size = left - j * BLOCK if j == N_BLOCKS - 1 else min(BLOCK, left - j * BLOCK)
        if size <= 0:
            break
        at = tip + j * BLOCK + size / 2
        e = min(max(int(np.searchsorted(-above, -at, side="right")) - 1, 0), len(BUCKETS) - 1)
        lo = max(BUCKETS[e], 0.1)
        hi = BUCKETS[e + 1] if e + 1 < len(BUCKETS) else 1.5 * lo
        up = (above[e] - at) / max(above[e] - above[e + 1], 1.0)
        out.append({"medianFee": lo * (hi / lo) ** (up ** LEAN), "blockVSize": size})
    return out


def rebuilt(heights: np.ndarray) -> pd.DataFrame:
    """mempool.space's quotes right after each of these 2026 tips, from johoe's log (NaN where the log has a gap)."""
    from model_a.dataset import ERAS, load_history
    h = load_history(max(ERAS["2026"].start_height, int(np.min(heights)) - 12), None)
    rows = []
    for x in heights:
        try:
            rows.append(quotes(projected(h, h.index(int(x)), h.snapshot_index(int(x)))))
        except (MissingInput, KeyError):
            rows.append(dict.fromkeys(("mp_fastest", "mp_fastest_int", "mp_halfhour"), math.nan))
    return pd.DataFrame(rows, index=[int(x) for x in heights])


def main() -> None:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    from experiments.opponents import load
    real = load().set_index("tip_height")[["mp_fastest", "mp_fastest_int", "mp_halfhour"]]
    snap = {h: json.loads(b) for h, b in con.execute("select tip_height, mempool_blocks from snapshots where mempool_blocks is not null")}
    given = pd.DataFrame({h: quotes(b) for h, b in snap.items()}).T
    from model_a.dataset import load_history
    last = int(load_history(int(real.index.min()), None).blocks["height"][-1])
    ours = rebuilt(np.array([h for h in real.index if h <= last]))
    for name, est in (("the rule on the recorded projected blocks", given), ("the rule on projected blocks cut from johoe's log", ours)):
        print(name)
        for c in real:
            x = pd.concat([real[c].rename("real"), est[c].rename("est")], axis=1).dropna()
            e = np.abs(np.log(x.est / x.real))
            print(f"  {c:15s} {len(x)} tips: mean quote {x.real.mean():.3f}, rebuilt {x.est.mean():.3f}; within 0.3%: {np.mean(e < .003):.0%},"
                  f" within 5%: {np.mean(e < .05):.0%}, within 20%: {np.mean(e < .2):.0%}")


if __name__ == "__main__":
    main()
