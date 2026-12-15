"""How much could a better forecast of the coming arrivals save? (docs/beat-mempool-core-log.md, section 20)

The queue formula (model_a/queue_formula.py) assumes transactions keep arriving as fast as over the last
hour. Here it gets other rates instead: over other past windows, and the rate that really followed. The
last is an oracle: it cannot be had live, and no forecast can do better. Scored as experiments/formula_eval.py.

    uv run python -m experiments.arrivals_oracle
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from core.mempool import BLOCK_VSIZE
from experiments.formula_eval import score
from experiments.scoreboard2 import END, START, TARGETS
from model_a import queue_formula
from model_a.dataset import ERAS, load_history
from model_a.duel import queue_levels, walk

OUT = Path(__file__).resolve().parent / "results" / "arrivals_oracle.json"
PAST, NEXT = (30, 60, 120, 180), (10, 20, 30, 45)      # minutes
ORACLE_ERR = 0.1                                       # the rate's error left once it is known (live: R_ERR)


def rates(heights: np.ndarray) -> dict[str, np.ndarray]:
    """MvB a minute arriving at or above each edge, over windows before and after each tip's snapshot."""
    h = load_history(max(ERAS["2026"].start_height, int(heights.min()) - 12), None)
    now = h.taken_at[np.array([h.snapshot_index(int(x)) for x in heights])]
    rise = np.clip(np.diff(h.vsize_by_bucket.astype(float), axis=0), 0, None)
    rise[np.diff(h.taken_at) > 300] = 0.0
    above = np.cumsum(rise[:, ::-1], axis=1)[:, ::-1][:, queue_formula.FIRST:queue_formula.LAST + 1] / BLOCK_VSIZE
    total = np.vstack([np.zeros(above.shape[1]), np.cumsum(above, axis=0)])

    def mean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        lo = np.searchsorted(h.taken_at, a, side="left")
        hi = np.maximum(np.searchsorted(h.taken_at, b, side="right") - 1, lo)
        return (total[hi] - total[lo]) / np.maximum((h.taken_at[hi] - h.taken_at[lo]) / 60, 1.0)[:, None]
    return {**{f"last {m}": mean(now - 60 * m, now) for m in PAST}, **{f"next {m}": mean(now, now + 60 * m) for m in NEXT}}


def main() -> None:
    rows, r, live_err = [], None, queue_formula.R_ERR
    for k in (1, 2, 3):
        ws = [walk(k, "r14w_hl8", start=START, end=END, seeds=(s,)) for s in (0, 1)]
        w, ok = ws[0], np.isfinite(ws[0]["thr"])
        F = np.mean([x["F"][ok].astype(float) for x in ws], axis=0)
        if r is None:
            heights, r, lv = w["height"], rates(w["height"]), queue_levels(w["height"])
            assert np.allclose(r["last 60"], lv[:, 1])                        # the live formula's own rate
        at = np.searchsorted(heights, w["height"][ok])
        print(f"\n== within {k}: {ok.sum()} blocks; loss, then cost (sats) at {', '.join(f'{t:.0%}' for t in TARGETS[k])} on time ==")
        for name, rate in r.items():
            queue_formula.R_ERR = ORACLE_ERR if name.startswith("next") else live_err
            M = queue_formula.mix(F, np.stack([lv[:, 0], rate], axis=1)[at], w["grid"], k)
            s = score(k, M, w["grid"], w["thr"][ok], w["timestamp"][ok])
            rows.append({"k": k, "rate": name, **s})
            print(f"{name:8s} min {s['loss']:7.3f}" + "".join(f"{c:8.1f}" for c in s["all"].values()), flush=True)
        queue_formula.R_ERR = live_err
    OUT.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
