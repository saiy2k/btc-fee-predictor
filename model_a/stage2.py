"""Stage 2: sharpen the CDF model's chances with mempool.space's projected blocks (live data only).

The main model (stage 1) is trained on months of johoe's mempool log, whose feerate buckets cannot
tell 0.13 from 0.19 sat/vB: in the cheap camp it has to guess the level from recent blocks. Since
8 December 2026 the live board has stored mempool.space's projected next blocks at every tip
(/api/v1/fees/mempool-blocks), with exact feerate percentiles. When the next block is cheap, its
threshold is within 1% of the first projected block's 10th percentile half the time
(docs/beat-mempool-core-log.md, section 5).

Stage 2 is a small logistic regression on (tip, bid) pairs from the live board only:

    P(on time | g) = sigmoid(w . [logit F1(g), steps of log(g / projected levels), ...])

F1 is stage 1's chance. Its few weights are refitted on every day the live board has seen, and it
is walked forward like stage 1: a day is only ever scored by weights fitted on earlier days.
"""

from __future__ import annotations

import json
import math
import sqlite3

import numpy as np

# Where g sits against a projected block's 10th-percentile feerate: steps just around it.
STEPS = (-0.04, -0.02, 0.0, 0.01, 0.02, 0.04, 0.08, 0.15)
EPS = 1e-4


def projected(raw: str | None) -> dict | None:
    """The levels stage 2 reads from one mempool-blocks answer: p10 and median of the first 3 blocks."""
    if not raw:
        return None
    try:
        b = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not b:
        return None
    out = {}
    for i in range(3):
        blk = b[min(i, len(b) - 1)]
        out[f"p10_{i + 1}"] = float(blk["feeRange"][1])
        out[f"med_{i + 1}"] = float(blk["medianFee"])
    out["n_blocks"] = len(b)
    return out


def snapshots(con: sqlite3.Connection) -> dict[int, dict]:
    rows = con.execute("select tip_height, mempool_blocks from snapshots where mempool_blocks is not null")
    return {h: p for h, raw in rows if (p := projected(raw)) is not None}


def design(F1: np.ndarray, grid: np.ndarray, proj: dict, k: int) -> np.ndarray:
    """Inputs for every grid bid of one tip: (len(grid), n_inputs)."""
    lg = np.log(grid)
    z = np.log(np.clip(F1, EPS, 1 - EPS) / np.clip(1 - F1, EPS, 1))
    cols = [z]
    # The cheapest of the next k projected templates is the one a within-k bid has to clear.
    p10 = min(proj[f"p10_{i}"] for i in range(1, k + 1))
    rel = lg - math.log(p10)
    cols += [(rel >= s).astype(float) for s in STEPS]
    cols.append(np.full_like(lg, float(proj["p10_1"] >= 0.9)))       # the first template is all 1 sat/vB or more
    cols.append(np.full_like(lg, math.log(proj["med_1"])))
    cols.append((lg >= math.log(max(proj["med_1"], 1e-3))).astype(float))
    return np.column_stack(cols)


def fit(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, C: float = 1.0):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=C, max_iter=2000)
    m.fit(X, y, sample_weight=w)
    return m


def apply(model, F1: np.ndarray, grid: np.ndarray, proj: dict | None, k: int) -> np.ndarray:
    """Stage-2 chances for one tip, non-decreasing in g. Without a projection, stage 1's chances."""
    if model is None or proj is None:
        return F1
    p = model.predict_proba(design(F1, grid, proj, k))[:, 1]
    return np.maximum.accumulate(p)


# --- live: coefficients saved as JSON, applied with numpy alone ------------------------------------------

def save(model, path, **info) -> None:
    import json as _json
    import time as _time
    d = {"coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]), "steps": list(STEPS),
         "trained_at": int(_time.time()), **info}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(_json.dumps(d, indent=1))
    tmp.replace(path)


class Saved:
    """A stage-2 model read back from JSON; same interface as the sklearn one for apply()."""

    def __init__(self, d: dict):
        if tuple(d["steps"]) != STEPS:
            raise ValueError("stage-2 file was written for other steps")
        self.coef = np.array(d["coef"])
        self.intercept = float(d["intercept"])
        self.info = d

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = 1 / (1 + np.exp(-(X @ self.coef + self.intercept)))
        return np.column_stack([1 - p, p])
