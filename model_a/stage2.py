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


COMPLETE = 0.7      # a projection must hold at least this share of johoe's queue


def share(raw: str | None, johoe: str | None) -> float | None:
    """How much of the queue in johoe's newest row a mempool-blocks answer holds. None if either is unreadable.

    Normally 0.94 to 1.05. From 15 December 2026, 14:13 UTC, some of mempool.space's servers had just restarted
    and answered with a fifth of the queue: their projected blocks were padded with cheaper transactions than
    blocks really take (run log, section 22)."""
    try:
        return sum(b["blockVSize"] for b in json.loads(raw)) / sum(json.loads(johoe)[-1][2])
    except (TypeError, ValueError, KeyError, IndexError, ZeroDivisionError):
        return None


def complete(raw: str | None, johoe: str | None) -> bool:
    """Whether a mempool-blocks answer holds (nearly) the whole queue. Without johoe's feed it gets the benefit of the doubt."""
    s = share(raw, johoe)
    return raw is not None and (s is None or s >= COMPLETE)


def projected(raw: str | None, johoe: str | None = None) -> dict | None:
    """The levels stage 2 reads from one mempool-blocks answer: p10 and median of the first 3 blocks. None if there
    is no answer, or it misses much of the queue."""
    if not raw or not complete(raw, johoe):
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
    """Every live tip with a complete projection: {tip: its levels}."""
    rows = con.execute("select tip_height, mempool_blocks, johoe from snapshots where mempool_blocks is not null")
    return {h: p for h, raw, johoe in rows if (p := projected(raw, johoe)) is not None}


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
    m = LogisticRegression(alpha=1 / C, max_iter=2000)
    m.fit(X, y, sample_weight=w)
    return m


def apply(model, F1: np.ndarray, grid: np.ndarray, proj: dict | None, k: int, landings=None) -> np.ndarray:
    """Stage-2 chances for one tip, non-decreasing in g. Without a projection, stage 1's chances.
    With `landings` (see `land`), the average of the regression's curve and the landing curve."""
    if model is None or proj is None:
        return F1
    p = model.predict_proba(design(F1, grid, proj, k))[:, 1]
    if landings is not None and len(landings):
        p = (p + land(F1, grid, proj, k, landings)) / 2
    return np.maximum.accumulate(p)


# --- the landing curve: a second, simpler way to use the projected blocks (run log, section 18) -----------
# Stage 1 says how likely a cheap block is; if one comes, its cheapest seat lands within a percent or two of
# the projected block's. So below `split` the curve is stage 1's chance at `split`, spread over prices the
# way earlier live blocks landed around their projected seat. Nothing is fitted, only remembered.

LAND_WIDTH = 0.0025     # each remembered landing is smeared by a quarter of a percent
LAND_STRAY = 0.05       # chance kept for landings unlike any seen, spread over +-30%
CHEAP_TOP = 0.8         # with a projected seat at or above this there is no cheap camp to land in


def seat(proj: dict, k: int) -> float:
    """Cheapest seat of the projected next k blocks."""
    return min(proj[f"p10_{i}"] for i in range(1, k + 1))


def split_of(s: float) -> float:
    """Prices below this count as the cheap camp when the projected seat is s."""
    return min(1.25 * s, 0.9)


def landing(thr: float, proj: dict, k: int) -> float | None:
    """log(threshold / projected seat) of a block that came out cheap, or None if it did not."""
    s = seat(proj, k)
    return math.log(thr / s) if s < CHEAP_TOP and thr < split_of(s) else None


def land(F1: np.ndarray, grid: np.ndarray, proj: dict, k: int, landings) -> np.ndarray:
    s = seat(proj, k)
    if s >= CHEAP_TOP:
        return F1
    past = np.asarray(landings, dtype=float)
    below = lambda x: ((1 - LAND_STRAY) * (1 / (1 + np.exp(-np.clip((x[:, None] - past) / LAND_WIDTH, -50, 50)))).mean(axis=1)
                       + LAND_STRAY * np.clip((x + 0.3) / 0.6, 0, 1))
    j = int(np.searchsorted(grid, split_of(s)))
    out = F1.copy()
    out[:j] = F1[j] * np.clip(below(np.log(grid[:j] / s)) / below(np.log(grid[j:j + 1] / s)), 0, 1)
    return np.maximum.accumulate(out)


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
        self.landings = d.get("landings")     # only in the files of teams that average in the landing curve
        self.shares = np.array(d["shares"]) if "shares" in d else None      # queue_formula.bucket_shares of its stage 1
        self.info = d

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = 1 / (1 + np.exp(-(X @ self.coef + self.intercept)))
        return np.column_stack([1 - p, p])
