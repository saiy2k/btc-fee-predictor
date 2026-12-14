"""Model A on the live board: the CDF models from model_a/live_model.py (next block, and within 6).

At block N it builds a live History (core.features) from the collector's block table and johoe's
2-hour feed as fetched at bid time, computes the same inputs as training (model_a.wide.live_inputs),
asks the model for the chance that each bid on the grid is on time, and bids the grid point that
minimises bid - lambda x chance. lambda and the rival's margin were set on days the model never
trained on (model_a/live_model.py).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from core.features import History
from core.mempool import FEE_BUCKETS

MODELS = Path(__file__).resolve().parent.parent / "models"


@lru_cache(maxsize=4)
def _model(k: int = 1):
    import lightgbm as lgb
    d = MODELS / f"model_a_h{k}"
    meta = json.loads((d / "meta.json").read_text())
    boosters = [lgb.Booster(model_file=str(p)) for p in sorted(d.glob("seed*.txt"))]
    return meta, boosters


def model_version(k: int = 1) -> str:
    try:
        return _model(k)[0]["version"]
    except FileNotFoundError:
        return "missing"


def rival_margin(k: int = 1) -> float:
    return float(_model(k)[0]["rival_margin"])


def history_from(blocks: list[dict], johoe_rows: list, now: float) -> History:
    """A live History: recent blocks from the collector (oldest first) and johoe rows up to now."""
    rows = sorted((r for r in johoe_rows if r[0] <= now), key=lambda r: r[0])
    n = len(FEE_BUCKETS)
    rows = [r for r in rows if len(r[2]) == n]
    taken_at = np.array([r[0] for r in rows], dtype=np.int64)
    vb = np.array([r[2] for r in rows], dtype=np.int64).reshape(-1, n)
    cols = {
        "height": np.array([b["height"] for b in blocks]),
        "timestamp": np.array([b["timestamp"] for b in blocks]),
        "weight": np.array([b["weight"] for b in blocks]),
        "tx_count": np.array([b["tx_count"] for b in blocks]),
        "fee_p50": np.array([b["fee_p50"] if b["fee_p50"] is not None else math.nan for b in blocks], dtype=float),
        "fee_p90": np.array([b["fee_p90"] if b["fee_p90"] is not None else math.nan for b in blocks], dtype=float),
        "threshold": np.array([b["threshold"] for b in blocks], dtype=float),
        # Raw feerates understate thresholds; the training history never trusts them either.
        "clean": np.array([b["fee_source"] != "summary-raw" or b["tx_count"] <= 1 for b in blocks]),
    }
    return History(cols, taken_at, vb.sum(axis=1), vb, now=now)


def model_bid(blocks: list[dict], johoe_text: str, now: float, tip_height: int, k: int = 1) -> tuple[float, str]:
    from model_a.live_model import chances
    from model_a.wide import live_inputs
    meta, boosters = _model(k)
    johoe_rows = json.loads(johoe_text)
    h = history_from(blocks, johoe_rows, now)
    row = live_inputs(h, tip_height)
    X = np.array([[row[f] for f in meta["features"]]], dtype=float)
    grid = np.array(meta["grid"])
    F = chances(boosters, X, np.array([row["log_thr_last"]]), grid)[0]
    j = int(np.argmin(grid - meta["lam"] * F))
    raw = {"chance_on_time": round(float(F[j]), 4), "lam": meta["lam"],
           "snapshot_at": int(h.taken_at[h.snapshot_index(tip_height)]),
           "inputs": {k: round(float(row[k]), 5) for k in meta["features"]}}
    return float(grid[j]), json.dumps(raw)
