"""mempool.space's and Bitcoin Core's quotes as the live board recorded them, with what each tip's next blocks cost.

The collector stores each external quote whole (`raw_response`), so every field
of mempool.space's recommended fees and every Core target can be scored at any
horizon k, not only the one its adapter was entered at.

A tip counts only if its bids were made before the next block arrived (status
on_time) and the k blocks after it all have usable thresholds (no raw-only
feerates), the same rule as live/scorer.py.

The bid log is read as data, read-only and by its path: the live trainers (model_a/duel_live.py,
model_a/stage2_live.py) check and fit on it, and experiments/opponents.py prints its scores.
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DB = Path(__file__).resolve().parent.parent / "live" / "bids.sqlite"

# (column, source adapter whose raw_response holds it, key in that JSON)
QUOTES = [
    ("mp_fastest", "mempool.space/fastestFee", "fastestFee"),
    ("mp_halfhour", "mempool.space/fastestFee", "halfHourFee"),
    ("mp_hour", "mempool.space/fastestFee", "hourFee"),
    ("mp_economy", "mempool.space/fastestFee", "economyFee"),
    ("mp_fastest_int", "mempool.space/fastestFee-integer", "fastestFee"),
    ("mp_halfhour_int", "mempool.space/fastestFee-integer", "halfHourFee"),
] + [(f"core_{t}", "bitcoin-core/target-2", str(t)) for t in (1, 2, 3, 4, 6, 12, 144)]


def connect_ro(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def thresholds(con: sqlite3.Connection) -> pd.Series:
    """Usable threshold per height; NaN where the block only has raw feerates."""
    rows = con.execute("select height, threshold, fee_source from blocks").fetchall()
    s = pd.Series({r["height"]: (r["threshold"] if r["fee_source"] != "summary-raw" else math.nan) for r in rows},
                  dtype=float)
    return s.sort_index()


def min_next(thr: pd.Series, tips: np.ndarray, k: int) -> np.ndarray:
    """Lowest threshold of blocks tip+1 .. tip+k; NaN if any is missing or unusable."""
    out = np.full(len(tips), math.nan)
    for i, t in enumerate(tips):
        vals = [thr.get(t + j, math.nan) for j in range(1, k + 1)]
        if all(not math.isnan(v) for v in vals):
            out[i] = min(vals)
    return out


def load(path: Path = DB) -> pd.DataFrame:
    """One row per tip: every external quote (sat/vB), bid time, and the lowest threshold of the next 1..6 blocks."""
    con = connect_ro(path)
    sources = sorted({src for _, src, _ in QUOTES})
    rows = con.execute(f"""
        select tip_height, tip_hash, contestant, bid_at, status, raw_response from bids
        where contestant in ({",".join("?" * len(sources))})
    """, sources).fetchall()
    tips: dict[str, dict] = {}
    for r in rows:
        d = tips.setdefault(r["tip_hash"], {"tip_height": r["tip_height"], "tip_hash": r["tip_hash"],
                                            "bid_at": r["bid_at"], "ok": True})
        d["ok"] &= r["status"] == "on_time"
        try:
            q = json.loads(r["raw_response"]) if r["status"] != "error" else {}
        except (TypeError, json.JSONDecodeError):
            q = {}
        for col, src, key in QUOTES:
            if src == r["contestant"] and key in q:
                d[col] = float(q[key])
    df = pd.DataFrame(tips.values()).sort_values("tip_height").reset_index(drop=True)
    first_seen = {r["height"]: r["first_seen"] for r in con.execute("select height, first_seen from blocks")}
    df["first_seen"] = df["tip_height"].map(first_seen)
    thr = thresholds(con)
    df["thr_tip"] = df["tip_height"].map(thr)
    for k in range(1, 7):
        df[f"min_next_{k}"] = min_next(thr, df["tip_height"].to_numpy(), k)
    df["day"] = pd.to_datetime(df["first_seen"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    return df[df["ok"]].reset_index(drop=True)

