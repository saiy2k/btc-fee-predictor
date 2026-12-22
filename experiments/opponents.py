"""mempool.space and Bitcoin Core as recorded on the live board, scored at any horizon (model_a/opponents.py).

    uv run python -m experiments.opponents [--db live/bids.sqlite]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

from core.cost import TX_VSIZE
from model_a.opponents import DB, load

# The duels the user chose on 14 Dec 2026: opponent column -> horizon k.
DUELS = [
    ("mp_fastest", 1), ("mp_fastest_int", 1),
    ("core_2", 2),
    ("core_3", 3), ("mp_halfhour", 3),
]


def score(df: pd.DataFrame, col: str, k: int) -> dict:
    d = df[[col, f"min_next_{k}"]].dropna()
    on = d[col].to_numpy() >= d[f"min_next_{k}"].to_numpy()
    return {"opponent": col, "k": k, "bids": len(d), "on_time": float(on.mean()) if len(d) else math.nan,
            "cost": float(d[col].mean() * TX_VSIZE) if len(d) else math.nan}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DB)
    a = ap.parse_args()
    df = load(a.db)
    print(f"{len(df)} tips with quotes, {df['tip_height'].min()}-{df['tip_height'].max()}")
    for day, g in [("all", df)] + list(df.groupby("day")):
        print(f"\n== {day} ({len(g)} tips) ==")
        for col, k in DUELS + [("core_1", 1), ("mp_halfhour", 2), ("mp_hour", 3), ("core_6", 6)]:
            s = score(g, col, k)
            print(f"  {col:16s} k={k}  bids {s['bids']:4d}  on time {s['on_time']:6.1%}  cost {s['cost']:7.1f} sats")


if __name__ == "__main__":
    main()
