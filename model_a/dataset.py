"""Model A's training table: features at block N, and the thresholds that followed.

    uv run python -m model_a.dataset      # build data/processed/model_a_dataset.parquet

From your own code:

    from model_a.dataset import FEATURE_NAMES, load
    X, y, meta = load("train")            # y: log threshold of block N+1, natural log of sat/vB
    X, y, meta = load("val", horizon=6)   # y: log of the lowest threshold over N+1 .. N+6

Period: June 2026 to the end of blocks.parquet, the fee level Model A has to
bid at. Split by the tip's header time, and the first GAP blocks after each
boundary are dropped so no row's inputs or labels reach across it:

    train   1 June - 14 October 2026
    val     15 October - 14 November
    test    15 November - end of data (8 December). Look at it once, at the end.

Which rows are kept (TECH_DESIGN 2.3 and PLAN section 12):

* Every block in the 12-block window and in the label's blocks has trusted
  fee figures. Blocks that only ever came back with whole-number or raw
  feerates are never used.
* The snapshot is from before the tip arrived (core.mempool). Where the
  tip's arrival could not be found in the feed, an older snapshot that is
  certainly early enough stands in; the row is kept, because blocks without
  a found arrival are mostly cheap ones and dropping them would bias the
  labels. Rows are dropped only where the feed has a gap.
* A label is infinite when every block in its range was empty: nothing
  would have confirmed. `load` drops those rows unless keep_empty=True; the
  scorer counts them as misses for every contestant.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from core.features import FEATURE_NAMES, WINDOW, History, MissingInput, build_features
from core.mempool import FEE_BUCKETS

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
OUT = PROCESSED / "model_a_dataset.parquet"

START_HEIGHT = 951_975
HORIZONS = (1, 6, 24)
GAP = 144


def _utc(day: str) -> int:
    return int(dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.UTC).timestamp())


SPLIT_STARTS = [("train", _utc("2026-06-01")), ("val", _utc("2026-10-15")), ("test", _utc("2026-11-15"))]


def load_history(start_height: int = START_HEIGHT, end_height: int | None = None) -> History:
    """Blocks and snapshots from the Parquet tables, as a training History."""
    t = pq.read_table(PROCESSED / "blocks.parquet")
    lo = start_height - WINDOW
    mask = pc.greater_equal(t["height"], lo)
    if end_height is not None:
        mask = pc.and_(mask, pc.less_equal(t["height"], end_height))
    t = t.filter(mask).sort_by("height")
    blocks = {c: t[c].to_numpy() for c in ("height", "timestamp", "weight", "tx_count", "fee_p50", "fee_p90", "threshold")}
    # Empty blocks carry no fee figures at all, so their precision flag means nothing.
    blocks["clean"] = (t["fee_precision"].to_numpy(zero_copy_only=False) == "float") | (blocks["tx_count"] <= 1)

    t0, t1 = int(blocks["timestamp"].min()) - 3600, int(blocks["timestamp"].max()) + 3600
    s = pq.read_table(PROCESSED / "mempool_snapshots.parquet", columns=["taken_at", "total_vsize", "vsize_by_bucket"],
                      filters=[("taken_at", ">=", t0), ("taken_at", "<=", t1)]).sort_by("taken_at")
    vb = s["vsize_by_bucket"].combine_chunks().flatten().to_numpy().reshape(-1, len(FEE_BUCKETS))
    return History(blocks, s["taken_at"].to_numpy(), s["total_vsize"].to_numpy(), vb)


def split_of(ts: int) -> str:
    name = None
    for n, start in SPLIT_STARTS:
        if ts >= start:
            name = n
    return name or "before"


def labels(h: History, i: int) -> dict[str, float]:
    """Log of the lowest threshold over blocks N+1 .. N+k; NaN if a block is missing or untrusted."""
    b = h.blocks
    out = {}
    for k in HORIZONS:
        j = i + k
        if j >= len(b["height"]) or b["height"][j] != b["height"][i] + k or not b["clean"][i + 1:j + 1].all():
            out[f"y{k}"] = math.nan
            out[f"thr_next{k}"] = math.nan
            continue
        low = float(np.min(b["threshold"][i + 1:j + 1]))
        out[f"y{k}"] = math.log(low) if math.isfinite(low) else math.inf
        out[f"thr_next{k}"] = low
    return out


def build(h: History) -> tuple[pa.Table, Counter]:
    b = h.blocks
    rows: dict[str, list] = {c: [] for c in ("height", "timestamp", "split", "arrival_found", *FEATURE_NAMES,
                                             *[f"y{k}" for k in HORIZONS], *[f"thr_next{k}" for k in HORIZONS],
                                             "thr_last", "avg6")}
    skipped: Counter = Counter()
    boundary_seen: dict[str, int] = {}
    for i, height in enumerate(b["height"]):
        height = int(height)
        if height < START_HEIGHT:
            continue
        ts = int(b["timestamp"][i])
        split = split_of(ts)
        if split == "before":
            skipped["before 1 June 2026"] += 1
            continue
        first = boundary_seen.setdefault(split, height)
        if split != "train" and height < first + GAP:
            skipped["gap between splits"] += 1
            continue
        try:
            x = build_features(h, height)
        except MissingInput as e:
            skipped[str(e)] += 1
            continue
        lab = labels(h, i)
        if math.isnan(lab["y1"]):
            skipped["next block missing or untrusted"] += 1
            continue
        thr = b["threshold"][i - WINDOW + 1:i + 1]
        recent = thr[np.isfinite(thr)][-6:]
        rows["height"].append(height)
        rows["timestamp"].append(ts)
        rows["split"].append(split)
        rows["arrival_found"].append(h.arrival[i] is not None)
        for name, v in zip(FEATURE_NAMES, x):
            rows[name].append(float(v))
        for k, v in lab.items():
            rows[k].append(v)
        rows["thr_last"].append(float(recent[-1]))
        rows["avg6"].append(float(recent.mean()))
    return pa.table(rows), skipped


def load(split: str, horizon: int = 1, keep_empty: bool = False, path: Path = OUT):
    """(X, y, meta) for one split, as numpy arrays.

    X has one column per FEATURE_NAMES entry, unscaled. y is the log threshold
    target for the horizon. meta holds height, timestamp, thr_last (the last
    block's threshold, the baseline's bid), avg6 and thr_next (the target in
    sat/vB, what a bid is scored against).
    """
    t = pq.read_table(path, filters=[("split", "=", split)])
    y = t[f"y{horizon}"].to_numpy()
    keep = ~np.isnan(y) & (np.isfinite(y) | keep_empty)
    X = np.column_stack([t[n].to_numpy() for n in FEATURE_NAMES])[keep]
    meta = {"height": t["height"].to_numpy()[keep], "timestamp": t["timestamp"].to_numpy()[keep],
            "thr_last": t["thr_last"].to_numpy()[keep], "avg6": t["avg6"].to_numpy()[keep],
            "thr_next": t[f"thr_next{horizon}"].to_numpy()[keep]}
    return X, y[keep], meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    h = load_history()
    matched = sum(a is not None for a in h.arrival)
    print(f"history: {len(h.blocks['height'])} blocks, {len(h.taken_at)} snapshots, "
          f"arrival found for {matched} blocks ({matched / len(h.arrival):.1%})")
    table, skipped = build(h)
    pq.write_table(table, args.out, compression="zstd")
    split = table["split"].to_numpy(zero_copy_only=False)
    print(f"{args.out.name}: {table.num_rows} rows")
    for name, _ in SPLIT_STARTS:
        sel = split == name
        hts = table["height"].to_numpy()[sel]
        y1 = table["y1"].to_numpy()[sel]
        found = table["arrival_found"].to_numpy(zero_copy_only=False)[sel]
        print(f"  {name:5s} {sel.sum():6d} rows, heights {hts.min()}-{hts.max()}, "
              f"{np.isinf(y1).sum()} with an empty next block, {1 - found.mean():.1%} on a stand-in snapshot")
    print("skipped:")
    for reason, n in skipped.most_common():
        print(f"  {n:6d}  {reason}")


if __name__ == "__main__":
    main()
