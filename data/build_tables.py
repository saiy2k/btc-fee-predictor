"""Turn the raw pulls into the two Parquet tables from TECH_DESIGN section 2.1.

    uv run python -m data.build_tables            # both tables
    uv run python -m data.build_tables blocks     # blocks only
    uv run python -m data.build_tables mempool    # mempool snapshots only

blocks.parquet             one row per block, with the threshold
mempool_snapshots.parquet  one row per minute, pending vbytes per feerate bucket
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from core.threshold import is_full, plan_threshold, threshold

HERE = Path(__file__).parent
RAW_BLOCKS = HERE / "raw" / "blocks"
RAW_MEMPOOL = HERE / "raw" / "mempool"
OUT = HERE / "processed"

# Lower edge of each feerate bucket in johoe's log, sat/vB. Bucket i holds
# transactions paying at least FEE_BUCKETS[i] and less than FEE_BUCKETS[i+1].
FEE_BUCKETS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1, 1.2, 1.4, 1.7, 2, 2.5, 3, 4, 5, 6, 7, 8,
               10, 12, 14, 17, 20, 25, 30, 40, 50, 60, 70, 80, 100, 120, 140, 170, 200, 250, 300,
               400, 500, 600, 700, 800, 1000, 1200, 1400, 1700, 2000, 2500, 3000, 4000, 5000, 6000,
               7000, 8000, 10000]


def build_blocks() -> None:
    best: dict[int, dict] = {}
    for path in sorted(RAW_BLOCKS.glob("pages_*.jsonl")):
        with path.open() as f:
            for line in f:
                for b in json.loads(line)["blocks"]:
                    cur = best.get(b["height"])
                    if cur is None or (cur["fee_precision"] == "int" and b["fee_precision"] == "float"):
                        best[b["height"]] = b
    rows = [best[h] for h in sorted(best)]
    cols: dict[str, list] = {k: [] for k in (
        "height", "hash", "timestamp", "tx_count", "weight", "is_full",
        "fee_min", "fee_p10", "fee_p25", "fee_p50", "fee_p75", "fee_p90", "fee_max",
        "threshold", "threshold_plan", "fee_precision", "pool", "total_fees")}
    for b in rows:
        fr = b["fee_range"]
        cols["height"].append(b["height"])
        cols["hash"].append(b["hash"])
        cols["timestamp"].append(b["timestamp"])
        cols["tx_count"].append(b["tx_count"])
        cols["weight"].append(b["weight"])
        cols["is_full"].append(is_full(b["weight"]))
        for name, v in zip(("fee_min", "fee_p10", "fee_p25", "fee_p50", "fee_p75", "fee_p90", "fee_max"), fr):
            cols[name].append(float(v))
        cols["threshold"].append(threshold(b["height"], b["weight"], b["tx_count"], fr[1]))
        cols["threshold_plan"].append(plan_threshold(b["height"], b["weight"], fr[1]))
        cols["fee_precision"].append(b["fee_precision"])
        cols["pool"].append(b["pool"])
        cols["total_fees"].append(b["total_fees"])
    OUT.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), OUT / "blocks.parquet", compression="zstd")
    print(f"blocks.parquet: {len(rows)} blocks, heights {rows[0]['height']}-{rows[-1]['height']}")


def build_mempool() -> None:
    n = len(FEE_BUCKETS)
    OUT.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([
        ("taken_at", pa.int64()),
        ("tx_count", pa.int64()),
        ("total_vsize", pa.int64()),
        ("total_fee", pa.int64()),
        ("count_by_bucket", pa.list_(pa.int32(), n)),
        ("vsize_by_bucket", pa.list_(pa.int64(), n)),
        ("fee_by_bucket", pa.list_(pa.int64(), n)),
    ])
    writer = pq.ParquetWriter(OUT / "mempool_snapshots.parquet", schema, compression="zstd")
    total = bad = 0
    last_ts = 0

    def flush(batch: list) -> None:
        if not batch:
            return
        ts, counts, sizes, fees = zip(*batch)
        writer.write_table(pa.table({
            "taken_at": list(ts),
            "tx_count": [sum(c) for c in counts],
            "total_vsize": [sum(s) for s in sizes],
            "total_fee": [sum(x) for x in fees],
            "count_by_bucket": pa.array(counts, type=schema.field("count_by_bucket").type),
            "vsize_by_bucket": pa.array(sizes, type=schema.field("vsize_by_bucket").type),
            "fee_by_bucket": pa.array(fees, type=schema.field("fee_by_bucket").type),
        }, schema=schema))

    for path in sorted(RAW_MEMPOOL.glob("johoe_btc_*.log")):
        batch: list = []
        with path.open() as f:
            for line in f:
                line = line.strip().rstrip(",")
                try:
                    ts, counts, sizes, fees = json.loads(line)
                    ok = len(counts) == len(sizes) == len(fees) == n and ts > last_ts
                except (ValueError, TypeError):
                    ok = False
                if not ok:
                    bad += 1
                    continue
                last_ts = ts
                batch.append((ts, counts, sizes, fees))
                total += 1
                if len(batch) >= 50_000:
                    flush(batch)
                    batch = []
        flush(batch)
        print(f"  {path.name}: running total {total} snapshots")
    writer.close()
    print(f"mempool_snapshots.parquet: {total} snapshots, {bad} lines skipped")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "blocks"):
        build_blocks()
    if what in ("all", "mempool"):
        build_mempool()
