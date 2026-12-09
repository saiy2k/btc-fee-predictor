"""Replace whole-number fee figures with ones computed from each block's transactions.

    uv run python -m data.repair_blocks --start 951975 --end 979273

Some blocks only come back from mempool.space's block list with Bitcoin Core's
whole-number percentiles (`fee_precision = 'int'`). For each such block in the
range this fetches /api/v1/block/<hash>/summary, one call per block of about
0.3-0.6 MB, and computes the percentiles with core/blockstats.py.

A summary is accepted only if it carries effective feerates. Raw feerates
understate today's thresholds badly (a median 0.43 times the effective figure
in the Day 0 sample), so a raw-only answer is noted and the block left as it is.
Blocks from the last few hours often come back raw-only; running the script
again later asks for them again.

Repaired blocks are appended to data/raw/blocks/pages_repair_<start>_<end>.jsonl
in the same shape as the original pulls; `data.build_tables` then prefers them.
The script can be stopped and restarted.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from core.blockstats import fee_stats
from data.fetch_blocks import BASE, RAW_DIR, Throttle, get_json


def load_best() -> dict[int, dict]:
    best: dict[int, dict] = {}
    for path in sorted(RAW_DIR.glob("pages_*.jsonl")):
        with path.open() as f:
            for line in f:
                for b in json.loads(line)["blocks"]:
                    cur = best.get(b["height"])
                    if cur is None or (cur["fee_precision"] == "int" and b["fee_precision"] == "float"):
                        best[b["height"]] = b
    return best


def repair(client, throttle, block: dict, stats: dict, tries: int = 3) -> dict | None:
    # Which backend answers varies from call to call, so a raw-only answer is worth asking again.
    for _ in range(tries):
        s = fee_stats(get_json(client, throttle, f"{BASE}/api/v1/block/{block['hash']}/summary", stats))
        if s["effective_txs"] > 0 or s["tx_count"] < 200:
            break
    else:
        return None
    fixed = dict(block)
    fixed["fee_range"] = [s["fee_min"], s["fee_p10"], s["fee_p25"], s["fee_p50"], s["fee_p75"], s["fee_p90"], s["fee_max"]]
    fixed["fee_precision"] = "float"
    fixed["repaired"] = True
    return fixed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--rate", type=float, default=3.0)
    ap.add_argument("--limit", type=int, default=None, help="repair at most this many blocks (for testing)")
    args = ap.parse_args()

    out_path = RAW_DIR / f"pages_repair_{args.start}_{args.end}.jsonl"
    tried: set[int] = set()
    if out_path.exists():
        with out_path.open() as f:
            # A raw-only answer is not final: the same block is asked for again on the next run.
            tried = {d["top"] for d in map(json.loads, filter(str.strip, f)) if not d.get("raw_only")}
    todo = [b for h, b in sorted(load_best().items(), reverse=True)
            if args.start <= h <= args.end and b["fee_precision"] == "int" and b["tx_count"] > 1 and h not in tried]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} whole-number blocks to repair between {args.start} and {args.end} ({len(tried)} already tried)", flush=True)

    stats = {"calls": 0, "errors": 0, "rate_limited": 0}
    throttle = Throttle(args.rate)
    lock = threading.Lock()
    done = fixed_n = raw_n = 0
    t0 = time.time()
    limits = httpx.Limits(max_connections=args.workers, max_keepalive_connections=args.workers)
    with httpx.Client(timeout=60, limits=limits, headers={"User-Agent": "python-httpx"}) as client, \
            out_path.open("a") as out, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(repair, client, throttle, b, stats): b for b in todo}
        for fut in as_completed(futures):
            block, fixed = futures[fut], fut.result()
            with lock:
                out.write(json.dumps({"top": block["height"], "blocks": [fixed] if fixed else [], "raw_only": fixed is None}) + "\n")
                out.flush()
            done += 1
            fixed_n += fixed is not None
            raw_n += fixed is None
            if done % 200 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"{done}/{len(todo)}  repaired={fixed_n} raw-only={raw_n} errors={stats['errors']} 429s={stats['rate_limited']}  "
                      f"elapsed={el/60:.1f}m eta={el/done*(len(todo)-done)/60:.1f}m", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
