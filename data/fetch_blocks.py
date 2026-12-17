"""Pull per-block fee statistics from the mempool.space API.

    uv run python -m data.fetch_blocks --start 769856 --end 823870 --max-fetch 2

The endpoint /api/v1/blocks/<top> returns 15 blocks: top, top-1, ... top-14.

Two things found on Day 0 shape this script:

* `extras.feeRange` is [min, p10, p25, p50, p75, p90, max] of *effective*
  feerates (a low-fee parent is rated together with the child that pays for
  it), with percentiles taken by transaction count.
* mempool.space answers from several backends. Some have these effective
  statistics for a block; others fall back to Bitcoin Core's getblockstats,
  which gives percentiles of raw feerates by block weight, in whole sat/vB.
  That is a different and lower measure, not just a rounded one, so a page
  containing an all-integer block is fetched again (up to --max-fetch times)
  and the fractional version is kept. Blocks still whole-number after that
  are marked `fee_precision = 'int'`; data/repair_blocks.py recomputes them.

Output is one JSON line per page in data/raw/blocks/, appended as pages
finish, so the script can be stopped and restarted.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from data.connect import connect

BASE = "https://mempool.space"
RAW_DIR = Path(__file__).parent / "raw" / "blocks"
PAGE = 15


class Throttle:
    """Spaces request starts so the whole process stays under `rate` per second."""

    def __init__(self, rate: float):
        self.rate = rate
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_at)
            self.next_at = start + 1.0 / self.rate
        time.sleep(max(0.0, start - now))

    def slow_down(self) -> None:
        with self.lock:
            self.rate = max(0.5, self.rate / 2)
            self.next_at = time.monotonic() + 30


def is_all_int(block: dict) -> bool:
    return all(float(x).is_integer() for x in block["extras"]["feeRange"])


def slim(block: dict, fetches: int) -> dict:
    ex = block["extras"]
    return {
        "height": block["height"],
        "hash": block["id"],
        "timestamp": block["timestamp"],
        "mediantime": block["mediantime"],
        "tx_count": block["tx_count"],
        "size": block["size"],
        "weight": block["weight"],
        "fee_range": ex["feeRange"],
        "median_fee": ex.get("medianFee"),
        "avg_fee_rate": ex.get("avgFeeRate"),
        "total_fees": ex.get("totalFees"),
        "pool": (ex.get("pool") or {}).get("slug"),
        "match_rate": ex.get("matchRate"),
        "expected_fees": ex.get("expectedFees"),
        "expected_weight": ex.get("expectedWeight"),
        "first_seen": ex.get("firstSeen"),
        "fee_precision": "int" if is_all_int(block) else "float",
        "fetches": fetches,
    }


def get(client: httpx.Client, throttle: Throttle, url: str, stats: dict) -> httpx.Response:
    delay = 2.0
    for _ in range(8):
        throttle.wait()
        stats["calls"] += 1
        try:
            r = client.get(url)
        except httpx.HTTPError:
            stats["errors"] += 1
            time.sleep(delay + random.random())
            delay = min(delay * 2, 60)
            continue
        if r.status_code == 200:
            return r
        stats["errors"] += 1
        if r.status_code == 429:
            stats["rate_limited"] += 1
            throttle.slow_down()
            time.sleep(float(r.headers.get("Retry-After", 30)))
        else:
            time.sleep(delay + random.random())
            delay = min(delay * 2, 60)
    raise RuntimeError(f"giving up on {url}")


def get_json(client: httpx.Client, throttle: Throttle, url: str, stats: dict):
    return get(client, throttle, url, stats).json()


def fetch_page(client, throttle, top: int, max_fetch: int, stats: dict) -> list[dict]:
    best: dict[int, dict] = {}
    for attempt in range(1, max_fetch + 1):
        for b in get_json(client, throttle, f"{BASE}/api/v1/blocks/{top}", stats):
            cur = best.get(b["height"])
            if cur is None or (cur["fee_precision"] == "int" and not is_all_int(b)):
                best[b["height"]] = slim(b, attempt)
        if all(v["fee_precision"] == "float" for v in best.values()):
            break
    return [best[h] for h in sorted(best)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True, help="lowest height wanted")
    ap.add_argument("--end", type=int, required=True, help="highest height wanted")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--rate", type=float, default=3.0, help="requests per second, whole process")
    ap.add_argument("--max-fetch", type=int, default=2, help="fetches per page while integer-only blocks remain")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"pages_{args.start}_{args.end}.jsonl"
    done: set[int] = set()
    if out_path.exists():
        with out_path.open() as f:
            done = {json.loads(line)["top"] for line in f if line.strip()}
    tops = [t for t in range(args.end, args.start - 1, -PAGE) if t not in done]
    print(f"{out_path.name}: {len(done)} pages already on disk, {len(tops)} to fetch", flush=True)

    stats = {"calls": 0, "errors": 0, "rate_limited": 0}
    throttle = Throttle(args.rate)
    lock = threading.Lock()
    n_pages = n_int = 0
    t0 = time.time()
    with connect(30, args.workers) as client, out_path.open("a") as out, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch_page, client, throttle, t, args.max_fetch, stats): t for t in tops}
        for fut in as_completed(futures):
            blocks = fut.result()
            with lock:
                out.write(json.dumps({"top": futures[fut], "blocks": blocks}) + "\n")
                out.flush()
            n_pages += 1
            n_int += sum(b["fee_precision"] == "int" for b in blocks)
            if n_pages % 100 == 0 or n_pages == len(tops):
                el = time.time() - t0
                eta = el / n_pages * (len(tops) - n_pages)
                print(f"{n_pages}/{len(tops)} pages  calls={stats['calls']} errors={stats['errors']} "
                      f"429s={stats['rate_limited']} int-only blocks={n_int}  "
                      f"elapsed={el/60:.1f}m eta={eta/60:.1f}m rate={throttle.rate:.1f}/s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
