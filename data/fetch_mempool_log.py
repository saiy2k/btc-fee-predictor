"""Pull a time range of Jochen Hoenicke's 1-minute Bitcoin mempool log.

    uv run python -m data.fetch_mempool_log --start 2022-12-31 --end 2025-01-02

The log (https://johoe.jochen-hoenicke.de/queue/2/mempool.log) is one line
per minute since December 2016:

    [unix_time, [tx counts per bucket], [vbytes per bucket], [fee sats per bucket]],

The file is about 3.4 GB, so this script finds the byte offsets of the wanted
time range with small HTTP range requests (a binary search on the timestamp at
the start of each line) and downloads only that slice. A partly downloaded
slice is resumed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import httpx

URL = "https://johoe.jochen-hoenicke.de/queue/2/mempool.log"
RAW_DIR = Path(__file__).parent / "raw" / "mempool"
PROBE = 16384


def parse_day(s: str) -> int:
    if s == "now":
        return int(time.time()) + 3600
    return int(dt.datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=dt.UTC).timestamp())


def first_line_at(client: httpx.Client, pos: int, size: int) -> tuple[int, int] | None:
    """Offset and timestamp of the first full line starting at or after `pos`."""
    end = min(pos + PROBE, size) - 1
    r = client.get(URL, headers={"Range": f"bytes={pos}-{end}"})
    r.raise_for_status()
    chunk = r.content
    if pos == 0:
        start = 0
    else:
        nl = chunk.find(b"\n")
        if nl < 0:
            return None
        start = nl + 1
    comma = chunk.find(b",", start)
    if comma < 0 or chunk[start:start + 1] != b"[":
        return None
    return pos + start, int(chunk[start + 1:comma])


def offset_for(client: httpx.Client, target: int, size: int) -> int:
    """Byte offset of the first line whose timestamp is >= target."""
    lo, hi = 0, size
    while hi - lo > PROBE:
        mid = (lo + hi) // 2
        hit = first_line_at(client, mid, size)
        if hit is None or hit[1] >= target:
            hi = mid
        else:
            lo = mid
        time.sleep(0.2)
    hit = first_line_at(client, lo, size)
    # Walk forward inside the last window.
    pos = lo
    while hit is not None and hit[1] < target:
        pos = hit[0] + 1
        hit = first_line_at(client, pos, size)
    return hit[0] if hit else size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="YYYY-MM-DD (UTC)")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD (UTC) or 'now'")
    args = ap.parse_args()
    t0, t1 = parse_day(args.start), parse_day(args.end)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / f"johoe_btc_{args.start}_{args.end}.log"
    meta = out.with_suffix(".range")

    with httpx.Client(timeout=60, headers={"User-Agent": "python-httpx"}) as client:
        if meta.exists():
            b0, b1 = (int(x) for x in meta.read_text().split())
        else:
            size = int(client.head(URL).headers["content-length"])
            b0 = offset_for(client, t0, size)
            b1 = offset_for(client, t1, size)
            meta.write_text(f"{b0} {b1}")
        total = b1 - b0
        have = out.stat().st_size if out.exists() else 0
        print(f"{out.name}: bytes {b0}-{b1} ({total/1e6:.0f} MB), {have/1e6:.0f} MB on disk", flush=True)

        started = time.time()
        while have < total:
            try:
                with client.stream("GET", URL, headers={"Range": f"bytes={b0 + have}-{b1 - 1}"}) as r, \
                        out.open("ab") as f:
                    r.raise_for_status()
                    last = time.time()
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        if time.time() - last > 30:
                            last = time.time()
                            mbps = (have / 1e6) / max(1, last - started)
                            print(f"  {have/1e6:.0f}/{total/1e6:.0f} MB  (~{mbps:.1f} MB/s this run)", flush=True)
            except httpx.HTTPError as e:
                print(f"  interrupted ({type(e).__name__}); resuming in 10s", flush=True)
                time.sleep(10)
                have = out.stat().st_size
    print("done", flush=True)


if __name__ == "__main__":
    main()
