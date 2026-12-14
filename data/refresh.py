"""Bring the training data up to date, then rebuild the tables (docs/beat-mempool-core-log.md).

    uv run python -m data.refresh

1. Blocks from the newest one on disk to one below the current tip (data.fetch_blocks).
2. Whole-number blocks in the new range and the 200 before it (data.repair_blocks). A block whose
   repair came back raw-only is asked again on the next refresh, because its range overlaps.
3. johoe's mempool log from the newest line on disk to now, into a new file named by its start time
   (johoe_btc_<day>T<hhmm>_now.log), so file names stay in time order for data.build_tables.
4. data.build_tables and model_a.wide.

Requests are rate-limited by the fetchers (3 a second by default).
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

from data.fetch_mempool_log import RAW_DIR as RAW_MEMPOOL
from data.fetch_mempool_log import URL as JOHOE_URL
from data.fetch_mempool_log import offset_for

RAW_BLOCKS = Path(__file__).parent / "raw" / "blocks"
MEMPOOL_API = "https://mempool.space/api/blocks/tip/height"


def run(*args: str) -> None:
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], check=True)


def heights_on_disk() -> int:
    """Highest block height in any non-repair page file."""
    best = 0
    for p in RAW_BLOCKS.glob("pages_*.jsonl"):
        if p.name.startswith("pages_repair_"):
            continue
        with p.open() as f:
            for line in f:
                if line.strip():
                    best = max([best, *(b["height"] for b in json.loads(line)["blocks"])])
    return best


def last_johoe_ts() -> int:
    files = sorted(RAW_MEMPOOL.glob("johoe_btc_*.log"))
    with files[-1].open("rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 200_000))
        lines = [ln for ln in f.read().split(b"\n") if ln.startswith(b"[")]
    for ln in reversed(lines):
        try:
            return int(json.loads(ln.strip().rstrip(b","))[0])
        except (ValueError, TypeError):
            continue
    raise RuntimeError(f"no complete line at the end of {files[-1].name}")


def pull_johoe(since: int) -> None:
    name = dt.datetime.fromtimestamp(since, dt.UTC).strftime("johoe_btc_%Y-%m-%dT%H%M_now.log")
    out = RAW_MEMPOOL / name
    with httpx.Client(timeout=60, headers={"User-Agent": "python-httpx"}) as client:
        size = int(client.head(JOHOE_URL).headers["content-length"])
        b0 = offset_for(client, since, size)
        if b0 >= size:
            print("johoe: nothing new", flush=True)
            return
        r = client.get(JOHOE_URL, headers={"Range": f"bytes={b0}-{size - 1}"})
        r.raise_for_status()
        body = r.content
    body = body[: body.rfind(b"\n") + 1]         # keep whole lines only; the rest comes next time
    out.write_bytes(body)
    print(f"johoe: {out.name}, {len(body) / 1e6:.1f} MB, {body.count(b'[1')} lines", flush=True)


def main() -> None:
    t0 = time.time()
    with httpx.Client(timeout=30, headers={"User-Agent": "python-httpx"}) as c:
        tip = int(c.get(MEMPOOL_API).text)
    have = heights_on_disk()
    end = tip - 1
    if end > have:
        run("data.fetch_blocks", "--start", str(have + 1), "--end", str(end))
        run("data.repair_blocks", "--start", str(have - 200), "--end", str(end))
    else:
        print(f"blocks: up to date at {have}", flush=True)
    pull_johoe(last_johoe_ts() + 1)
    run("data.build_tables")
    run("model_a.wide")
    print(f"refresh done in {(time.time() - t0) / 60:.1f} min: blocks to {max(end, have)}", flush=True)


if __name__ == "__main__":
    main()
