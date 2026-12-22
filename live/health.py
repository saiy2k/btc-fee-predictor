"""One-screen health report of the live board: is everything running, bidding and scoring?

    uv run python -m live.health [--since 2026-12-14T07:20] [--prefix duel2/]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

LIVE = Path(__file__).resolve().parent
ROOT = LIVE.parent


def procs() -> str:
    out = subprocess.run(["pgrep", "-fl", "live.collector|live.retrain_loop|live.quotes|board.py|keepalive.sh"], capture_output=True, text=True).stdout
    names = {"collector": "live.collector" in out, "retrain loop": "live.retrain_loop" in out, "quotes": "live.quotes" in out, "board": "board.py" in out,
             "watchdogs": out.count("keepalive.sh")}
    return ", ".join(f"{k}: {v}" for k, v in names.items())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=None, help="standings since (UTC time or epoch); default the last 24 h")
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    now = time.time()
    print(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(now)), "|", procs())
    con = sqlite3.connect(f"file:{LIVE / 'bids.sqlite'}?mode=ro", uri=True)
    h, fs = con.execute("select height, first_seen from blocks where first_seen is not null order by height desc limit 1").fetchone()
    print(f"last block seen: {h}, {(now - fs) / 60:.0f} min ago")
    day = now - 86400
    blocks = con.execute("select count(*), sum(fee_source = 'summary-raw') from blocks where first_seen > ?", (day,)).fetchone()
    try:
        rebuilt = con.execute("select count(*) from rebuilt_fees where rebuilt_at > ?", (day,)).fetchone()[0]
    except sqlite3.OperationalError:   # a log from before 14 Dec 2026 has no rebuilt_fees table
        rebuilt = 0
    print(f"last 24 h: {blocks[0]} blocks seen, {blocks[1] or 0} still on raw feerates; "
          f"{rebuilt} rebuilt from the raw block for the models")
    took = sorted(r[0] for r in con.execute("""select max(i.bid_at) - b.first_seen from blocks b join bids i on i.tip_hash = b.hash
                                               where b.first_seen > ? and i.contestant not like '%@60s' group by b.hash""", (day,)))
    if took:
        print(f"last 24 h: bids were in {took[len(took) // 2]:.0f} s after the block (median), {took[int(0.9 * len(took))]:.0f} s (90%), "
              f"{took[-1]:.0f} s (slowest)")
    rows = con.execute("""select contestant, count(*), sum(status = 'error'), sum(status = 'late'),
                                 sum(raw_response like '%fallback%')
                          from bids where bid_at > ? and contestant like '%/%' and contestant not like '%@60s'
                          group by contestant order by contestant""", (day,)).fetchall()
    bad = [r for r in rows if (r[2] or 0) + (r[3] or 0) + (r[4] or 0)]
    print(f"last 24 h: {len(rows)} contestants bidding; with errors, late bids or fallbacks:")
    for r in bad:
        print(f"   {r[0]:40s} bids {r[1]:4d}  errors {r[2]}  late {r[3]}  fallbacks {r[4]}")
    if not bad:
        print("   none")
    meta = {k: json.loads((ROOT / "models" / f"cdf_h{k}" / "meta.json").read_text())["version"] for k in (1, 2, 3)}
    s2 = {k: json.loads((ROOT / "models" / f"stage2_h{k}.json").read_text()).get("version") for k in (1, 2, 3)}
    print("models:", meta, "| stage 2:", s2)
    log = (ROOT / "logs" / "retrain.log").read_text().strip().splitlines()
    print("retrain log:", *[f"   {ln}" for ln in log[-4:]], sep="\n")
    refused = [ln for ln in log[-150:] if "Refused" in ln]      # model_a/gate.py; about the last day
    if refused:
        print("retrains refused, live model kept:", *[f"   {ln}" for ln in refused], sep="\n")
    since = a.since or str(int(day))
    print(f"standings since {since}:")
    sys.stdout.flush()
    subprocess.run(["uv", "run", "python", "-m", "experiments.standings", "--db", str(LIVE / "bids.sqlite"),
                    "--since", since, "--prefix", a.prefix], cwd=ROOT)


if __name__ == "__main__":
    main()
