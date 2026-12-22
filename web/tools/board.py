"""Write the fee board the page shows, from the collector's bid log.

    python3 web/tools/board.py [bids.sqlite]           # web/public/data/board.json, once
    python3 web/tools/board.py [bids.sqlite] --watch   # again at every new block
    python3 web/tools/board.py [bids.sqlite] --sample  # web/public/data/sample.json, the page's fallback

Reads the log read-only. On-time rates and costs cover the time since our steady bids started, on the blocks every
scored service of a tab has an outcome for. The race of 18 to 21 December 2026 was bid with another plan
(final/...), so its result is given apart, as "race". Services the collector does not log yet get the quote
they give right now and no score. The file has the shape the live backend will publish (docs/webapp-plan.md).
"""

import argparse
import json
import math
import os
import sqlite3
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "web" / "public" / "data"
POLL_SECONDS = 10
RACE = (1797577200, 1797836400)     # 18 Dec 2026 07:00 UTC to 21 Dec 07:00 UTC
TX_VSIZE = 140        # the same as core/cost.py: this script runs on its own, without the package
CHART_BLOCKS = 72

OURS = "Our model"
# (id, name, contestant, detail, against): each service is compared with the bid of ours that was tuned against it.
# The first of ours is the tab's headline bid.
TABS = [
    {"id": "next", "label": "Next block", "k": 1, "logged": [
        ("ours", OURS, "steady/h1-vs-fastestFee", "retrained every 6 hours", None),
        ("mempool", "mempool.space", "mempool.space/fastestFee", "fastestFee", "ours"),
        ("core", "Bitcoin Core", "bitcoin-core/target-2", "1-block target, via Blockstream", "ours"),
    ]},
    {"id": "three", "label": "Within 3 blocks", "k": 3, "logged": [
        ("ours", OURS, "steady/h3-vs-core3", "tuned against Bitcoin Core", None),
        ("ours-mempool", OURS, "steady/h3-vs-halfHourFee", "tuned against mempool.space", None),
        ("mempool", "mempool.space", "mempool.space/halfHourFee", "halfHourFee", "ours-mempool"),
        ("core", "Bitcoin Core", "bitcoin-core/target-3", "3-block target, via Blockstream", "ours"),
    ]},
]


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)


def unlogged():
    """(tab, id, name, detail, sat/vB) from the services the collector does not log yet."""
    def attempt(f):
        try:
            return f()
        except Exception as e:
            print("no quote:", e)
            return None
    bitgo = attempt(lambda: get("https://www.bitgo.com/api/v2/btc/tx/fee")["feeByBlockTarget"]) or {}
    strike = attempt(lambda: get("https://bitcoinchainfees.strike.me/v1/fee-estimates")["fee_by_block_target"]) or {}
    cypher = attempt(lambda: get("https://api.blockcypher.com/v1/btc/main")) or {}
    augur = attempt(lambda: get("https://pricing.bitcoin.block.xyz/fees")["estimates"]["3"]["probabilities"]) or {}
    live = attempt(lambda: get("https://bitcoiner.live/api/fees/estimates/latest")["estimates"]["30"]) or {}
    kvb = lambda v: None if v is None else v / 1000
    return [
        ("next", "bitgo", "BitGo", "1-block target", kvb(bitgo.get("1"))),
        ("next", "strike", "Strike", "1-block target", kvb(strike.get("1"))),
        ("next", "blockcypher", "BlockCypher", "\u201chigh\u201d, target not stated", kvb(cypher.get("high_fee_per_kb"))),
        ("three", "augur", "Augur", "3 blocks, 80% confidence", augur.get("0.80", {}).get("fee_rate")),
        ("three", "bitgo", "BitGo", "3-block target", kvb(bitgo.get("3"))),
        ("three", "bitcoiner", "Bitcoiner.live", "30 minutes", live.get("sat_per_vbyte")),
    ]


def record(con, contestants, k, threshold, tip, since, until):
    """({id: {tip: bid}}, {tip: lowest entry price of the next k}, the tips where everyone has an outcome)."""
    bids = {sid: dict(con.execute(
        "select b.tip_height, b.bid_feerate from bids b join blocks on height = b.tip_height"
        " where contestant = ? and status = 'on_time' and first_seen >= ? and first_seen < ?", (contestant, since, until)))
        for sid, contestant in contestants.items()}
    lowest = {h: min(threshold[j] for j in range(h + 1, h + k + 1)) for h in bids["ours"] if h + k <= tip
              and all(j in threshold and math.isfinite(threshold[j]) for j in range(h + 1, h + k + 1))}
    return bids, lowest, [h for h in sorted(lowest) if all(h in b for b in bids.values())]


def score(b, lowest, common):
    return {"scored": len(common), "on_time": sum(b[h] >= lowest[h] for h in common),
            "avg_cost": sum(b[h] for h in common) * TX_VSIZE / len(common) if common else None}


def build(con, sample):
    threshold = {h: t for h, t in con.execute(
        "select height, threshold from blocks where fee_source != 'summary-raw' and threshold is not null")}
    tip = latest(con)
    seen = con.execute("select coalesce(first_seen, timestamp) from blocks where height = ?", (tip,)).fetchone()[0]
    since = con.execute("select min(first_seen) from bids join blocks on height = tip_height where contestant like 'steady/%'").fetchone()[0]
    extra = unlogged()
    tabs = []
    for tab in TABS:
        k = tab["k"]
        names = {sid: contestant for sid, _, contestant, _, _ in tab["logged"]}
        bids, lowest, common = record(con, names, k, threshold, tip, since, math.inf)
        raced, race_low, race_tips = record(con, {s: c.replace("steady/", "final/") for s, c in names.items()}, k, threshold, tip, *RACE)
        services = []
        for sid, name, _, detail, against in tab["logged"]:
            b = bids[sid]
            services.append({"id": sid, "name": name, "detail": detail, "ours": against is None, "quote": b.get(tip)}
                            | score(b, lowest, common) | {"race": score(raced[sid], race_low, race_tips)}
                            | ({"against": against} if against else {}))
        services += [{"id": s, "name": n, "detail": d, "ours": False, "quote": q, "scored": 0, "on_time": 0, "avg_cost": None}
                     for t, s, n, d, q in extra if t == tab["id"]]
        shown = common[-CHART_BLOCKS:]
        tabs.append({"id": tab["id"], "label": tab["label"], "k": k, "services": services, "history": {
            "tips": shown, "needed": [round(lowest[h], 4) for h in shown],
            "bids": {sid: [round(b[h], 4) for h in shown] for sid, b in bids.items()}}})
    return {"sample": sample, "generated_at": int(time.time()), "tx_vsize": TX_VSIZE, "since": int(since),
            "race": {"start": RACE[0], "end": RACE[1]},
            "tip": {"height": tip, "seen_at": int(seen)}, "tabs": tabs}


def latest(con):
    """The newest block our model has bid on; None before its first bid."""
    return con.execute("select max(tip_height) from bids where contestant = 'steady/h3-vs-core3'").fetchone()[0]


def write(board, out):
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(board, indent=1) + "\n")
    os.replace(tmp, out)    # the page never reads a half-written file
    print(time.strftime("%H:%M:%S"), "block", board["tip"]["height"], "->", out.relative_to(ROOT))
    for t in board["tabs"]:
        print(" ", t["label"], t["services"][0]["scored"], "blocks")
        for s in t["services"]:
            print(f"    {s['name']:15} {s['quote']} on time {s['on_time']}/{s['scored']} cost {s['avg_cost'] and round(s['avg_cost'],1)}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("db", nargs="?", default=ROOT / "live" / "bids.sqlite", type=Path)
    p.add_argument("--watch", action="store_true", help="rewrite the board at every new block")
    p.add_argument("--sample", action="store_true", help="write sample.json instead of board.json")
    a = p.parse_args()
    out = DATA / ("sample.json" if a.sample else "board.json")
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    done = None
    while True:
        if (tip := latest(con)) is not None and tip != done:
            write(build(con, a.sample), out)
            done = tip
        if not a.watch:
            return
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
