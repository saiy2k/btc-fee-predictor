"""Write web/public/data/sample.json: one real moment from the race's bid log, for the page template.

    python3 web/tools/make_sample.py <path to bids.sqlite>

Reads the log read-only. On-time rates and costs cover the race so far (since 18 Dec 2026 07:00 UTC), on the
blocks every scored service of a tab has an outcome for. Services the collector does not log yet get the quote
they give right now and no score. The file has the shape the live backend will publish (docs/webapp-plan.md).
"""

import json
import math
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "public" / "data" / "sample.json"
RACE_START = 1797577200
TX_VSIZE = 140
CHART_BLOCKS = 72

OURS = "Our model"
TABS = [
    {"id": "next", "label": "Next block", "k": 1, "logged": [
        ("ours", OURS, "final/h1-vs-fastestFee", "retrained every 6 hours"),
        ("mempool", "mempool.space", "mempool.space/fastestFee", "fastestFee"),
        ("core", "Bitcoin Core", "bitcoin-core/target-2", "1-block target, via Blockstream"),
    ]},
    {"id": "three", "label": "Within 3 blocks", "k": 3, "logged": [
        ("ours", OURS, "final/h3-vs-core3", "retrained every 6 hours"),
        ("mempool", "mempool.space", "mempool.space/halfHourFee", "halfHourFee"),
        ("core", "Bitcoin Core", "bitcoin-core/target-3", "3-block target, via Blockstream"),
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


def main(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    threshold = {h: t for h, t in con.execute(
        "select height, threshold from blocks where fee_source != 'summary-raw' and threshold is not null")}
    tip = con.execute("select max(tip_height) from bids where contestant = 'final/h3-vs-core3'").fetchone()[0]
    seen = con.execute("select first_seen from blocks where height = ?", (tip,)).fetchone()[0]
    extra = unlogged()
    tabs = []
    for tab in TABS:
        k = tab["k"]
        bids = {sid: dict(con.execute(
            "select b.tip_height, b.bid_feerate from bids b join blocks on height = b.tip_height"
            " where contestant = ? and status = 'on_time' and first_seen >= ?", (contestant, RACE_START)))
            for sid, _, contestant, _ in tab["logged"]}
        lowest = {h: min(threshold[j] for j in range(h + 1, h + k + 1)) for h in range(min(bids["ours"]), tip)
                  if all(j in threshold and math.isfinite(threshold[j]) for j in range(h + 1, h + k + 1))}
        common = [h for h in sorted(lowest) if all(h in b for b in bids.values())]
        services = []
        for sid, name, _, detail in tab["logged"]:
            b = bids[sid]
            services.append({"id": sid, "name": name, "detail": detail, "ours": sid == "ours", "quote": b.get(tip),
                             "scored": len(common), "on_time": sum(b[h] >= lowest[h] for h in common),
                             "avg_cost": sum(b[h] for h in common) * TX_VSIZE / len(common)})
        services += [{"id": s, "name": n, "detail": d, "ours": False, "quote": q, "scored": 0, "on_time": 0, "avg_cost": None}
                     for t, s, n, d, q in extra if t == tab["id"]]
        shown = common[-CHART_BLOCKS:]
        tabs.append({"id": tab["id"], "label": tab["label"], "k": k, "services": services, "history": {
            "tips": shown, "needed": [round(lowest[h], 4) for h in shown],
            "bids": {sid: [round(b[h], 4) for h in shown] for sid, b in bids.items()}}})
    OUT.write_text(json.dumps({"sample": True, "generated_at": int(time.time()), "tx_vsize": TX_VSIZE, "since": RACE_START,
                               "tip": {"height": tip, "seen_at": int(seen)}, "tabs": tabs}, indent=1) + "\n")
    for t in tabs:
        print(t["label"], t["services"][0]["scored"], "blocks")
        for s in t["services"]:
            print(f"  {s['name']:15} {s['quote']} on time {s['on_time']}/{s['scored']} cost {s['avg_cost'] and round(s['avg_cost'],1)}")


if __name__ == "__main__":
    main(sys.argv[1])
