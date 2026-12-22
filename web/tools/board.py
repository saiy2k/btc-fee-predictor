"""Write the fee board the page shows, from the collector's bid log.

    python3 web/tools/board.py [bids.sqlite]           # web/public/data/board.json, once
    python3 web/tools/board.py [bids.sqlite] --watch   # again at every new block
    python3 web/tools/board.py [bids.sqlite] --watch --publish   # and send it to Firestore, for the public page
    python3 web/tools/board.py [bids.sqlite] --sample  # web/public/data/sample.json, the local page's fallback

Reads the log read-only. On-time rates and costs cover the time since our steady bids started, on the blocks every
logged service of a tab has an outcome for. The race of 18 to 21 December 2026 was bid with another plan
(final/...), so its result is given apart, as "race". The services live/quotes.py records are scored on the blocks
they share with our headline bid, whose own score on those same blocks is given next to theirs, as "ours_there".

"checked_at" is when our newest block was last known to be the chain's newest. A block can take over an hour, so the
page can't tell a slow block from a stopped collector by the block's age. While watching, the height is checked against
the chain every few minutes, and the page warns once checked_at gets old, whether the collector, this script, the
network or the whole computer has stopped.
"""

import argparse
import json
import math
import os
import shutil
import sqlite3
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "web" / "public" / "data"
POLL_SECONDS = 10
CHECK_SECONDS = 300   # how often the chain's height is checked; web/public/app.js warns after 15 minutes without
RETRY_SECONDS = 60
# Anyone may read this document, nobody may write it without the project owner's sign-in (gcloud's, as in live/backup.py).
FIRESTORE = "https://firestore.googleapis.com/v1/projects/sat-the-standard/databases/(default)/documents/Fee_board/latest"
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


# What live/quotes.py records: (tab, id, name, detail, the quote in sat/vB in the service's answer).
RECORDED = [
    ("next", "strike", "Strike", "1-block target", lambda a: a["fee_by_block_target"]["1"] / 1000),
    ("three", "augur", "Augur", "3 blocks, 80% confidence", lambda a: a["estimates"]["3"]["probabilities"]["0.80"]["fee_rate"]),
    ("three", "bitcoiner", "Bitcoiner.live", "30 minutes", lambda a: a["estimates"]["30"]["sat_per_vbyte"]),
]


def recorded(con, quotes, service, value):
    """{tip: quote} for a recorded service, leaving out answers that came after the next block had been seen."""
    if quotes is None:
        return {}
    blocks = {h: (tip_hash, seen) for h, tip_hash, seen in con.execute("select height, hash, first_seen from blocks")}
    out = {}
    for tip, tip_hash, answered, raw in quotes.execute(
            "select tip_height, tip_hash, answered_at, raw from quotes where service = ? and raw is not null", (service,)):
        after = blocks.get(tip + 1, (None, None))
        late = tip + 1 in blocks and (after[1] is None or answered >= after[1])
        if blocks.get(tip, (None,))[0] == tip_hash and not late:
            try:
                out[tip] = float(value(json.loads(raw)))
            except (KeyError, TypeError, ValueError):
                continue          # it answered without the quote we need
    return out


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


def build(con, sample, quotes=None):
    threshold = {h: t for h, t in con.execute(
        "select height, threshold from blocks where fee_source != 'summary-raw' and threshold is not null")}
    tip = latest(con)
    seen = con.execute("select coalesce(first_seen, timestamp) from blocks where height = ?", (tip,)).fetchone()[0]
    since = con.execute("select min(first_seen) from bids join blocks on height = tip_height where contestant like 'steady/%'").fetchone()[0]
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
        for t, sid, name, detail, value in RECORDED:
            if t != tab["id"]:
                continue
            b = recorded(con, quotes, sid, value)
            both = [h for h in sorted(lowest) if h in b and h in bids["ours"]]
            services.append({"id": sid, "name": name, "detail": detail, "ours": False, "quote": b.get(tip)}
                            | score(b, lowest, both) | {"ours_there": score(bids["ours"], lowest, both)})
        shown = common[-CHART_BLOCKS:]
        tabs.append({"id": tab["id"], "label": tab["label"], "k": k, "services": services, "history": {
            "tips": shown, "needed": [round(lowest[h], 4) for h in shown],
            "bids": {sid: [round(b[h], 4) for h in shown] for sid, b in bids.items()}}})
    return {"sample": sample, "generated_at": int(time.time()), "tx_vsize": TX_VSIZE, "since": int(since),
            "race": {"start": RACE[0], "end": RACE[1]},
            "checked_at": int(seen), "tip": {"height": tip, "seen_at": int(seen)}, "tabs": tabs}


def latest(con):
    """The newest block our model has bid on; None before its first bid."""
    return con.execute("select max(tip_height) from bids where contestant = 'steady/h3-vs-core3'").fetchone()[0]


def ready(con, quotes, now, patience=45):
    """The newest block our model has bid on, once the recorded services have answered too or had their time."""
    tip = latest(con)
    if tip is None or quotes is None or quotes.execute("select 1 from quotes where tip_height = ?", (tip,)).fetchone():
        return tip
    seen = con.execute("select coalesce(first_seen, timestamp) from blocks where height = ?", (tip,)).fetchone()[0]
    return tip if now - seen > patience else None


def chain_height():
    """The chain's newest block according to a public server; None if none answers."""
    for url in ("https://mempool.space/api/blocks/tip/height", "https://blockstream.info/api/blocks/tip/height"):
        try:
            return int(get(url))
        except Exception as e:
            print("no height:", e)
    return None


def publish(board):
    """Send the board to Firestore; False if that failed."""
    try:
        exe = shutil.which("gcloud") or str(Path.home() / "google-cloud-sdk" / "bin" / "gcloud")
        token = subprocess.run([exe, "auth", "print-access-token"], check=True, capture_output=True, text=True, timeout=60).stdout.strip()
        body = {"fields": {"board": {"stringValue": json.dumps(board, separators=(",", ":"))}}}
        req = urllib.request.Request(FIRESTORE, json.dumps(body).encode(), method="PATCH",
                                     headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20):
            return True
    except Exception as e:
        print(time.strftime("%H:%M:%S"), "not published, will retry:", e)
        return False


class Watch:
    """Keeps the board on the newest block; step() is called every few seconds."""

    def __init__(self, latest, build, save, publish=None, chain_height=chain_height):
        self.latest, self.build, self.save, self.publish, self.chain_height = latest, build, save, publish, chain_height
        self.board, self.asked, self.tried, self.pending = None, 0, 0, False

    def step(self, now):
        tip = self.latest()
        if tip is not None and (self.board is None or tip != self.board["tip"]["height"]):
            self.board, self.asked, self.tried, self.pending = self.build(), 0, 0, True
            self.save(self.board)
        if self.board is None:
            return
        if now - self.board["checked_at"] >= CHECK_SECONDS and now - self.asked >= RETRY_SECONDS:
            self.asked = now
            height = self.chain_height()
            if height is not None and height <= self.board["tip"]["height"]:
                self.board["checked_at"], self.tried, self.pending = int(now), 0, True
                self.save(self.board)
        if self.publish and self.pending and now - self.tried >= RETRY_SECONDS:
            self.tried = now
            self.pending = not self.publish(self.board)


def save(board, out):
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(board, indent=1) + "\n")
    os.replace(tmp, out)    # the page never reads a half-written file


def report(board, out):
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
    p.add_argument("--publish", action="store_true", help="also send the board to Firestore, for the public page")
    a = p.parse_args()
    if a.sample and (a.watch or a.publish):
        p.error("--sample is written once, and never published")
    out = DATA / ("sample.json" if a.sample else "board.json")
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    path = a.db.with_name("quotes.sqlite")
    quotes = sqlite3.connect(f"file:{path}?mode=ro", uri=True) if path.exists() else None

    def fresh():
        board = build(con, a.sample, quotes)
        report(board, out)
        return board

    watch = Watch(lambda: ready(con, quotes, time.time()), fresh, lambda board: save(board, out), publish if a.publish else None)
    while True:
        watch.step(time.time())
        if not a.watch:
            return
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
