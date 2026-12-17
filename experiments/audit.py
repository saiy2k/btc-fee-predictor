"""Count a race again from the raw records, as a check on the verdict (docs/beat-mempool-core-log.md).

    uv run python -m experiments.audit                       # the race in live/frozen.json
    uv run python -m experiments.audit --prefix duel6/ --since 2026-12-16T08:00 [--until 2026-12-17T08:00]

It shares no code with the collector's scorer or with the verdict, so a mistake there shows up here:

* the cheapest seats come from a second download of the blocks, made by the retrain up to six hours later
  (data/processed/blocks.parquet; data.refresh brings it up to date), and the rule for them is written out again below;
* the opponents' prices are read again from the answers their sites gave, as stored;
* both bids must be for the same block, which must still be in the chain, and must have been made after the collector saw
  it and before it saw a later one. (Now and then two blocks come between two looks, and the first is never seen alone.)

The two downloads can differ by up to 1% on a block whose fees were worked out from its transactions. That can flip a
bid that sat right on the line, so every flip is listed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VSIZE = 140
ANSWERS = {"mempool.space/fastestFee": "fastestFee", "mempool.space/fastestFee-integer": "fastestFee",
           "mempool.space/halfHourFee": "halfHourFee", "bitcoin-core/target-2": "2", "bitcoin-core/target-3": "3"}


def cheapest_seat(b) -> float:
    """What a bid had to reach to get into this block. A full block: the fee a tenth of its transactions paid at most.
    A block with room to spare: never more than 1 sat/vB. Nodes pass on nothing below 0.1. An empty block takes nobody."""
    if b.tx_count <= 1:
        return math.inf
    return max(0.1, b.fee_p10 if b.weight >= 3_900_000 else min(b.fee_p10, 1.0))


def seats_of(blocks: pd.DataFrame) -> dict[int, tuple[str, float]]:
    """Height -> (hash, cheapest seat), for the blocks with exact fee figures."""
    return {b.height: (b.hash, cheapest_seat(b)) for b in blocks.itertuples() if b.fee_precision == "float" or b.tx_count <= 1}


def recount(con: sqlite3.Connection, seats: dict, me: str, opponent: str, k: int, since: float, until: float) -> dict:
    came = dict(con.execute("select height, first_seen from blocks where first_seen is not null"))
    pairs = con.execute("""
        select m.tip_height, m.tip_hash, m.bid_at, m.bid_feerate, m.raw_response, o.bid_at, o.bid_feerate, o.raw_response,
               (select on_time from scores where bid_id = m.id), (select on_time from scores where bid_id = o.id)
        from bids m join bids o on o.tip_hash = m.tip_hash and o.contestant = ? and o.horizon_k = m.horizon_k
        where m.contestant = ? and m.horizon_k = ? and m.bid_at >= ? and m.bid_at < ? and m.status = 'on_time' and o.status = 'on_time'
        order by m.tip_height""", (opponent, me, k, since, until)).fetchall()
    n = ours_on = theirs_on = missing = 0
    ours = theirs = 0.0
    wrong, flips = [], []
    for tip, tip_hash, at, bid, raw, their_at, quote, answer, scored, their_scored in pairs:
        if any(h not in seats for h in range(tip, tip + k + 1)):
            missing += 1
            continue
        if seats[tip][0] != tip_hash:
            wrong.append(f"{tip}: not in the chain")
        later = next((came[h] for h in range(tip + 1, tip + 20) if h in came), math.inf)
        if not all(came.get(tip, math.inf) <= t < later for t in (at, their_at)):
            wrong.append(f"{tip}: a bid's time is not between this block and the next, as the collector saw them")
        if float(json.loads(answer)[ANSWERS[opponent]]) != quote or json.loads(raw).get("opp_quote", quote) != quote:
            wrong.append(f"{tip}: their price is not the one their site gave")
        line = min(seats[h][1] for h in range(tip + 1, tip + k + 1))
        on, their_on = bid >= line, quote >= line
        if scored is not None and (on, their_on) != (bool(scored), bool(their_scored)):
            flips.append(f"{tip}: line {line:.4f}, bids {bid:.4f} and {quote:.4f}")
        n, ours_on, theirs_on = n + 1, ours_on + on, theirs_on + their_on
        ours, theirs = ours + bid * VSIZE, theirs + quote * VSIZE
    return {"opponent": opponent, "n": n, "ours_on": ours_on, "theirs_on": theirs_on, "ours_cost": round(ours / max(n, 1), 1),
            "theirs_cost": round(theirs / max(n, 1), 1), "wins": n > 0 and ours_on >= theirs_on and ours < theirs,
            "missing": missing, "wrong": wrong, "flips": flips}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=ROOT / "live" / "bids.sqlite")
    ap.add_argument("--prefix", default="final/")
    ap.add_argument("--since", help="UTC; by default the race in live/frozen.json")
    ap.add_argument("--until")
    a = ap.parse_args()
    race = {} if a.since else json.loads((ROOT / "live" / "frozen.json").read_text())["race"]
    since = dt.datetime.fromisoformat(a.since or race["start"]).replace(tzinfo=dt.UTC).timestamp()
    until = dt.datetime.fromisoformat(a.until or race.get("end") or "2100-01-01").replace(tzinfo=dt.UTC).timestamp()
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    seats = seats_of(pd.read_parquet(ROOT / "data" / "processed" / "blocks.parquet").query("height > 979000"))
    specs = [c for c in json.loads((ROOT / "live" / "contestants.json").read_text())["contestants"] if c["name"].startswith(a.prefix)]
    print("| Duel | Blocks | On time: us / them | Average cost: us / them | Result |\n| --- | --- | --- | --- | --- |")
    rows = [recount(con, seats, c["name"], c["policy"]["opponent"], int(c["name"].split("/h")[1][0]), since, until) for c in specs]
    for r in rows:
        print(f"| {r['opponent']} | {r['n']} | {r['ours_on']} / {r['theirs_on']} | {r['ours_cost']} / {r['theirs_cost']} sats"
              f" | {'won' if r['wins'] else 'lost'} |")
    print(f"\nBids with something wrong: {sum(len(r['wrong']) for r in rows)}. Outcomes that the second download turns round:"
          f" {sum(len(r['flips']) for r in rows)}. Bids whose blocks are not in the second download yet: {sum(r['missing'] for r in rows)}.")
    for r in rows:
        for what in r["wrong"] + r["flips"]:
            print(f"- {r['opponent']}, block {what}")


if __name__ == "__main__":
    main()
