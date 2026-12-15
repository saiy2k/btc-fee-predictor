"""Duel standings on the live board: the verdict rule, on the blocks both sides bid since a moment.

For every duel contestant in live/contestants.json (or those whose name starts with --prefix), against
its opponent's quote taken at the same moment and against the same opponent asked again a minute later
("@60s"). A duel is won if we were on time at least as often *and* cheaper on average, on the same blocks.

The stricter line re-scores both sides against each block's 25th-percentile feerate instead of its
10th (the same rule otherwise, core.threshold.threshold): a bid that only just cleared the 10th
percentile may not have been safe, and both sides are held to the stricter line.

    uv run python -m experiments.standings --since 2026-12-18T07:00 [--until 2026-12-21T07:00] [--prefix final/]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sqlite3
from pathlib import Path

from core.threshold import threshold
from experiments.opponents import DB
from live.scorer import TX_VSIZE

SPECS = Path(__file__).resolve().parent.parent / "live" / "contestants.json"


def when(s: str | None) -> float | None:
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        return dt.datetime.fromisoformat(s).replace(tzinfo=dt.UTC).timestamp()


def strict_min(con: sqlite3.Connection, tip: int, k: int) -> float:
    """Lowest 25th-percentile threshold of blocks tip+1 .. tip+k (NaN if any is missing or raw)."""
    rows = con.execute("select height, weight, tx_count, fee_p25, fee_source from blocks where height > ? and height <= ?",
                       (tip, tip + k)).fetchall()
    if len(rows) < k or any(r[4] == "summary-raw" or r[3] is None for r in rows):
        return math.nan
    return min(threshold(r[0], r[1], r[2], r[3]) for r in rows)


def pairs(con: sqlite3.Connection, me: str, opponent: str, since: float, until: float | None) -> list[dict]:
    """Every tip both sides bid since the moment, once its blocks are in: both bids, whether each was on time, and the
    stricter line (NaN if unknown)."""
    rows = con.execute("""
        select m.tip_height, m.horizon_k, m.bid_at, m.bid_feerate, o.bid_feerate, sm.on_time, so.on_time, m.raw_response
        from bids m join scores sm on sm.bid_id = m.id
        join bids o on o.tip_hash = m.tip_hash and o.contestant = ? and o.horizon_k = m.horizon_k
        join scores so on so.bid_id = o.id
        where m.contestant = ? and m.bid_at >= ? and m.bid_at < ?
        order by m.tip_height
    """, (opponent, me, since, until or 1e18)).fetchall()
    return [{"tip": r[0], "at": r[2], "ours": r[3], "theirs": r[4], "ours_on": r[5], "theirs_on": r[6],
             "strict": strict_min(con, r[0], r[1]), "fallback": bool(r[7]) and "fallback" in r[7]} for r in rows]


def tally(rows: list[dict]) -> dict:
    """The verdict rule on these pairs, and the same on-time counts by the stricter line."""
    n = len(rows)
    if not n:
        return {"n": 0}
    ours_on, theirs_on = sum(r["ours_on"] for r in rows), sum(r["theirs_on"] for r in rows)
    ours_cost, theirs_cost = (sum(r[s] for r in rows) / n * TX_VSIZE for s in ("ours", "theirs"))
    strict = [r for r in rows if math.isfinite(r["strict"])]
    return {"n": n, "ours_on": ours_on, "theirs_on": theirs_on, "lead": ours_on - theirs_on,
            "ours_cost": round(ours_cost, 1), "theirs_cost": round(theirs_cost, 1),
            "saving": round(1 - ours_cost / theirs_cost, 4) if theirs_cost else None,
            "wins": ours_on >= theirs_on and ours_cost < theirs_cost, "fallbacks": sum(r["fallback"] for r in rows),
            "strict_n": len(strict), "strict_ours_on": sum(r["ours"] >= r["strict"] for r in strict),
            "strict_theirs_on": sum(r["theirs"] >= r["strict"] for r in strict)}


def duel(con: sqlite3.Connection, me: str, opponent: str, since: float, until: float | None) -> dict:
    return tally(pairs(con, me, opponent, since, until))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DB)
    ap.add_argument("--since", required=True, help="UTC time (2026-12-18T07:00) or epoch seconds")
    ap.add_argument("--until", default=None)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--json", type=Path, default=None, help="also write the table here")
    a = ap.parse_args()
    since, until = when(a.since), when(a.until)
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    specs = [s for s in json.loads(SPECS.read_text())["contestants"]
             if "opponent" in s["policy"] and s["name"].startswith(a.prefix)]
    out = []
    for s in specs:
        opp = s["policy"]["opponent"]
        for against in (opp, f"{opp}@60s"):
            r = {"contestant": s["name"], "against": against, **duel(con, s["name"], against, since, until)}
            out.append(r)
            if r["n"]:
                print(f"{s['name']:34s} vs {against:36s} n={r['n']:4d} on time {r['ours_on']:4d} vs {r['theirs_on']:4d}"
                      f" cost {r['ours_cost']:7.1f} vs {r['theirs_cost']:7.1f} ({r['saving']:+.1%})"
                      f" {'WIN ' if r['wins'] else 'lose'} | strict {r['strict_ours_on']}/{r['strict_theirs_on']}"
                      f" of {r['strict_n']} | fallbacks {r['fallbacks']}")
            else:
                print(f"{s['name']:34s} vs {against:36s} no scored pairs yet")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
