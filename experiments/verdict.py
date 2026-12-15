"""The verdict of the frozen race, written before the race starts (docs/beat-mempool-core-log.md).

    uv run python -m experiments.verdict          # the race in live/frozen.json, as markdown for the run log

A duel is won if the frozen contestant was on time at least as often as its opponent *and* cheaper on
average, over the same live blocks. The first table decides. The others say how solid that is:

* the opponent asked again a minute after each block, when it knew more than we did;
* a stricter line for "on time", held to both sides;
* each day of the race on its own, and the blocks that only one side caught;
* the teams that were not chosen and the simplest next-block rules, over the same days.

Run it an hour after the race, so the last bids' blocks are in; it says if some are still missing.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from experiments.opponents import DB
from experiments.standings import SPECS, pairs, tally

FROZEN = SPECS.parent / "frozen.json"
OUT = Path(__file__).resolve().parent / "results" / "verdict.json"
SIMPLE = {"baseline/last-block": "the last block's price", "baseline/average-6": "the average of the last 6",
          "baseline/last-block-x-margin": "the last block's price plus a margin"}
DAY = 86400


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows))


def short(t: dict) -> str:
    """One duel in a cell: "won, +2 on time, 21% cheaper"."""
    if not t["n"]:
        return "no blocks"
    cheaper = f"{abs(t['saving']):.0%} {'cheaper' if t['saving'] >= 0 else 'dearer'}"
    return f"{'won' if t['wins'] else 'lost'}, {t['lead']:+d} on time, {cheaper}"


def waiting(con: sqlite3.Connection, me: str, start: float, end: float) -> int:
    """Our bids of the race whose blocks are not all in yet."""
    return con.execute("""select count(*) from bids b left join scores s on s.bid_id = b.id
                          where b.contestant = ? and b.bid_at >= ? and b.bid_at < ? and b.status = 'on_time'
                                and s.bid_id is null""", (me, start, end)).fetchone()[0]


def report(con: sqlite3.Connection, finals: list[dict], teams: list[str], start: float, end: float) -> tuple[str, list[dict]]:
    rows = []
    for c in finals:
        me, opp, duel = c["name"], c["policy"]["opponent"], c["name"].split("/")[1]
        p = pairs(con, me, opp, start, end)
        days = range(int((end - start) // DAY))
        rows.append({"duel": duel, "opponent": opp, "waiting": waiting(con, me, start, end), **tally(p),
                     "only_us": sum(r["ours_on"] > r["theirs_on"] for r in p),
                     "only_them": sum(r["theirs_on"] > r["ours_on"] for r in p),
                     "later": tally(pairs(con, me, f"{opp}@60s", start, end)),
                     "days": [tally([r for r in p if d * DAY <= r["at"] - start < (d + 1) * DAY]) for d in days],
                     "teams": {t: tally(pairs(con, f"{t}/{duel}", opp, start, end)) for t in teams},
                     "simple": {b: t for b in SIMPLE if (t := tally(pairs(con, b, opp, start, end)))["n"]}})
    won = sum(bool(r.get("wins")) for r in rows)
    played = [r for r in rows if r["n"]]
    parts = [f"**{won} of {len(rows)} duels won.**"]
    if late := sum(r["waiting"] for r in rows):
        parts.append(f"**Not final: {late} bids still wait for their blocks.**")
    parts.append(table(["Duel", "Blocks", "On time: us / them", "Average cost: us / them", "Saving", "Result"],
                       [[r["opponent"], r["n"], f"{r['ours_on']} / {r['theirs_on']}",
                         f"{r['ours_cost']} / {r['theirs_cost']} sats", f"{r['saving']:.1%}", "won" if r["wins"] else "lost"]
                        for r in played]))
    parts.append("How solid is it?")
    parts.append(table(["Duel", "Caught only by us / only by them", "Against the quote a minute later",
                        "Stricter line, on time: us / them", "Emergency copies of their quote"],
                       [[r["opponent"], f"{r['only_us']} / {r['only_them']}", short(r["later"]),
                         f"{r['strict_ours_on']} / {r['strict_theirs_on']} of {r['strict_n']}", r["fallbacks"]] for r in played]))
    parts.append("Day by day:")
    parts.append(table(["Duel", *[f"Day {d + 1}" for d in range(len(rows[0]["days"]))]],
                       [[r["opponent"], *map(short, r["days"])] for r in played]))
    parts.append("The other teams, over the same days:")
    parts.append(table(["Duel", *teams], [[r["opponent"], *[short(r["teams"][t]) for t in teams]] for r in played]))
    if simple := [r for r in played if r["simple"]]:
        parts.append("The simplest rules against the same quotes:")
        parts.append(table(["Duel", *SIMPLE.values()],
                           [[r["opponent"], *[short(r["simple"].get(b, {"n": 0})) for b in SIMPLE]] for r in simple]))
    return "\n\n".join(parts), rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", type=Path, default=FROZEN)
    ap.add_argument("--db", type=Path, default=DB)
    ap.add_argument("--json", type=Path, default=OUT)
    a = ap.parse_args()
    f = json.loads(a.frozen.read_text())
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    teams = sorted({c["name"].split("/")[0] for c in json.loads(SPECS.read_text())["contestants"]
                    if "opponent" in c["policy"]} - {"final"})
    text, rows = report(con, f["contestants"], teams, f["race"]["start_epoch"], f["race"]["end_epoch"])
    print(text)
    a.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
