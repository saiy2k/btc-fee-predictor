"""Day 0 score-spread check: does the game separate contestants?

    uv run python -m game.spread_check --start 769856 --end 823870

Slides a 100-block game over a range of real blocks, plays every fixed
strategy with the same wallet, and reports how far apart they land. Run it on
development heights only; the test era stays untouched.
"""

from __future__ import annotations

import argparse
import statistics as st
from pathlib import Path

import duckdb

from game.sim import make_wallet, oracle_preserved, play
from game.strategies import ALL

BLOCKS = Path(__file__).parent.parent / "data" / "processed" / "blocks.parquet"
HISTORY = 144
DEADLINE = 100


def pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, round(p * (len(s) - 1)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--wallet-seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write one row per window to this CSV")
    ap.add_argument("--rule", default="threshold", choices=["threshold", "threshold_plan"],
                    help="threshold = the Day 0 rule; threshold_plan = the rule as first written")
    args = ap.parse_args()

    rows = duckdb.sql(
        f"select height, {args.rule}, fee_precision = 'int' and tx_count > 1 from '{BLOCKS}' "
        f"where height between {args.start} and {args.end} order by height"
    ).fetchall()
    heights = [r[0] for r in rows]
    thr = [r[1] for r in rows]
    # Blocks that only have Bitcoin Core's whole-number figures: their threshold
    # reads too low, so no game may see one, in its history or in play.
    unknown = [r[2] for r in rows]
    assert heights == list(range(heights[0], heights[0] + len(heights))), "blocks are not contiguous"

    wallet = make_wallet(args.wallet_seed)
    total = sum(wallet)
    print(f"blocks {heights[0]}-{heights[-1]} ({len(thr)}), wallet {len(wallet)} UTXOs, {total:,} sats "
          f"(min {min(wallet):,}, median {int(st.median(wallet)):,}, max {max(wallet):,})")

    names = list(ALL)
    results = []
    skipped = 0
    for s in range(HISTORY, len(thr) - DEADLINE, args.stride):
        if any(unknown[s - HISTORY:s + DEADLINE + 1]):
            skipped += 1
            continue
        history, game_blocks = thr[s - HISTORY:s], thr[s:s + DEADLINE + 1]
        best, _, best_rate = oracle_preserved(game_blocks, wallet, DEADLINE)
        row = {"start_height": heights[s], "level": st.median(history), "start": game_blocks[0],
               "low": min(game_blocks[1:]), "high": max(t for t in game_blocks[1:] if t < float("inf")), "oracle": best}
        for name in names:
            g = play(ALL[name](), game_blocks, wallet, history, DEADLINE)
            row[name] = g.preserved()
            assert g.invalid_actions == 0, (name, heights[s])
            assert row[name] <= best, f"{name} beat the oracle at {heights[s]}"
        results.append(row)
    n = len(results)
    print(f"{n} games played, stride {args.stride}; no strategy beat the oracle, no invalid actions")
    print(f"{skipped} games skipped because they touch one of {sum(unknown)} blocks with whole-number figures only\n")

    def table(sel: list[dict], title: str) -> None:
        print(f"{title}  ({len(sel)} games)")
        print(f"  {'strategy':12s} {'median lost':>12s} {'mean lost':>12s} {'% of wallet':>11s} {'score 0-100':>12s} {'beats immediate':>16s}")
        for name in ["oracle"] + names:
            lost = [total - r[name] for r in sel]
            score = [100 * (r[name] - r["immediate"]) / (r["oracle"] - r["immediate"])
                     for r in sel if r["oracle"] > r["immediate"]]
            wins = sum(r[name] > r["immediate"] for r in sel) / len(sel)
            print(f"  {name:12s} {st.median(lost):12,.0f} {st.mean(lost):12,.0f} {100 * st.mean(lost) / total:10.2f}% "
                  f"{st.median(score):12.0f} {100 * wins:15.0f}%")
        gap = [r["oracle"] - r["immediate"] for r in sel]
        print(f"  gap oracle - immediate (sats): p10 {pct(gap, .1):,.0f}  median {pct(gap, .5):,.0f}  "
              f"p90 {pct(gap, .9):,.0f}  max {max(gap):,.0f}   as % of wallet: median {100 * pct(gap, .5) / total:.2f}%, "
              f"p90 {100 * pct(gap, .9) / total:.2f}%\n")

    table(results, "ALL GAMES")
    bands = [(0, 10), (10, 30), (30, 100), (100, 1e9)]
    for lo, hi in bands:
        sel = [r for r in results if lo <= r["level"] < hi]
        if sel:
            table(sel, f"FEE LEVEL {lo}-{hi if hi < 1e9 else '+'} sat/vB (median threshold of the day before)")

    print("How many games have a usable gap (oracle - immediate, as a share of the wallet):")
    for share in (0.0025, 0.005, 0.01, 0.02, 0.05):
        k = sum((r["oracle"] - r["immediate"]) >= share * total for r in results)
        print(f"  gap >= {100 * share:.2f}% of wallet: {k} of {n} games ({100 * k / n:.0f}%)")

    if args.out:
        import csv
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(results)
        print(f"\nper-game rows written to {args.out}")


if __name__ == "__main__":
    main()
