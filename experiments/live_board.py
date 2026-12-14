"""Head-to-head summary of the live board: Model A, the rules, mempool.space and Bitcoin Core.

Only tips where every contestant in a group has a scored bid count, so all
of them face the same buses. Model A rows are limited to one model version.

    uv run python -m experiments.live_board [--h1-version cdf-h1-2026121402] [--h6-version cdf-h6-2026121402]
"""

from __future__ import annotations

import argparse

from live.db import connect

GROUPS = {
    1: ["model-a/cdf-h1", "baseline/last-block-x-margin", "baseline/last-block",
        "baseline/average-6", "mempool.space/fastestFee", "mempool.space/fastestFee-integer"],
    6: ["model-a/cdf-h6", "baseline/lowest-6-x-margin", "mempool.space/hourFee",
        "bitcoin-core/target-6"],
}
# No Model A at these horizons; shown over the same live stretch for reference.
OTHERS = {2: ["bitcoin-core/target-2"], 3: ["mempool.space/halfHourFee"]}
VERSIONS = {1: "cdf-h1-2026121402", 6: "cdf-h6-2026121402"}


def table(con, k: int, names: list[str], version: str) -> list[dict]:
    rows = con.execute(f"""
        select b.tip_height, b.contestant, b.version, b.bid_feerate, s.on_time, s.quoted_cost, s.min_threshold
        from bids b join scores s on s.bid_id = b.id
        where b.horizon_k = ? and b.contestant in ({",".join("?" * len(names))})
    """, (k, *names)).fetchall()
    by_tip: dict[int, dict[str, dict]] = {}
    for r in rows:
        tied = r["contestant"].startswith(("model-a/", "baseline/last-block-x", "baseline/lowest-6-x"))
        if tied and not r["version"].startswith(version):
            continue
        by_tip.setdefault(r["tip_height"], {})[r["contestant"]] = dict(r)
    tips = sorted(t for t, d in by_tip.items() if all(n in d for n in names))
    out = []
    for n in names:
        got = [by_tip[t][n] for t in tips]
        out.append(dict(
            contestant=n, bids=len(got),
            on_time=sum(g["on_time"] for g in got),
            mean_cost=sum(g["quoted_cost"] for g in got) / len(got) if got else float("nan"),
            mean_bid=sum(g["bid_feerate"] for g in got) / len(got) if got else float("nan"),
        ))
    return out, tips


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1-version", default=VERSIONS[1])
    ap.add_argument("--h6-version", default=VERSIONS[6])
    a = ap.parse_args()
    con = connect()
    for k, version in ((1, a.h1_version), (6, a.h6_version)):
        rows, tips = table(con, k, GROUPS[k], version)
        span = f"tips {tips[0]}-{tips[-1]}" if tips else "no common tips yet"
        print(f"\nwithin {k} block{'s' if k > 1 else ''}: {len(tips)} shared tips, {span}")
        print(f"{'contestant':32s} {'bids':>5s} {'on time':>9s} {'cost (sats)':>11s} {'mean bid':>9s}")
        for r in rows:
            rate = f"{r['on_time']}/{r['bids']}" if r["bids"] else "-"
            print(f"{r['contestant']:32s} {r['bids']:5d} {rate:>9s} {r['mean_cost']:11.1f} {r['mean_bid']:9.3f}")
    first = min((t for k in (1, 6) for t in table(con, k, GROUPS[k], VERSIONS[k])[1]), default=None)
    for k, names in OTHERS.items():
        for name in names:
            r = con.execute("""select count(*) n, sum(s.on_time) hit, avg(s.quoted_cost) cost from bids b
                               join scores s on s.bid_id = b.id where b.contestant = ? and b.horizon_k = ?
                               and b.tip_height >= ?""", (name, k, first or 0)).fetchone()
            if r["n"]:
                print(f"\nwithin {k} blocks (no Model A here): {name} {r['hit']}/{r['n']} on time, cost {r['cost']:.1f}")


if __name__ == "__main__":
    main()
