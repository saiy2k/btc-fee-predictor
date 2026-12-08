"""Print the state of the live benchmark.

    uv run python -m live.report
"""

from __future__ import annotations

from live.db import connect


def main() -> None:
    con = connect()
    b = con.execute("select count(*) n, min(height) lo, max(height) hi, count(first_seen) live from blocks").fetchone()
    print(f"blocks on record: {b['n']} ({b['lo']}-{b['hi']}), seen live: {b['live']}")
    gaps = con.execute("select count(*) n from gaps").fetchone()["n"]
    print(f"collector outages recorded: {gaps}")
    src = con.execute("select fee_source, count(*) n from blocks group by 1").fetchall()
    print("block figures from: " + ", ".join(f"{r['fee_source']} {r['n']}" for r in src) + "\n")
    rows = con.execute("""
        select b.contestant, b.horizon_k k,
               count(*) bids,
               sum(b.status = 'on_time') on_time_bids,
               sum(b.status = 'late') late,
               sum(b.status = 'error') errors,
               count(s.bid_id) scored,
               avg(s.on_time) hit_rate,
               avg(s.quoted_cost) mean_cost,
               avg(b.bid_feerate) mean_bid
        from bids b left join scores s on s.bid_id = b.id
        group by b.contestant, b.horizon_k order by b.horizon_k, b.contestant
    """).fetchall()
    print(f"{'contestant':34s} {'k':>2s} {'bids':>5s} {'late':>5s} {'err':>4s} {'scored':>6s} {'on-time':>8s} {'cost(sats)':>10s} {'mean bid':>9s}")
    for r in rows:
        hit = f"{100 * r['hit_rate']:.0f}%" if r["scored"] else "-"
        cost = f"{r['mean_cost']:.1f}" if r["scored"] else "-"
        bid = f"{r['mean_bid']:.3f}" if r["mean_bid"] is not None else "-"
        print(f"{r['contestant']:34s} {r['k']:2d} {r['bids']:5d} {r['late']:5d} {r['errors']:4d} {r['scored']:6d} {hit:>8s} {cost:>10s} {bid:>9s}")
    print("\non-time = bid at or above the lowest threshold of the next k blocks (a proxy from observed blocks)")


if __name__ == "__main__":
    main()
