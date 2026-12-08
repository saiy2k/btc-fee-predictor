"""Fee statistics of one block, computed from its transactions.

Input is the list returned by mempool.space's /api/v1/block/<hash>/summary:
every transaction in block order (coinbase first) with `fee`, `vsize` and
`rate`, the effective feerate in sat/vB.

The percentiles reproduce mempool.space's `feeRange` exactly (checked on Day 0
against block 900,000): sort all transactions by rate, coinbase included, and
take element floor((n - 1) * p / 100). So history pulled from their API and
blocks computed here live share one definition.
"""

from __future__ import annotations

import math


def fee_stats(txs: list[dict]) -> dict:
    rates = sorted(t["rate"] for t in txs)
    n = len(rates)

    def pct(p: float) -> float:
        return rates[math.floor((n - 1) * p / 100)]

    body = txs[1:]  # without the coinbase
    if not body:
        return {"tx_count": n, "fee_min": 0.0, "fee_p10": 0.0, "fee_p25": 0.0, "fee_p50": 0.0,
                "fee_p75": 0.0, "fee_p90": 0.0, "fee_max": 0.0, "effective_txs": 0}
    body_rates = sorted(t["rate"] for t in body)
    # Robust minimum, after mempool.space: the lower of the 1st percentile and
    # the cheapest transaction among the last 2% in block order. A lone
    # out-of-band transaction elsewhere in the block does not count.
    p1 = body_rates[math.floor((len(body_rates) - 1) * 0.01)]
    tail = body[-max(1, len(body) // 50):]
    fee_min = min(p1, min(t["rate"] for t in tail))
    # How many transactions carry an effective rate different from fee / vsize.
    # Zero on a block full of chained transactions means this backend answered
    # with raw feerates, which understate the threshold.
    effective = sum(1 for t in body if abs(t["rate"] - t["fee"] / t["vsize"]) > 1e-6)
    return {
        "tx_count": n,
        "fee_min": fee_min,
        "fee_p10": pct(10), "fee_p25": pct(25), "fee_p50": pct(50), "fee_p75": pct(75), "fee_p90": pct(90),
        "fee_max": rates[-1],
        "effective_txs": effective,
    }
