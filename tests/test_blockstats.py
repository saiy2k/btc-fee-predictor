import math

from core.blockstats import fee_stats


def block(rates, effective=()):
    txs = [{"fee": 0, "vsize": 200, "rate": 0}]   # coinbase
    for i, r in enumerate(rates):
        raw = r / 2 if i in effective else r     # a parent paid for by its child
        txs.append({"fee": raw * 150, "vsize": 150, "rate": r})
    return txs


def test_percentiles_match_mempool_space_formula():
    rates = [1 + i * 0.5 for i in range(200)]
    s = fee_stats(block(rates))
    ordered = sorted([0] + rates)
    for p, key in ((10, "fee_p10"), (50, "fee_p50"), (90, "fee_p90")):
        assert s[key] == ordered[math.floor((len(ordered) - 1) * p / 100)]
    assert s["tx_count"] == 201 and s["fee_max"] == rates[-1]


def test_minimum_ignores_the_coinbase():
    assert fee_stats(block([5.0] * 30))["fee_min"] == 5.0


def test_minimum_ignores_one_stray_cheap_transaction_mid_block():
    rates = [10.0] * 300
    rates[100] = 0.01            # out-of-band payment, not what the miner's floor was
    assert fee_stats(block(rates))["fee_min"] == 10.0


def test_counts_effective_rates():
    assert fee_stats(block([2.0] * 100, effective={3, 4, 5}))["effective_txs"] == 3
    assert fee_stats(block([2.0] * 100))["effective_txs"] == 0
