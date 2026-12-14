import json

from live.sources import Sources


class Offline(Sources):
    """Sources with canned answers: the block endpoint gives whole-number feeRange, so the summary is used."""

    def __init__(self, summary):
        self.summary = summary

    def block(self, block_hash):
        return self.blk

    def text(self, url, tries=3):
        assert url.endswith("/summary")
        return json.dumps(self.summary)


def stats_for(txs):
    src = Offline(txs)
    src.blk = {"id": "h", "tx_count": len(txs), "extras": {"feeRange": [0, 0, 0, 0, 0, 0, 0]}}
    return src.block_stats(src.blk, tries=1)


COINBASE = {"txid": "c", "fee": 0, "vsize": 200, "value": 0, "rate": 0}


def test_a_block_with_one_transaction_beside_the_coinbase_has_trusted_figures():
    # 980,099: a pool's own zero-fee transaction filled the block. No chains are possible, so raw = effective.
    assert stats_for([COINBASE, {"txid": "t", "fee": 0, "vsize": 997_000, "value": 0, "rate": 0}])["fee_source"] == "summary-effective"


def test_a_summary_without_effective_rates_stays_raw_when_chains_are_possible():
    txs = [COINBASE] + [{"txid": str(i), "fee": 150, "vsize": 150, "value": 0, "rate": 1.0} for i in range(50)]
    assert stats_for(txs)["fee_source"] == "summary-raw"
