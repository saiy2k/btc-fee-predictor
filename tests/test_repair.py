"""data.repair_blocks: exact fee figures for a block that came in whole numbers, without a network."""

import json
import types

import pytest

from data import repair_blocks
from tests.test_effective import _block, _txid

BLOCK = {"height": 980410, "hash": "ab", "tx_count": 3, "fee_range": [0, 0, 0, 0, 1, 2, 401], "fee_precision": "int"}


@pytest.fixture
def site(monkeypatch):
    """A block with a cheap parent (1 sat/vB) and the generous child that pays for it, as the site serves it."""
    raw, txs = _block()
    vsizes = [(3 * len(legacy) + len(full)) / 4 for legacy, full in txs]
    fees = [0, vsizes[1] * 1.0, vsizes[2] * 9.0]
    summary = [{"txid": _txid(legacy), "fee": f, "vsize": v, "rate": f / v} for (legacy, _), f, v in zip(txs, fees, vsizes)]
    served = {"summary": summary, "raw": raw, "asked": []}

    def get(client, throttle, url, stats):
        what = url.rsplit("/", 1)[1]
        served["asked"].append(url.removeprefix(repair_blocks.BASE))
        return types.SimpleNamespace(json=lambda: served["summary"], content=served["raw"])

    monkeypatch.setattr(repair_blocks, "get", get)
    return served


def test_a_raw_summary_is_made_exact_with_the_raw_block(site):
    fixed = repair_blocks.repair(None, None, BLOCK, {})
    assert site["asked"] == ["/api/v1/block/ab/summary", "/api/block/ab/raw"]
    assert fixed["fee_precision"] == "float" and fixed["repaired"] == "rebuilt"
    parent, child = site["summary"][1:]
    package = (parent["fee"] + child["fee"]) / (parent["vsize"] + child["vsize"])      # the parent rides with the child
    assert fixed["fee_range"][5] == pytest.approx(package) and fixed["fee_range"][6] == pytest.approx(package)
    assert BLOCK["fee_precision"] == "int" and json.loads(json.dumps(fixed)) == fixed


def test_a_summary_with_effective_rates_needs_no_raw_block(site):
    for t in site["summary"][1:]:
        t["rate"] = 5.0
    fixed = repair_blocks.repair(None, None, BLOCK, {})
    assert site["asked"] == ["/api/v1/block/ab/summary"]
    assert fixed["repaired"] == "summary" and fixed["fee_range"][5] == 5.0


def test_a_raw_block_that_does_not_fit_leaves_the_block_for_the_next_run(site):
    site["raw"] = site["raw"][:-1]
    assert repair_blocks.repair(None, None, BLOCK, {}) is None
