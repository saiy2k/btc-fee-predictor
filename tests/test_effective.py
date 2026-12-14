import hashlib
import sqlite3

import pytest

from core.effective import effective_rates, effective_summary, parse_block

GENESIS = bytes.fromhex(
    "0100000000000000000000000000000000000000000000000000000000000000000000003ba3edfd7a7b12b27ac72c3e67768f617fc81bc3"
    "888a51323a9fb8aa4b1e5e4a29ab5f49ffff001d1dac2b7c01010000000100000000000000000000000000000000000000000000000000"
    "00000000000000ffffffff4d04ffff001d0104455468652054696d65732030332f4a616e2f32303039204368616e63656c6c6f72206f6e"
    "206272696e6b206f66207365636f6e64206261696c6f757420666f722062616e6b73ffffffff0100f2052a01000000434104678afdb0fe"
    "5548271967f1a67130b7105cd6a828e03909a67962e0ea1f61deb649f6bc3f4cef38c4f35504e51ec112de5c384df7ba0b8d578a4c702b"
    "6bf11d5fac00000000")


def test_genesis_coinbase_txid():
    (txid, prevs, weight), = parse_block(GENESIS)
    assert txid == "4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b"
    assert prevs == ["00" * 32]
    assert weight == 4 * (len(GENESIS) - 81)    # no witness: four weight units per byte


def _tx(prevs: list[str], witness: bool) -> tuple[bytes, bytes]:
    """A transaction as (serialized, legacy serialization without witness)."""
    ins = bytes([len(prevs)]) + b"".join(bytes.fromhex(p)[::-1] + b"\x00" * 4 + b"\x00" + b"\xff" * 4 for p in prevs)
    outs = b"\x01" + (1000).to_bytes(8, "little") + b"\x16" + b"\x00\x14" + b"\x11" * 20
    legacy = b"\x02\x00\x00\x00" + ins + outs + b"\x00" * 4
    if not witness:
        return legacy, legacy
    wit = b"".join(b"\x02" + b"\x47" + b"\x30" * 71 + b"\x21" + b"\x02" * 33 for _ in prevs)
    return b"\x02\x00\x00\x00\x00\x01" + ins + outs + wit + b"\x00" * 4, legacy


def _txid(legacy: bytes) -> str:
    return hashlib.sha256(hashlib.sha256(legacy).digest()).digest()[::-1].hex()


def _block():
    coinbase, cb_legacy = _tx(["00" * 32], witness=False)
    parent, p_legacy = _tx(["aa" * 32], witness=True)
    child, c_legacy = _tx([_txid(p_legacy), "bb" * 32], witness=True)
    raw = b"\x00" * 80 + b"\x03" + coinbase + parent + child
    return raw, [(cb_legacy, coinbase), (p_legacy, parent), (c_legacy, child)]


def test_segwit_txid_weight_and_parents():
    raw, txs = _block()
    parsed = parse_block(raw)
    assert [t[0] for t in parsed] == [_txid(legacy) for legacy, _ in txs]
    assert [t[2] for t in parsed] == [3 * len(legacy) + len(full) for legacy, full in txs]
    assert parsed[2][1] == [parsed[1][0], "bb" * 32]


def test_trailing_bytes_are_refused():
    raw, _ = _block()
    with pytest.raises(ValueError):
        parse_block(raw + b"\x00")


def test_standalone_transactions_keep_their_own_rate():
    assert effective_rates([0, 150, 300], [100, 100, 150], [[], [], []]) == [0.0, 1.5, 2.0]


def test_child_pays_for_parent():
    # parent 0.1 sat/vB, child 10 sat/vB: both are mined at the package rate, 2100 / 1200
    r = effective_rates([0, 100, 2000], [100, 1000, 200], [[], [], [1]])
    assert r[1] == pytest.approx(1.75) and r[2] == pytest.approx(1.75)


def test_a_generous_parent_is_not_dragged_down_by_its_child():
    r = effective_rates([0, 1000, 10], [100, 100, 100], [[], [], [1]])
    assert r[1:] == [pytest.approx(10.0), pytest.approx(0.1)]


def test_a_later_package_is_capped_by_the_one_it_depends_on():
    # P (0) has children E (20) and D (15). E's package {P, E} goes first at 10; D is left alone at 15,
    # but it depends on a package mined at 10, so it counts at 10 (mempool.space's dependency rate).
    r = effective_rates([0, 0, 2000, 1500], [100, 100, 100, 100], [[], [], [1], [1]])
    assert r[1:] == [pytest.approx(10.0), pytest.approx(10.0), pytest.approx(10.0)]


def test_effective_summary_uses_raw_block_sizes_and_links():
    raw, txs = _block()
    parsed = parse_block(raw)
    w = [t[2] for t in parsed]
    summary = [{"txid": t[0], "fee": f, "vsize": round(t[2] / 4), "rate": f / round(t[2] / 4)}
               for t, f in zip(parsed, (0, 10, 5000))]
    out = effective_summary(summary, raw)
    package = 5010 / ((w[1] + w[2]) / 4)
    assert out[0]["rate"] == 0
    assert out[1]["rate"] == pytest.approx(package) and out[2]["rate"] == pytest.approx(package)


def test_effective_summary_refuses_a_different_block():
    raw, _ = _block()
    summary = [{"txid": "x", "fee": 0, "vsize": 1, "rate": 0}] * 3
    with pytest.raises(ValueError):
        effective_summary(summary, raw)


def test_models_get_rebuilt_figures_and_scores_do_not():
    from live.collector import model_blocks
    from live.db import SCHEMA
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    for h, src in ((100, "api"), (101, "summary-raw"), (102, "summary-raw")):
        con.execute("insert into blocks (height, hash, tx_count, weight, fee_p10, fee_p50, fee_p90, threshold, fee_source)"
                    " values (?,?,?,?,?,?,?,?,?)", (h, f"h{h}", 3000, 3_990_000, 0.1, 0.2, 1.0, 0.1, src))
    con.execute("insert into rebuilt_fees (hash, height, fee_p10, fee_p50, fee_p90, threshold) values ('h101', 101, 0.158, 0.2, 1.0, 0.158)")
    rows = model_blocks(con, 102)
    assert [r["fee_source"] for r in rows] == ["api", "rebuilt", "summary-raw"]   # 102 has no rebuilt figures yet
    assert rows[1]["threshold"] == 0.158 and rows[0]["threshold"] == 0.1
    assert con.execute("select fee_source, threshold from blocks where height = 101").fetchone()[:] == ("summary-raw", 0.1)
