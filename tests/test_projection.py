"""Only complete pictures of the queue may sharpen a bid (model_a/stage2.py, live/contestants.py). Which of mempool.space's
servers they come from: tests/test_collector.py."""

import json
import sqlite3
from types import SimpleNamespace

import numpy as np

from live import contestants
from model_a import stage2

JOHOE = json.dumps([[1, [5], [30_000_000], [9]], [2, [5], [36_000_000], [9]]])     # rows of (time, counts, vsizes, fees)


def blocks(total_mvb: float, p10: float = 0.17) -> str:
    """A mempool-blocks answer: two full blocks and the rest of the queue in a third."""
    one = {"nTx": 5000, "medianFee": p10 + 0.01, "feeRange": [p10 - 0.01, p10, p10, p10 + 0.01, 0.3, 1.0, 50.0]}
    return json.dumps([{**one, "blockVSize": v * 1e6} for v in (1, 1, total_mvb - 2)])


def test_stage_2_stands_aside_without_a_complete_projection(monkeypatch):
    F, grid = np.array([0.1, 0.5, 0.9]), np.array([0.15, 0.18, 1.0])
    monkeypatch.setattr(contestants, "stage2_model", lambda k, kind="": SimpleNamespace(
        predict_proba=lambda X: np.column_stack([np.zeros(3), [0.0, 0.8, 0.95]]), landings=None, info={"version": "s2-test"}))
    for raw, used in ((blocks(7.0), False), (None, False), (blocks(35.0), True)):
        out, version = contestants.sharpen(F, grid, 1, SimpleNamespace(snapshot={"mempool_blocks": raw, "johoe": JOHOE}))
        assert (version == "s2-test") == used
        assert np.allclose(out, [0.0, 0.8, 0.95] if used else F)


def test_incomplete_projections_are_left_out_of_stage_2s_training():
    con = sqlite3.connect(":memory:")
    con.execute("create table snapshots (tip_height integer, mempool_blocks text, johoe text)")
    con.executemany("insert into snapshots values (?,?,?)", [(1, blocks(35.0), JOHOE), (2, blocks(7.0), JOHOE), (3, blocks(7.0), None)])
    assert sorted(stage2.snapshots(con)) == [1, 3]


def test_an_average_contestant_bids_with_the_mean_of_its_sets_of_steps(monkeypatch):
    F, grid = np.array([0.1, 0.5, 0.9]), np.array([0.15, 0.18, 1.0])
    curves = {"": np.array([0.0, 0.6, 0.9]), "q": np.array([0.2, 0.8, 1.0])}
    monkeypatch.setattr(contestants, "sharpen", lambda F, grid, k, x, kind="": (curves[kind], f"s2{kind}"))
    monkeypatch.setattr(contestants, "model_inputs", lambda x: {"_queue": np.zeros((2, 28))})
    monkeypatch.setattr(contestants, "stage2_model", lambda k, kind: SimpleNamespace(shares=None))
    out, log = contestants.sharpened({"average": [{"stage2": True}, {"formula": 0.6, "stage2": "q"}]}, F, grid, 1, None)
    assert np.allclose(out, [0.1, 0.7, 0.95]) and log == {"stage2_version": ["s2", "s2q"]}


def test_the_formula_takes_its_bucket_shares_from_the_stage_2_fitted_with_them(monkeypatch):
    from model_a import queue_formula as qf
    grid, lv = np.array([0.15, 0.2, 0.9, 1.0, 1.1, 1.2, 2.0]), np.zeros((2, len(qf.EDGES)))
    lv[0], lv[1] = np.linspace(1.5, 0, len(qf.EDGES)), 0.01
    F, shares = np.linspace(0.2, 0.9, 7), qf.bucket_shares(np.array([1.0, 1.0, 1.1]), grid)
    monkeypatch.setattr(contestants, "model_inputs", lambda x: {"_queue": lv})
    monkeypatch.setattr(contestants, "sharpen", lambda F, grid, k, x, kind="": (F, kind))
    monkeypatch.setattr(contestants, "stage2_model", lambda k, kind: SimpleNamespace(shares={"q": None, "b": shares}[kind]))
    for kind, s in (("q", None), ("b", shares)):
        out, _ = contestants.sharpened({"formula": 0.6, "stage2": kind}, F, grid, 2, None)
        assert np.allclose(out, qf.mix(F[None], lv[None], grid, 2, 0.6, s)[0])
    assert not np.allclose(qf.mix(F[None], lv[None], grid, 2, 0.6, shares), qf.mix(F[None], lv[None], grid, 2, 0.6))
