"""Only complete, up-to-date pictures of the queue may sharpen a bid (live.collector.projection, model_a.stage2)."""

import json
import sqlite3
from types import SimpleNamespace

import numpy as np

from live import contestants
from live.collector import projection
from model_a import stage2

TIP = 980_300
JOHOE = json.dumps([[1, [5], [30_000_000], [9]], [2, [5], [36_000_000], [9]]])     # rows of (time, counts, vsizes, fees)


def blocks(total_mvb: float, p10: float = 0.17) -> str:
    """A mempool-blocks answer: two full blocks and the rest of the queue in a third."""
    one = {"nTx": 5000, "medianFee": p10 + 0.01, "feeRange": [p10 - 0.01, p10, p10, p10 + 0.01, 0.3, 1.0, 50.0]}
    return json.dumps([{**one, "blockVSize": v * 1e6} for v in (1, 1, total_mvb - 2)])


class Servers:
    """mempool.space behind a connection: each new connection reaches the next of these (height, answer) servers."""

    def __init__(self, *servers):
        self.servers, self.at = servers, 0

    def connect(self):
        self.at += 1

    def processed_height(self, tries=3):
        if self.servers[self.at] is None:
            raise RuntimeError("connection reset")
        return self.servers[self.at][0]

    def mempool_blocks(self, tries=3):
        return self.servers[self.at][1]


def test_it_asks_until_a_server_is_up_to_date_and_complete():
    good = blocks(35.0)
    src = Servers((TIP, blocks(7.0)), (TIP - 1, blocks(35.5)), None, (TIP, good), (TIP, blocks(35.0)))
    assert projection(src, TIP, JOHOE) == good
    assert src.at == 3                                         # the quotes that follow come from this server


def test_a_good_first_server_is_asked_once():
    src = Servers((TIP, blocks(35.0)))
    assert projection(src, TIP, JOHOE) == blocks(35.0) and src.at == 0


def test_without_a_complete_server_the_most_complete_one_counts_and_a_late_one_never_does():
    small, bigger = blocks(7.0), blocks(11.0)
    assert projection(Servers((TIP, small), (TIP, bigger), *[(TIP - 1, blocks(35.0))] * 4), TIP, JOHOE) == bigger
    assert projection(Servers(*[(TIP - 1, blocks(35.0))] * 6), TIP, JOHOE) is None


def test_without_johoe_the_answer_gets_the_benefit_of_the_doubt():
    assert projection(Servers((TIP, blocks(7.0))), TIP, None) == blocks(7.0)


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
