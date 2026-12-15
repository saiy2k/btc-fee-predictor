"""Only complete, up-to-date pictures of the queue may sharpen a bid (live.collector.projection, model_a.stage2), and
mempool.space's servers are changed when one fails (live.sources)."""

import json
import sqlite3
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from live import collector, contestants, sources
from live.collector import projection, stuck
from model_a import stage2

TIP = 980_300
JOHOE = json.dumps([[1, [5], [30_000_000], [9]], [2, [5], [36_000_000], [9]]])     # rows of (time, counts, vsizes, fees)


def blocks(total_mvb: float, p10: float = 0.17) -> str:
    """A mempool-blocks answer: two full blocks and the rest of the queue in a third."""
    one = {"nTx": 5000, "medianFee": p10 + 0.01, "feeRange": [p10 - 0.01, p10, p10, p10 + 0.01, 0.3, 1.0, 50.0]}
    return json.dumps([{**one, "blockVSize": v * 1e6} for v in (1, 1, total_mvb - 2)])


class Servers:
    """mempool.space's servers, each a (height, answer) or None if it does not answer. `server`: the one we talk to."""

    def __init__(self, *servers):
        self.servers, self.server = servers, 0

    def move_on(self):
        self.server = (self.server + 1) % len(self.servers)

    def processed_height(self, tries=3):
        if self.servers[self.server] is None:
            raise RuntimeError("connection reset")
        return self.servers[self.server][0]

    def mempool_blocks(self, tries=3):
        return self.servers[self.server][1]


def test_it_asks_until_a_server_is_up_to_date_and_complete():
    good = blocks(35.0)
    src = Servers((TIP, blocks(7.0)), (TIP - 1, blocks(35.5)), None, (TIP, good), (TIP, blocks(35.0)))
    assert projection(src, TIP, JOHOE) == good
    assert src.server == 3                                     # the quotes that follow come from this server


def test_a_good_first_server_is_asked_once():
    src = Servers((TIP, blocks(35.0)), (TIP, blocks(36.0)))
    assert projection(src, TIP, JOHOE) == blocks(35.0) and src.server == 0


def test_without_a_complete_server_we_stay_with_the_most_complete_one_and_a_late_one_never_counts():
    small, bigger = blocks(7.0), blocks(11.0)
    src = Servers((TIP, small), (TIP, bigger), *[(TIP - 1, blocks(35.0))] * 4)
    assert projection(src, TIP, JOHOE) == bigger and src.server == 1
    src = Servers(*[(TIP - 1, blocks(35.0))] * 6)
    assert projection(src, TIP, JOHOE) is None and src.server == 0


def test_a_server_that_stopped_is_noticed(monkeypatch):
    monkeypatch.setattr(collector.time, "sleep", lambda s: None)
    src = lambda ours, others: SimpleNamespace(esplora_height=lambda: others, tip_hash=lambda: "h", block=lambda h: {"height": ours})
    assert stuck(src(TIP, TIP + 1), TIP)
    assert not stuck(src(TIP + 1, TIP + 1), TIP)               # only a moment later than blockstream.info
    assert not stuck(src(TIP, TIP), TIP)
    assert not stuck(SimpleNamespace(esplora_height=lambda: 1 / 0), TIP)                  # no answer: stay


@pytest.fixture
def feeds(monkeypatch):
    """Sources with three servers; `say` maps (server, path) to an answer, a status code or an exception."""
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    monkeypatch.setattr(sources.socket, "getaddrinfo", lambda *a: [(0, 0, 0, "", (f"10.0.0.{i}", 443)) for i in (3, 1, 2)])
    src, say = sources.Sources(), {}

    def answer(request):
        assert request.url.host == "blockstream.info" or request.headers["host"] == request.extensions["sni_hostname"] == "mempool.space"
        a = say[(request.url.host, request.url.path)]
        if isinstance(a, Exception):
            raise a
        return httpx.Response(a) if isinstance(a, int) else httpx.Response(200, text=a)
    src.client = httpx.Client(transport=httpx.MockTransport(answer))
    return src, say


def test_the_servers_take_turns(feeds, monkeypatch):
    src, _ = feeds
    seen = [src.server]
    for _ in range(3):
        src.move_on()
        seen.append(src.server)
    assert seen == ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.1"]
    monkeypatch.setattr(sources.socket, "getaddrinfo", lambda *a: (_ for _ in ()).throw(OSError("no DNS")))
    src.move_on()
    assert src.server == "10.0.0.2"                            # still known


def test_a_request_moves_on_from_a_server_that_fails_but_not_from_one_that_refuses(feeds):
    src, say = feeds
    path = "/api/blocks/tip/hash"
    say |= {("10.0.0.1", path): httpx.ConnectTimeout("hangs"), ("10.0.0.2", path): 502, ("10.0.0.3", path): "abc"}
    assert src.tip_hash() == "abc" and src.server == "10.0.0.3"
    assert src.tip_hash() == "abc" and src.server == "10.0.0.3"                           # and stays with a good one
    say[("10.0.0.3", path)] = 429
    with pytest.raises(RuntimeError, match="429"):
        src.tip_hash()
    assert src.server == "10.0.0.3"
    with pytest.raises(RuntimeError):
        src.text("https://mempool.space/api/blocks/tip/hash", tries=1)
    assert src.server == "10.0.0.3"                                                       # one try: no moving
    say[("blockstream.info", "/api/blocks/tip/height")] = "980300"
    assert src.esplora_height() == 980_300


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


def test_an_average_contestant_bids_with_the_mean_of_its_sets_of_steps(monkeypatch):
    F, grid = np.array([0.1, 0.5, 0.9]), np.array([0.15, 0.18, 1.0])
    curves = {"": np.array([0.0, 0.6, 0.9]), "q": np.array([0.2, 0.8, 1.0])}
    monkeypatch.setattr(contestants, "sharpen", lambda F, grid, k, x, kind="": (curves[kind], f"s2{kind}"))
    monkeypatch.setattr(contestants, "model_inputs", lambda x: {"_queue": np.zeros((2, 28))})
    out, log = contestants.sharpened({"average": [{"stage2": True}, {"formula": 0.6, "stage2": "q"}]}, F, grid, 1, None)
    assert np.allclose(out, [0.1, 0.7, 0.95]) and log == {"stage2_version": ["s2", "s2q"]}
