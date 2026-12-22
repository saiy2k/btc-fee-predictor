"""The collector's round for one block, and its loop, against a small made-up world behind httpx (live/collector.py)."""

import json
import threading
import time
from concurrent.futures import wait

import httpx
import pytest

from live import collector, sources
from live.adapters import Adapter, from_quote, last_block
from live.db import connect
from live.sources import DOUBTFUL, GOOD, SILENT, Sources

A, B, C = "10.0.0.1", "10.0.0.2", "10.0.0.3"
BASE = 980_000
QUEUE = 35.0       # vMB waiting, according to johoe


def projected(total: float) -> str:
    """A mempool-blocks answer holding `total` vMB."""
    one = {"nTx": 5000, "medianFee": 0.2, "feeRange": [0.1, 0.17, 0.17, 0.2, 0.3, 1.0, 50.0]}
    return json.dumps([{**one, "blockVSize": v * 1e6} for v in (1, 1, total - 2)])


class World:
    """Blocks BASE.., the newest of which each server knows up to its own height, and everyone's quotes."""

    def __init__(self, n: int = 40):
        self.blocks = {}
        self.chain = [self.mine(BASE + i, f"b{i}", f"b{i - 1}") for i in range(n)]
        tip = BASE + 25
        self.servers = {s: {"height": tip, "processed": None, "queue": QUEUE} for s in (A, B, C)}
        self.down: set[str] = set()      # addresses and sites that do not answer
        self.other_ways: dict[str, str] = {}     # second addresses, and which server each is
        self.raw: set[str] = set()       # blocks served with raw feerates only
        self.rebuildable = True

    def mine(self, height, h, prev, p10=0.2):
        self.blocks[h] = {"id": h, "height": height, "previousblockhash": prev, "timestamp": 1_797_000_000 + 600 * (height - BASE),
                          "tx_count": 3000, "weight": 3_993_000, "extras": {"feeRange": [0.1, p10, 0.3, 0.5, 1.0, 5.0, 90.0]}}
        return h

    def all_at(self, height):
        for s in self.servers.values():
            s["height"] = height

    def answer(self, request):
        host, path = request.url.host, request.url.path
        if host in self.down:
            raise httpx.ConnectTimeout("hangs")
        host = self.other_ways.get(host, host)
        a = self.other(host, path) if host not in self.servers else self.mempool_space(self.servers[host], path.removeprefix("/api/"))
        return httpx.Response(404) if a is None else httpx.Response(200, text=a if isinstance(a, str) else json.dumps(a))

    def other(self, host, path):
        if host.startswith("johoe"):
            now = int(time.time())
            return "call([\n" + ",\n".join(f"[{now - 60 * i},[5],[{int(QUEUE * 1e6)}],[9]]" for i in (2, 1, 0)) + ",\n])"
        return {"/api/blocks/tip/height": str(BASE + 99), "/api/fee-estimates": {"2": 2.5}}[path]

    def mempool_space(self, s, path):
        known = self.chain[:s["height"] - BASE + 1]
        if path == "blocks/tip/hash":
            return known[-1]
        if path.startswith("block-height/"):
            return next((h for h in known if self.blocks[h]["height"] == int(path.split("/")[1])), None)
        if path.startswith("v1/block/") and path.endswith("/summary"):
            h = path.split("/")[2]
            return [{"txid": "c", "fee": 0, "vsize": 200, "rate": 0}] + [
                {"txid": str(i), "fee": 10, "vsize": 100, "rate": 0.1} for i in range(50)] if h in known else None
        if path.startswith("v1/block/"):
            b = self.blocks.get(path.split("/")[2])
            if b is None or b["id"] not in known:
                return None
            return {**b, "extras": {"feeRange": [0] * 7}} if b["id"] in self.raw else b
        if path.endswith("/raw"):
            return "raw" if self.rebuildable else None
        if path == "v1/difficulty-adjustment":
            return {"nextRetargetHeight": (s["processed"] or s["height"]) + 100, "remainingBlocks": 100}
        return {"v1/fees/mempool-blocks": projected(s["queue"]), "v1/fees/precise": {"fastestFee": round(s["queue"] / 10, 3)},
                "v1/fees/recommended": {"fastestFee": 4}, "mempool": {"count": 1}}[path]


@pytest.fixture
def world(monkeypatch):
    w = World()
    monkeypatch.setattr(sources.socket, "getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", (s, 443)) for s in [*w.servers, *w.other_ways]])
    monkeypatch.setattr(sources, "HEAD_START", 0.1)
    monkeypatch.setattr(sources, "CATCH_UP", 0.01)
    monkeypatch.setattr(sources, "effective_summary", lambda txs, raw: [{**t, "rate": 3 * t["rate"]} for t in txs])
    monkeypatch.setattr(sources.time, "sleep", lambda s, sleep=time.sleep: sleep(min(s, 0.005)))
    monkeypatch.setattr(collector, "current", lambda: [
        Adapter("last", "v1", 1, last_block), Adapter("fastest", "v1", 1, from_quote("mempool_precise", "fastestFee")),
        Adapter("core", "v1", 2, from_quote("core", "2")), Adapter("johoe", "v1", 1, lambda x: (float(len(json.loads(x.johoe_2h))), "rows"))])
    return w


@pytest.fixture
def src(world):
    """Sources in the made-up world. `sent` lists every question handed to its threads, for `settle`."""
    s = Sources()
    s.client = httpx.Client(transport=httpx.MockTransport(world.answer))
    s.sent, submit = [], s.pool.submit

    def tracked(*args, **kwargs):
        future = submit(*args, **kwargs)
        s.sent.append(future)
        return future
    s.pool.submit = tracked
    return s


def settle(src):
    """Wait for every question still on its way. Sources.each hands back the first answers and lets the slower ones
    run on, and what those find out about a server (its standing, its address) lands when they are through: without
    this, before or after a test looks, as the threads happen to run."""
    landed = 0
    while landed < len(src.sent):
        landed = len(src.sent)
        wait(src.sent[:landed])


@pytest.fixture
def con(world, src, tmp_path):
    """A database with the 20 blocks up to BASE + 25, and no question about them still on its way: a test that
    changes the world would otherwise have some of them answered by the new one."""
    c = connect(tmp_path / "bids.sqlite")
    for h in range(BASE + 6, BASE + 26):
        collector.fill_block(c, src, h)
    settle(src)
    return c


def bids(con, height):
    return {r["contestant"]: (r["status"], r["bid_feerate"]) for r in con.execute("select * from bids where tip_height = ?", (height,))}


def new_block(con, src, world, height=BASE + 26):
    world.all_at(height)
    collector.on_new_block(con, src, src.block(world.chain[height - BASE]), time.time())


def test_a_new_block_gets_its_bids_and_is_scored_when_the_next_one_is_in(con, src, world):
    new_block(con, src, world)
    assert bids(con, BASE + 26) == {"last": ("on_time", 0.2), "fastest": ("on_time", 3.5), "core": ("on_time", 2.5), "johoe": ("on_time", 3.0)}
    snap = con.execute("select * from snapshots").fetchone()
    assert snap["mempool_blocks"] == projected(QUEUE) and len(json.loads(snap["johoe"])) == 3
    assert con.execute("select count(*) from scores").fetchone()[0] == 0
    new_block(con, src, world, BASE + 27)
    assert con.execute("select count(*), sum(on_time) from scores").fetchone()[:] == (3, 3)      # core's is for two blocks


def test_bids_are_late_if_any_server_knows_the_next_block(con, src, world):
    ask = src.ask
    src.ask = lambda s, path, **kw: (world.servers[C].update(height=BASE + 27) if path == "blocks/tip/hash" else None) or ask(s, path, **kw)
    new_block(con, src, world)
    assert {status for status, _ in bids(con, BASE + 26).values()} == {"late"}


def test_bids_are_late_if_the_quotes_are_from_after_the_next_block(con, src, world):
    for s in world.servers.values():
        s["processed"] = BASE + 27
    new_block(con, src, world)
    assert {status for status, _ in bids(con, BASE + 26).values()} == {"late"}


def test_whether_bids_are_late_waits_for_an_answer(con, src, world, monkeypatch):
    tips = iter([set(), set(), {"b26"}])
    monkeypatch.setattr(src, "tips", lambda: next(tips))
    new_block(con, src, world)
    assert bids(con, BASE + 26)["last"][0] == "on_time" and next(tips, None) is None


def test_a_feed_that_is_down_only_costs_the_bids_that_need_it(con, src, world):
    world.down = {"johoe.jochen-hoenicke.de", "blockstream.info", A}
    new_block(con, src, world)
    assert {k: s for k, (s, _) in bids(con, BASE + 26).items()} == {"last": "on_time", "fastest": "on_time", "core": "error", "johoe": "error"}


def test_quotes_come_from_a_server_that_is_up_to_date_and_holds_the_whole_queue(con, src, world):
    world.servers[A]["queue"] = 14.0
    world.servers[B]["processed"] = BASE + 25
    new_block(con, src, world)
    assert bids(con, BASE + 26)["fastest"] == ("on_time", 3.5)
    assert src.servers[0] == C and src.standing[C] == GOOD


def test_bids_do_not_wait_long_for_core(con, src, world, monkeypatch):
    monkeypatch.setattr(collector, "CORE_BY", 0.2)
    monkeypatch.setattr(src, "core_estimates", lambda height: threading.Event().wait(1.5) or "{}")
    start = time.time()
    new_block(con, src, world)
    assert time.time() - start < 1.0
    assert {k: s for k, (s, _) in bids(con, BASE + 26).items()} == {"last": "on_time", "fastest": "on_time", "core": "error", "johoe": "on_time"}


def look(src, height=BASE + 25, share=QUEUE):
    rows = json.dumps([[1, [5], [int(share * 1e6)], [9]]])
    return collector.best_look(src, height, lambda: rows)


def test_without_a_good_server_the_most_complete_one_that_is_up_to_date_is_used(src, world):
    world.servers[A]["queue"], world.servers[B]["queue"], world.servers[C]["processed"] = 7.0, 11.0, BASE + 24
    x = look(src)
    assert (x["server"], x["mempool_blocks"]) == (B, projected(11.0)) and set(src.standing.values()) == {DOUBTFUL}
    for s in world.servers.values():
        s["processed"] = BASE + 24
    x = look(src)
    assert x["mempool_blocks"] is None and x["mempool_precise"] is not None     # stage 2 stands aside, the quote still counts
    world.down = {A, B, C}
    x = look(src)
    assert x["server"] is None and x["mempool_precise"] is None


def test_without_johoe_a_queue_gets_the_benefit_of_the_doubt(src, world):
    for s in world.servers.values():
        s["queue"] = 7.0
    assert collector.best_look(src, BASE + 25, lambda: None)["mempool_blocks"] == projected(7.0)


def test_a_raw_block_is_rebuilt_for_the_models_now_or_with_the_next_block(con, src, world):
    world.raw, world.rebuildable = {"b26", "b27"}, False
    new_block(con, src, world)
    assert con.execute("select count(*) from rebuilt_fees").fetchone()[0] == 0
    world.rebuildable = True
    new_block(con, src, world, BASE + 27)
    assert [r[0] for r in con.execute("select hash from rebuilt_fees order by height")] == ["b26", "b27"]
    assert [(b["fee_source"], round(b["fee_p10"], 3)) for b in collector.model_blocks(con, BASE + 27)[-3:]] == [
        ("api", 0.2), ("rebuilt", 0.3), ("rebuilt", 0.3)]
    assert con.execute("select count(*) from blocks where fee_source = 'summary-raw'").fetchone()[0] == 2       # the board itself waits
    world.raw = {"b27"}
    found = collector.better_fees(src, collector.raw_blocks(con, BASE + 27, 144))
    con.execute("update blocks set hash = 'other' where hash = 'b27'")
    collector.save_better(con, found + [({**world.blocks["b27"], "first_seen": 1.0}, found[0][1])])              # b27 was replaced meanwhile
    assert con.execute("select fee_source, fee_p10 from blocks where height = ?", (BASE + 26,)).fetchone()[:] == ("api", 0.2)
    assert con.execute("select fee_source from blocks where hash = 'other'").fetchone()[0] == "summary-raw"


def test_the_summary_of_an_old_raw_block_is_asked_for_again(src, world, monkeypatch):
    world.raw = {"b25"}
    asked = []
    monkeypatch.setattr(src, "fees", lambda b: asked.append(b["id"]) or {"fee_source": "summary-effective"})
    b = {"id": "b25", "tx_count": 3000, "first_seen": time.time() - 60}
    assert collector.better_fees(src, [b]) == [] and asked == []
    old = {**b, "first_seen": time.time() - 3600}
    assert collector.better_fees(src, [old]) == [(old, {"fee_source": "summary-effective"})] and asked == ["b25"]


@pytest.fixture
def running(con, src, world, monkeypatch):
    """collector.run on this world. `script` holds what changes in the world, one step for each time the loop looks
    for a new block."""
    monkeypatch.setattr(collector, "connect", lambda: con)
    monkeypatch.setattr(collector, "Sources", lambda: src)

    def run(*script, blocks):
        steps, look_for = iter(script), src.new_tip

        def new_tip(known, everyone):
            next(steps, lambda: None)()
            return look_for(known, everyone=True)
        monkeypatch.setattr(src, "new_tip", new_tip)
        collector.run(poll=0, max_blocks=blocks)
    return run


def test_the_loop_bids_on_new_blocks_and_fills_in_skipped_ones(con, world, running):
    running(lambda: None, lambda: world.all_at(BASE + 26), lambda: None, lambda: world.all_at(BASE + 28), blocks=2)
    assert len(bids(con, BASE + 26)) == 4 and len(bids(con, BASE + 28)) == 4
    assert bids(con, BASE + 27) == {} and con.execute("select first_seen from blocks where hash = 'b27'").fetchone()[0] is None


def test_the_loop_ignores_a_block_that_lost_the_race_until_the_chain_goes_on_from_it(con, world, running):
    def rival():
        world.chain[26] = world.mine(BASE + 26, "rival", "b25")

    def rival_wins():
        world.chain[27] = world.mine(BASE + 27, "r27", "rival")
        world.all_at(BASE + 27)
    running(lambda: world.all_at(BASE + 26), rival, lambda: None, blocks=1)
    assert len(bids(con, BASE + 26)) == 4
    running(rival, lambda: None, rival_wins, blocks=1)
    assert [r["hash"] for r in con.execute("select hash from blocks where height >= ? order by height", (BASE + 26,))] == ["rival", "r27"]
    assert {r[0] for r in con.execute("select status from bids where tip_hash = 'b26'")} == {"reorged"}
    assert len(bids(con, BASE + 27)) == 4


def test_the_loop_goes_on_after_a_failed_round(con, src, world, running, monkeypatch):
    fees, fail = src.fees, iter([True])

    def flaky(block, rebuild=False):
        if rebuild and next(fail, False):
            raise sources.NoAnswer("summary")
        return fees(block, rebuild)
    monkeypatch.setattr(src, "fees", flaky)
    running(lambda: world.all_at(BASE + 26), blocks=1)
    assert len(bids(con, BASE + 26)) == 4


def test_the_opponents_are_asked_again_a_minute_later(con, src, world, running, monkeypatch):
    monkeypatch.setattr(collector, "REQUOTE_AFTER", 0)
    monkeypatch.setattr(collector, "REQUOTES", [Adapter("fastest@60s", "v1", 1, from_quote("mempool_precise", "fastestFee"))])
    running(lambda: world.all_at(BASE + 26), lambda: None, lambda: world.all_at(BASE + 27), blocks=2)
    assert bids(con, BASE + 26)["fastest@60s"] == ("on_time", 3.5)


def test_a_start_on_a_line_where_only_the_second_addresses_answer(con, src, world):
    world.down, world.other_ways = {A, B, C}, {"2001:db8::1": A, "2001:db8::3": C}
    src.find_servers()
    assert collector.catch_up(con, src) == BASE + 25
    assert src.servers == [A, C, B] and src.ways[A][0] == "2001:db8::1" and src.standing[B] == SILENT
    new_block(con, src, world)
    settle(src)                # the bids only wait for the first good server; the other is rated when its answer is in
    assert len(bids(con, BASE + 26)) == 4 and src.standing[A] == GOOD


def test_the_first_round_after_an_outage_records_the_gap(con, src, world):
    world.all_at(BASE + 30)
    assert collector.catch_up(con, src) == BASE + 30
    assert con.execute("select last_height, new_height from gaps").fetchone()[:] == (BASE + 25, BASE + 30)
    assert con.execute("select count(*) from blocks").fetchone()[0] == 25
    world.all_at(BASE + 28)                                      # every server behind what we have: we stay where we are
    assert collector.catch_up(con, src) == BASE + 30
