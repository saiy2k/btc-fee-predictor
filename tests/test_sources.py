"""How the feeds are asked (live/sources.py): several of mempool.space's servers at once, the best answer counts."""

import json
import threading
import time

import httpx
import pytest

from live import sources
from live.sources import DOUBTFUL, GOOD, SILENT, NoAnswer, Sources

A, B, C = "10.0.0.1", "10.0.0.2", "10.0.0.3"
A6, B6 = "2001:db8::92:1", "2001:db8::92:2"     # the same servers' other addresses, in the tests about those


@pytest.fixture
def net(monkeypatch):
    """Sources whose mempool.space has the three servers A, B and C. `say` maps (server or site, path) to an answer: a
    text, a status code, an exception, a function giving one of those, or (seconds, answer) for a slow one. `asked`
    lists the requests as they came in."""
    addresses(monkeypatch, C, A, B)
    monkeypatch.setattr(sources, "HEAD_START", 0.15)
    say, asked = {}, []

    def answer(request):
        host, path = request.url.host, request.url.path.removeprefix("/api/")
        if host in (A, B, C, A6, B6):     # an address, but the certificate and the server must see the name
            assert request.headers["host"] == request.extensions["sni_hostname"] == "mempool.space"
        asked.append((host, path))
        a = say.get((host, path), 404)
        a = a() if callable(a) else a
        if isinstance(a, tuple):
            time.sleep(a[0])
            a = a[1]
        if isinstance(a, Exception):
            raise a
        return httpx.Response(a) if isinstance(a, int) else httpx.Response(200, text=a)
    src = Sources()
    src.client = httpx.Client(transport=httpx.MockTransport(answer))
    src.say, src.asked = say, asked
    return src


TIP = "blocks/tip/hash"
HANGS = httpx.ConnectTimeout("hangs")


def test_answers_come_as_they_arrive_and_failures_are_left_out(net):
    net.say |= {(A, TIP): (0.1, "a"), (B, TIP): "b", (C, TIP): HANGS}
    assert list(net.each(net.tip_hash, patience=5)) == [(B, "b"), (A, "a")]
    net.say[(A, TIP)] = (1.0, "a")
    start = time.time()
    assert list(net.each(net.tip_hash, patience=0.2)) == [(B, "b")] and time.time() - start < 0.8     # out of patience


def test_the_best_server_is_asked_first_and_the_others_if_it_does_not_do(net):
    net.say |= {(A, TIP): "a", (B, TIP): "b", (C, TIP): "c"}
    net.rate(B, GOOD)
    assert net.servers == [B, A, C]
    assert next(net.each(net.tip_hash, patience=5, first=1)) == (B, "b") and net.asked == [(B, TIP)]
    net.say[(B, TIP)] = (0.5, "b")                              # slow: the others are asked as well after the head start
    assert {a for _, a in net.each(net.tip_hash, patience=5, first=1)} == {"a", "b", "c"}
    net.say[(B, TIP)] = 502                                     # fails: the others are asked at once
    start = time.time()
    assert next(net.each(net.tip_hash, patience=5, first=1))[1] in "ac" and time.time() - start < 0.1


def test_servers_are_rated_by_how_they_answer(net):
    net.rate(A, GOOD)
    net.say |= {(A, TIP): HANGS, (B, TIP): 404, (C, TIP): 429}
    for s in (A, B, C):
        with pytest.raises(httpx.HTTPError):
            net.ask(s, TIP)
    assert net.standing == {A: SILENT, B: DOUBTFUL, C: SILENT}  # not knowing a block yet is no fault
    net.say[(A, TIP)] = "a"
    net.ask(A, TIP)
    assert net.standing[A] == DOUBTFUL                          # back, but is it any good?


def test_a_request_can_have_a_second_try(net):
    answers = iter([HANGS, "a", HANGS, HANGS])
    net.say[(A, TIP)] = lambda: next(answers)
    assert net.ask(A, TIP, tries=2) == b"a" and net.standing[A] == DOUBTFUL
    with pytest.raises(httpx.HTTPError):
        net.ask(A, TIP, tries=2)
    assert net.standing[A] == SILENT


def addresses(monkeypatch, *found):
    monkeypatch.setattr(sources.socket, "getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", (s, 443)) for s in found])


def test_a_silent_server_is_asked_at_its_other_address(net, monkeypatch):
    addresses(monkeypatch, B6, A6, C, B, A)
    net.find_servers()
    assert net.servers == [A, B, C] and net.ways == {A: [A, A6], B: [B, B6], C: [C]}
    net.say |= {(A, TIP): HANGS, (A6, TIP): "a", (B, TIP): HANGS, (B6, TIP): HANGS, (C, TIP): HANGS}
    assert net.ask(A, TIP, tries=2) == b"a"
    net.asked.clear()
    assert net.ask(A, TIP) == b"a" and net.asked == [(A6, TIP)]    # it stays with the one that works
    net.find_servers()
    assert net.ways[A] == [A6, A]                               # looking the addresses up again keeps that
    net.say[(A6, TIP)] = 429                                    # an answer, if not the one we want: no reason to turn
    with pytest.raises(httpx.HTTPStatusError):
        net.ask(A, TIP, tries=2)
    assert net.ways[A] == [A6, A]
    net.asked.clear()
    for s in (B, C):
        with pytest.raises(httpx.ConnectTimeout):
            net.ask(s, TIP, tries=3)
    assert [s for s, _ in net.asked] == [B, B6, B, C, C, C]


def test_two_questions_that_fail_together_turn_to_the_other_address_once(net, monkeypatch):
    addresses(monkeypatch, A, A6)
    net.find_servers()
    net.say |= {(A, TIP): (0.1, HANGS), (A6, TIP): "a"}
    assert list(net.pool.map(lambda _: safe_ask(net, A), range(2))) == [None, None]
    assert net.ways == {A: [A6, A]}


def safe_ask(net, server):
    try:
        return net.ask(server, TIP)
    except httpx.HTTPError:
        return None


def test_a_late_failure_at_the_old_address_does_not_silence_a_server_that_has_answered_since(net, monkeypatch):
    addresses(monkeypatch, A, A6)
    net.find_servers()
    asked, give_up = threading.Event(), threading.Event()

    def hang():
        asked.set()
        give_up.wait(5)
        return HANGS
    net.say |= {(A, TIP): hang, (A6, TIP): "a"}
    slow = net.pool.submit(safe_ask, net, A)     # one question is still waiting at the first address...
    assert asked.wait(5)
    net.say[(A, TIP)] = HANGS
    assert safe_ask(net, A) is None and net.ask(A, TIP) == b"a"     # ...when another fails there, and a third is answered at the other
    assert net.standing[A] == DOUBTFUL
    give_up.set()
    assert slow.result() is None and net.standing[A] == DOUBTFUL and net.ways == {A: [A6, A]}


def test_without_dns_the_known_servers_stay(net, monkeypatch):
    monkeypatch.setattr(sources.socket, "getaddrinfo", lambda *a, **kw: (_ for _ in ()).throw(OSError("no DNS")))
    net.find_servers()
    assert net.servers == [A, B, C]
    assert Sources().servers == ["mempool.space"]               # none known: by its name


def test_a_new_block_is_found_even_if_our_server_has_missed_it(net):
    net.rate(A, GOOD)
    net.say |= {(A, TIP): "old", (B, TIP): "new", (C, TIP): HANGS}
    assert net.new_tip({"old"}) is None                         # only the best one is asked
    assert net.new_tip({"old"}, everyone=True) == "new"
    assert net.new_tip({"old", "new"}, everyone=True) is None
    assert net.tips() == {"old", "new"}
    net.say |= {(A, TIP): HANGS, (B, TIP): HANGS}
    for everyone in (False, True):
        with pytest.raises(NoAnswer):
            net.new_tip({"old"}, everyone)
    assert net.tips() == set()


def test_a_race_goes_to_the_first_success(net):
    def fail():
        raise ValueError("no")
    assert net.race(fail, lambda: time.sleep(0.2) or "slow", lambda: time.sleep(0.05) or "quick") == "quick"
    with pytest.raises(NoAnswer, match="no"):
        net.race(fail, fail)


def test_a_big_file_comes_from_two_unlike_servers_at_once(net, monkeypatch):
    monkeypatch.setattr(sources.time, "sleep", lambda s, sleep=time.sleep: sleep(min(s, 0.2)))
    net.say |= {(A, "f"): (0.2, "a"), (B, "f"): "b", (C, "f"): "c"}
    assert list(net.big("f")) == [b"b", b"a"] and (C, "f") not in net.asked
    net.say |= {(A, "f"): HANGS, (B, "f"): HANGS}                # both fail: the next try starts with the third
    assert next(net.big("f")) == b"c"
    net.say[(C, "f")] = 404
    with pytest.raises(NoAnswer):
        next(net.big("f"))
    net.standing = {f"10.0.0.{i}": GOOD for i in (1, 4, 7, 8)}   # .1, .4 and .7 behave alike
    net.say.clear()
    net.asked.clear()
    with pytest.raises(NoAnswer):
        next(net.big("f"))
    assert {s for s, _ in net.asked} == {"10.0.0.1", "10.0.0.8"}


def test_the_other_sites_get_a_few_tries(net, monkeypatch):
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    answers = iter([HANGS, 502, "980300"])
    net.say[("blockstream.info", "blocks/tip/height")] = lambda: next(answers)
    with pytest.raises(NoAnswer):
        net.esplora_height()                                    # this one gets a single try
    assert net.fetch(f"{sources.ESPLORA}/blocks/tip/height") == b"980300"


def test_core_is_quoted_once_its_site_knows_the_block(net, monkeypatch):
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    heights = iter(["980299", "980299", "980300"])
    net.say |= {("blockstream.info", "blocks/tip/height"): lambda: next(heights), ("blockstream.info", "fee-estimates"): '{"2": 1.5}'}
    assert net.core_estimates(980_300) == '{"2": 1.5}'
    assert [p for _, p in net.asked] == ["blocks/tip/height"] * 3 + ["fee-estimates"]
    net.say[("blockstream.info", "blocks/tip/height")] = HANGS
    assert net.core_estimates(980_301) == '{"2": 1.5}'          # no height: its quote as it is


def test_a_look_waits_until_the_server_has_worked_the_block_in(net, monkeypatch):
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    heights = iter([980_299, 980_300])
    net.say |= {(A, "v1/difficulty-adjustment"): lambda: json.dumps({"nextRetargetHeight": next(heights) + 100, "remainingBlocks": 100}),
                (A, "v1/fees/mempool-blocks"): "[]", (A, "v1/fees/precise"): "p", (A, "v1/fees/recommended"): "r", (A, "mempool"): "m"}
    assert net.look(A, 980_300) == {"server": A, "processed": 980_300, "mempool_blocks": "[]", "mempool_precise": "p",
                                    "mempool_recommended": "r", "mempool": "m"}


# --- fee figures ----------------------------------------------------------------------------------------------------
COINBASE = {"txid": "c", "fee": 0, "vsize": 200, "value": 0, "rate": 0}
PLAIN = [COINBASE] + [{"txid": str(i), "fee": 150, "vsize": 150, "value": 0, "rate": 1.0} for i in range(50)]


def block(fee_range, txs=51):
    return {"id": "h", "tx_count": txs, "extras": {"feeRange": fee_range}}


def test_fees_are_mempool_spaces_own_if_any_server_has_them(net):
    whole, own = block([0] * 7), block([0.1, 0.15, 0.2, 0.3, 1.0, 5.0, 90.0])
    assert net.fees(own)["fee_source"] == "api" and net.asked == []      # already in hand
    net.say |= {(A, "v1/block/h"): json.dumps(whole), (B, "v1/block/h"): (0.1, json.dumps(own)), (C, "v1/block/h"): HANGS}
    fees = net.fees(whole)
    assert (fees["fee_source"], fees["fee_p10"], fees["fee_p90"], fees["fee_range"]) == ("api", 0.15, 5.0, own["extras"]["feeRange"])
    net.say[(B, "v1/block/h")] = json.dumps(whole)
    assert net.quick_fees({"id": "h"}) is None


def test_a_block_with_one_transaction_beside_the_coinbase_has_trusted_figures(net):
    # 980,099: a pool's own zero-fee transaction filled the block. No chains are possible, so raw = effective.
    net.say[(A, "v1/block/h/summary")] = json.dumps([COINBASE, {"txid": "t", "fee": 0, "vsize": 997_000, "value": 0, "rate": 0}])
    assert net.fees(block([0] * 7, txs=2))["fee_source"] == "summary-effective"


def test_a_summary_without_effective_rates_stays_raw_when_chains_are_possible(net):
    net.say[(A, "v1/block/h/summary")] = json.dumps(PLAIN)
    fees = net.fees(block([0] * 7))
    assert fees["fee_source"] == "summary-raw" and "rebuilt" not in fees


def test_the_second_servers_summary_is_read_if_the_first_is_raw(net):
    net.say |= {(A, "v1/block/h/summary"): json.dumps(PLAIN),
                (B, "v1/block/h/summary"): (0.1, json.dumps([{**t, "rate": 1.5 * t["rate"]} for t in PLAIN]))}
    fees = net.fees(block([0] * 7), rebuild=True)
    assert (fees["fee_source"], fees["fee_p10"]) == ("summary-effective", 1.5) and "rebuild_error" not in fees


def test_a_raw_block_is_rebuilt_for_the_models_if_it_can_be(net, monkeypatch):
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    net.say[(A, "v1/block/h/summary")] = json.dumps(PLAIN)
    fees = net.fees(block([0] * 7), rebuild=True)
    assert fees["fee_source"] == "summary-raw" and "rebuild_error" in fees         # no raw block to be had
    net.say[(B, "block/h/raw")] = "raw block"
    monkeypatch.setattr(sources, "effective_summary", lambda txs, raw: [{**t, "rate": 2 * t["rate"]} for t in txs if raw == b"raw block"])
    fees = net.fees(block([0] * 7), rebuild=True)
    assert fees["fee_p10"] == 1.0 and fees["rebuilt"]["fee_p10"] == 2.0


def test_johoes_newest_rows(net):
    net.say[("johoe.jochen-hoenicke.de", "/queue/2/2h.js")] = "call([\n[1,[1],[2],[3]],\n[1,[4],[5],[6]],\n])"
    assert json.loads(net.johoe_latest(rows=1)) == [[1, [4], [5], [6]]]
    assert len(json.loads(net.johoe_latest(rows=10))) == 2
