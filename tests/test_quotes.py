"""The quote recorder (live/quotes.py), and how the page's board reads its record (web/tools/board.py)."""

import importlib.util
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from live import quotes

spec = importlib.util.spec_from_file_location("board", Path(__file__).resolve().parents[1] / "web" / "tools" / "board.py")
board = importlib.util.module_from_spec(spec)
spec.loader.exec_module(board)

POOL = ThreadPoolExecutor(3)
VALUE = {sid: value for _, sid, _, _, value in board.RECORDED}


@pytest.fixture
def con(tmp_path):
    return quotes.connect(tmp_path / "quotes.sqlite")


def bid_log(blocks):
    con = sqlite3.connect(":memory:")
    con.execute("create table blocks (height integer primary key, hash text, first_seen real, timestamp integer)")
    con.executemany("insert into blocks values (?,?,?,?)", [(h, tip_hash, seen, 0) for h, tip_hash, seen in blocks])
    return con


def put(con, height, tip_hash, answered, answer, service="strike"):
    con.execute("insert into quotes values (?,?,?,?,?,?,?)",
                (height, tip_hash, service, answered - 1, answered, None if answer is None else json.dumps(answer), None))


def strike(sat_per_vb):
    return {"fee_by_block_target": {"1": sat_per_vb * 1000}}


def test_every_service_is_asked_once_per_block(con):
    asked = []
    def fetch(url):
        asked.append(url)
        return '{"a": 1}'
    block = (100, "h100", time.time() - 12)
    assert quotes.record(con, block, POOL, fetch) and not quotes.record(con, block, POOL, fetch)
    assert sorted(asked) == sorted(quotes.SERVICES.values())
    assert con.execute("select count(*) from quotes where raw = '{\"a\": 1}' and error is null").fetchone()[0] == 3


def test_one_service_down_does_not_lose_the_others(con):
    def fetch(url):
        if "strike" in url:
            raise TimeoutError("slow")
        return "{}"
    assert quotes.record(con, (100, "h100", time.time()), POOL, fetch)
    assert dict(con.execute("select service, raw is null and error like '%slow%' from quotes")) == {"strike": 1, "augur": 0, "bitcoiner": 0}


def test_an_old_block_is_never_filled_in_afterwards(con):
    assert not quotes.record(con, (100, "h100", time.time() - quotes.TOO_OLD - 1), POOL, lambda url: pytest.fail("asked"))


def test_the_services_answers_are_read_in_sat_per_vb():
    assert VALUE["strike"]({"fee_by_block_target": {"1": 3468}}) == 3.468
    assert VALUE["augur"]({"estimates": {"3": {"probabilities": {"0.80": {"fee_rate": 2.0146}}}}}) == 2.0146
    assert VALUE["bitcoiner"]({"estimates": {"30": {"sat_per_vbyte": 3.0}}}) == 3.0


def test_late_replaced_and_unusable_answers_are_left_out(con):
    log = bid_log([(100, "h100", 1000), (101, "h101", 1600), (102, "new", 2200), (103, "h103", 2800), (104, "h104", None), (105, "h105", 4000)])
    put(con, 100, "h100", 1015, strike(3))
    put(con, 101, "h101", 2205, strike(3))      # block 102 was already out
    put(con, 102, "old", 2215, strike(3))       # its block was replaced
    put(con, 103, "h103", 2815, strike(3))      # nobody saw when block 104 came
    put(con, 104, "h104", 3000, {"error": "x"})
    put(con, 105, "h105", 4015, strike(2))      # the newest block: nothing after it yet
    assert board.recorded(log, con, "strike", VALUE["strike"]) == {100: 3.0, 105: 2.0}
    assert board.recorded(log, None, "strike", VALUE["strike"]) == {}


def test_the_board_waits_a_little_for_the_recorder(con, monkeypatch):
    log = bid_log([(100, "h100", 1000)])
    monkeypatch.setattr(board, "latest", lambda _: 100)
    assert board.ready(log, con, 1015) is None
    assert board.ready(log, None, 1015) == 100          # no recorder at all
    assert board.ready(log, con, 1050) == 100           # it had its time
    put(con, 100, "h100", 1016, strike(3))
    assert board.ready(log, con, 1017) == 100
