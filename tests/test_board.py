"""The fee page's publisher: when it says the page is up to date, and what it does when something stops."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("board", Path(__file__).resolve().parents[1] / "web" / "tools" / "board.py")
board = importlib.util.module_from_spec(spec)
spec.loader.exec_module(board)

T = 1_000_000


class Setup:
    """A collector on block 100, first seen at T, and a chain and a Firestore that can be changed."""

    def __init__(self, seen=T):
        self.tip, self.seen, self.chain, self.up = 100, seen, 100, True
        self.sent, self.asked = [], 0
        self.watch = board.Watch(lambda: self.tip, self.build, lambda b: None, self.publish, self.height)

    def build(self):
        return {"tip": {"height": self.tip}, "checked_at": self.seen}

    def publish(self, b):
        if self.up:
            self.sent.append((b["tip"]["height"], b["checked_at"]))
        return self.up

    def height(self):
        self.asked += 1
        return self.chain

    def run(self, start, stop):
        for now in range(start, stop, 10):
            self.watch.step(now)


def test_a_new_block_is_published_once():
    s = Setup()
    s.run(T + 15, T + 200)
    assert s.sent == [(100, T)]
    s.tip, s.seen, s.chain = 101, T + 200, 101
    s.run(T + 215, T + 400)
    assert s.sent == [(100, T), (101, T + 200)]


def test_a_slow_block_stays_up_to_date():
    s = Setup()
    s.run(T + 15, T + 7200)
    stamps = [c for _, c in s.sent]
    assert max(b - a for a, b in zip(stamps, stamps[1:])) <= board.CHECK_SECONDS + 10
    assert stamps[-1] > T + 7200 - board.CHECK_SECONDS - 10


def test_a_stopped_collector_goes_out_of_date():
    s = Setup()
    s.chain = 101                      # the chain moved on, our log did not
    s.run(T + 15, T + 7200)
    assert s.sent == [(100, T)]
    assert s.asked <= 7200 / board.RETRY_SECONDS


def test_starting_on_an_old_log_does_not_claim_to_be_current():
    s = Setup(seen=T - 86400)
    s.chain = 250
    s.run(T, T + 600)
    assert s.sent == [(100, T - 86400)]


def test_no_answer_from_the_chain_is_not_a_confirmation():
    s = Setup()
    s.chain = None
    s.run(T + 15, T + 3600)
    assert s.sent == [(100, T)]


def test_a_failed_publish_is_retried():
    s = Setup()
    s.up = False
    s.run(T + 15, T + 100)
    assert s.sent == []
    s.up = True
    s.run(T + 100, T + 200)
    assert s.sent == [(100, T)]
