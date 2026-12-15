from live.retrain_loop import RETRY, next_slot, run_slot

SLOT = 1_797_294_000.0   # 15 Dec 2026 00:20 UTC, a 6-hour slot


class FakeClock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


def test_next_slot_is_twenty_past_every_six_hours():
    assert next_slot(6, SLOT - 1) == SLOT
    assert next_slot(6, SLOT) == SLOT + 6 * 3600   # a slot that has just started is not the next one


def test_a_good_run_is_tried_once():
    clock = FakeClock(SLOT)
    assert run_slot(6, run=lambda: True, clock=clock, sleep=clock.sleep) == 1
    assert clock.t == SLOT


def test_a_failed_run_is_tried_again_until_it_works():
    clock = FakeClock(SLOT)
    results = iter([False, False, True])
    assert run_slot(6, run=lambda: next(results), clock=clock, sleep=clock.sleep) == 3
    assert clock.t == SLOT + 2 * RETRY


def test_retries_stop_before_the_next_slot():
    clock = FakeClock(SLOT)
    tries = run_slot(6, run=lambda: False, clock=clock, sleep=clock.sleep)
    assert tries == 24                       # every 15 minutes, 00:20 to 06:05
    assert clock.t == SLOT + 23 * RETRY      # the last try starts 15 minutes before the next slot
    assert clock.t + RETRY <= next_slot(6, SLOT)
