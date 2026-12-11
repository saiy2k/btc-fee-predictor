"""Model A's table: which era and split each block falls in, and what it may never read."""

from core.features import WINDOW
from model_a.dataset import ERAS, _utc, split_of

# The game's test scenarios (PLAN.md section 12). Model A's rows, inputs and labels must stay out of them.
GAME_TEST_PERIODS = [(825_774, 877_335), (496_932, 507_015), (677_223, 685_718)]


def test_each_era_splits_by_its_own_dates():
    e = ERAS["2023"]
    assert split_of(_utc("2023-02-28"), e) == "before"
    assert split_of(_utc("2023-05-08"), e) == "train"
    assert split_of(_utc("2023-11-15"), e) == "val"
    assert split_of(_utc("2023-12-15"), e) == "test"
    e = ERAS["2026"]
    assert split_of(_utc("2026-05-31"), e) == "before"
    assert split_of(_utc("2026-07-01"), e) == "train"
    assert split_of(_utc("2026-10-20"), e) == "train"     # the two-camp weeks start in training
    assert split_of(_utc("2026-11-05"), e) == "val"
    assert split_of(_utc("2026-12-01"), e) == "test"


def test_no_era_reads_a_game_test_period():
    for era in ERAS.values():
        end = era.end_height if era.end_height is not None else 10**9
        for lo, hi in GAME_TEST_PERIODS:
            assert end < lo or era.start_height - WINDOW > hi, (era, lo, hi)
