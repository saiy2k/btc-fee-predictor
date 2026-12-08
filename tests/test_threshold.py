import math

from core.threshold import plan_threshold, threshold

FULL, SMALL_TEMPLATE, PARTLY = 3_993_000, 3_984_216, 1_200_000
OLD, NEW = 840_000, 979_000   # before and after miners began taking under 1 sat/vB


def test_full_block_uses_p10():
    assert threshold(OLD, FULL, 3000, fee_p10=111.2) == 111.2
    assert threshold(NEW, FULL, 3600, fee_p10=0.138) == 0.138


def test_empty_block_confirms_nothing():
    assert threshold(OLD, 816, 1, fee_p10=0.0) == math.inf
    assert plan_threshold(OLD, 816, fee_p10=0.0) == 1.0     # the original rule let everything in


def test_pool_with_a_smaller_template_is_still_full():
    # Block 823,129: 3,984,216 weight units, lowest feerate 92, p10 95.
    assert threshold(OLD, SMALL_TEMPLATE, 2565, fee_p10=95.0) == 95.0
    assert plan_threshold(OLD, SMALL_TEMPLATE, fee_p10=95.0) == 1.0   # the original rule priced it at the floor


def test_not_full_before_sub_1_era_is_one_sat():
    assert threshold(OLD, PARTLY, 900, fee_p10=5.0) == 1.0
    assert threshold(OLD, PARTLY, 900, fee_p10=1.0) == 1.0


def test_not_full_block_from_a_miner_refusing_sub_1():
    # Tens of vMB were waiting at 0.1-0.2 sat/vB and this block took none of it.
    assert threshold(NEW, PARTLY, 307, fee_p10=1.0) == 1.0
    assert plan_threshold(NEW, PARTLY, fee_p10=1.0) == 0.1


def test_not_full_block_that_did_take_sub_1():
    assert threshold(NEW, PARTLY, 900, fee_p10=0.14) == 0.14


def test_never_below_relay_floor():
    assert threshold(NEW, PARTLY, 900, fee_p10=0.0) == 0.1    # whole-number data reports 0
    assert threshold(NEW, FULL, 3600, fee_p10=0.0) == 0.1
    assert threshold(OLD, FULL, 3000, fee_p10=0.0) == 1.0
