"""The rolling-week scoreboard's scoring rules, on small made-up weeks (no data needed)."""
import numpy as np
import pandas as pd

from model_a.walkforward import DAY, Bids, folds, honest_bids, tune


def test_margin_knob_is_the_smallest_that_reaches_the_target():
    base = np.array([1.0, 1.0, 1.0, 1.0])
    thr = np.array([0.5, 1.1, 1.2, 2.0])
    m = tune(Bids("margin", base=base), thr, 0.75)
    assert np.isclose(m, 1.2)
    assert (base * m >= thr).mean() >= 0.75
    assert (base * m * 0.999 >= thr).mean() < 0.75


def test_empty_next_blocks_are_misses_for_every_knob():
    thr = np.array([0.5, np.inf, np.inf, np.inf])
    assert not np.isfinite(tune(Bids("margin", base=np.ones(4)), thr, 0.5))


def test_curve_rows_buy_the_cheap_bid_where_it_is_most_likely_on_time():
    # Every row can bid 0.1 or 1.0; the chance that 0.1 is on time differs by row.
    B = np.tile([0.1, 1.0], (4, 1))
    F = np.array([[0.9, 1.0], [0.6, 1.0], [0.3, 1.0], [0.1, 1.0]])
    b = Bids("curve", B=B, F=F)
    assert list(b.at(1.0)) == [0.1, 0.1, 0.1, 0.1]            # being on time is worth little: all cheap
    assert list(b.at(2.0)) == [0.1, 0.1, 1.0, 1.0]            # rows 3, 4: 0.7+ extra chance x 2 > 0.9 extra sat/vB
    assert list(b.at(5.0)) == [0.1, 1.0, 1.0, 1.0]            # only the 90% row still bids cheap
    assert list(b.at(100.0)) == [1.0, 1.0, 1.0, 1.0]


def test_curve_knob_reaches_the_target():
    B = np.tile([0.1, 1.0], (4, 1))
    F = np.array([[0.9, 1.0], [0.6, 1.0], [0.3, 1.0], [0.1, 1.0]])
    thr = np.array([0.1, 0.5, 0.5, 0.5])                       # only row 1's next block is cheap
    lam = tune(Bids("curve", B=B, F=F), thr, 0.75)
    assert (Bids("curve", B=B, F=F).at(lam) >= thr).mean() >= 0.75


def test_honest_knob_reads_only_outcomes_known_before_the_day():
    # Day 0: margin 1.0 is enough. Day 1: the next blocks jump to 3x. The day-1 knob must not see that.
    n = 200
    ts = np.concatenate([np.full(n, 0), np.full(n, DAY)]) + 60
    label_ts = ts + 600
    thr = np.concatenate([np.full(n, 1.0), np.full(n, 3.0)])
    bids = Bids("margin", base=np.ones(2 * n))
    out = honest_bids(bids, ts, label_ts, thr, 0.76, lookback_days=3)
    assert np.isnan(out[:n]).all()                             # no history before day 0
    assert np.allclose(out[n:], 1.0)                           # day 1 uses day 0's knob, not its own outcomes


def test_folds_never_train_on_labels_from_the_week_being_scored():
    start = 1_789_430_400                                      # 2026-09-15
    ts = start + np.arange(0, 70 * DAY, 600)
    df = pd.DataFrame({"era": "2026", "timestamp": ts, "label_ts1": ts + 600, "thr_next1": 1.0})
    for _, train, test in folds(df, 1, eras=("2026",)):
        assert train.label_ts1.max() < test.timestamp.min()
