"""Model A's feature builder, and the leakage rule: nothing from after the tip arrived."""

import math

import numpy as np
import pytest

from core.features import FEATURE_NAMES, WINDOW, History, MissingInput, build_features
from core.mempool import FEE_BUCKETS
from model_a.dataset import labels

V = 998_000
T0 = 1_790_000_000
H0 = 960_000


def synthetic(n=40, seed=0):
    """A chain with known arrival times and a mempool that falls by 90% of each block at arrival.

    Some headers are stamped up to 8 minutes ahead of the arrival, one block's
    fall is only 30% of its size and two blocks arrive in the same minute.
    """
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(600, n)
    gaps[20] = 25                                     # blocks 19 and 20 arrive in the same minute
    arrival = T0 + 3600 + np.cumsum(gaps) + 7         # off the snapshot grid
    offset = np.where(rng.random(n) < 0.25, rng.uniform(60, 480, n), -rng.uniform(10, 90, n))
    header = np.round(arrival + offset).astype(np.int64)
    removed = np.full(n, 0.9 * V)
    removed[12] = 0.3 * V
    thr = np.exp(rng.normal(0, 1, n))
    thr[7] = math.inf                                 # an empty block
    weight = np.full(n, 3_993_000)
    weight[7] = 1_000
    blocks = {
        "height": np.arange(H0, H0 + n), "timestamp": header, "weight": weight,
        "tx_count": np.where(np.isfinite(thr), 3000, 1),
        "fee_p50": np.where(np.isfinite(thr), thr * 2, 0.0), "fee_p90": np.where(np.isfinite(thr), thr * 5, 0.0),
        "threshold": thr, "clean": np.ones(n, bool),
    }
    t = np.arange(T0, int(arrival[-1]) + 3600, 60)
    total = 30_000_000 + 50_000 * (t - T0) / 60
    for a, r, w in zip(arrival, removed, weight):
        total -= min(r, w / 4) * (t > a)
    shape = np.zeros(len(FEE_BUCKETS))
    for edge, share in ((0.1, 0.5), (0.5, 0.2), (1, 0.15), (2, 0.1), (10, 0.05)):
        shape[FEE_BUCKETS.index(edge)] = share
    vb = np.outer(total, shape)
    return History(blocks, t, total, vb), arrival


def tips(h):
    out = []
    for height in h.blocks["height"]:
        try:
            out.append((int(height), build_features(h, int(height))))
        except MissingInput:
            pass
    return out


def test_vector_shape_and_values():
    h, _ = synthetic()
    built = tips(h)
    assert len(built) >= 25
    for _, x in built:
        assert x.shape == (len(FEATURE_NAMES),)
        assert np.isfinite(x).all()


def test_every_snapshot_used_was_taken_before_the_tip_arrived():
    for seed in range(20):
        h, arrival = synthetic(seed=seed)
        for i in range(len(arrival)):
            s = h.snapshots[i]
            if s is not None:
                assert h.taken_at[s] < arrival[i], (seed, i)


def test_later_blocks_do_not_change_the_features():
    h, _ = synthetic()
    before = dict(tips(h))
    rng = np.random.default_rng(1)
    for cut in (20, 30):
        b = {k: v.copy() for k, v in h.blocks.items()}
        later = slice(cut + 1, None)
        b["threshold"][later] = np.exp(rng.normal(3, 1, len(b["threshold"][later])))
        b["fee_p50"][later] *= 7
        b["weight"][later] = 2_000_000
        b["timestamp"][later] += 999
        changed = History(b, h.taken_at, h.total_vsize, h.vsize_by_bucket)
        for height, x in tips(changed):
            if height <= H0 + cut:
                assert np.array_equal(x, before[height]), height


def test_only_the_chosen_snapshots_contents_are_read():
    h, _ = synthetic()
    built = tips(h)
    rng = np.random.default_rng(2)
    for height, x in built[::5]:
        s = h.snapshot_index(height)
        vb = rng.permutation(h.vsize_by_bucket, axis=1)   # same totals, scrambled contents
        vb[s] = h.vsize_by_bucket[s]
        scrambled = History(h.blocks, h.taken_at, h.total_vsize, vb)
        assert np.array_equal(build_features(scrambled, height), x)


def test_untrusted_fee_figures_among_the_inputs_are_refused():
    h, _ = synthetic()
    height = H0 + 25
    x = build_features(h, height)
    h.blocks["clean"][25 - WINDOW + 1] = False      # oldest block of the window: not an input, so no effect
    assert np.array_equal(build_features(h, height), x)
    h.blocks["clean"][25 - 2] = False               # one of the last six thresholds
    with pytest.raises(MissingInput):
        build_features(h, height)
    h.blocks["clean"][25 - 2] = True
    h.blocks["clean"][25] = False                   # the tip
    with pytest.raises(MissingInput):
        build_features(h, height)


def test_a_live_history_refuses_snapshots_from_after_the_decision():
    h, arrival = synthetic()
    with pytest.raises(ValueError):
        History(h.blocks, h.taken_at, h.total_vsize, h.vsize_by_bucket, now=float(h.taken_at[-1] - 1))


def test_live_tip_uses_the_newest_row_before_it_was_seen():
    h, arrival = synthetic()
    n = 30
    now = float(arrival[n - 1] + 5)
    keep = h.taken_at <= now
    blocks = {k: v[:n] for k, v in h.blocks.items()}
    live = History(blocks, h.taken_at[keep], h.total_vsize[keep], h.vsize_by_bucket[keep], now=now)
    s = live.snapshot_index(H0 + n - 1)
    assert live.taken_at[s] < arrival[n - 1]
    assert live.taken_at[s] >= min(arrival[n - 1], blocks["timestamp"][-1]) - 60


def test_labels_are_the_lowest_threshold_after_the_tip():
    h, _ = synthetic()
    thr = h.blocks["threshold"]
    i = 20
    lab = labels(h, i)
    assert lab["y1"] == math.log(thr[21])
    assert lab["y6"] == math.log(thr[21:27].min())
    assert math.isnan(lab["y24"])                     # runs past the end of the chain
    j = 6                                             # the next block is the empty one
    assert labels(h, j)["y1"] == math.inf
    h.blocks["clean"][21 + 3] = False
    assert math.isnan(labels(h, i)["y6"]) and not math.isnan(labels(h, i)["y1"])
