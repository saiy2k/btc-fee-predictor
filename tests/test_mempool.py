import numpy as np

from core.mempool import (FEE_BUCKETS, decision_snapshots, fee_at_depth, live_snapshot, match_arrivals,
                          vsize_at_or_above)

V = 998_000          # a full block's vsize
T0 = 1_790_000_000


def buckets(**at):
    """vsize_by_bucket with vbytes placed at the named lower edges, e.g. buckets(f10=500_000)."""
    vb = np.zeros(len(FEE_BUCKETS))
    for k, v in at.items():
        vb[FEE_BUCKETS.index(float(k[1:].replace("_", ".")))] = v
    return vb


def test_fee_at_depth_interpolates_inside_a_bucket():
    vb = buckets(f10=500_000, f2=1_000_000)
    assert fee_at_depth(vb, 250_000, floor=0.1) == 11.0         # half way down [10, 12)
    assert fee_at_depth(vb, 1_000_000, floor=0.1) == 2.25       # half way down [2, 2.5)


def test_fee_at_depth_beyond_the_mempool_is_the_floor():
    vb = buckets(f10=500_000, f0_1=300_000)
    assert fee_at_depth(vb, 2_000_000, floor=0.1) == 0.1
    # 200k of the 300k in [0.1, 0.2) are needed: 0.2 - (2/3) * 0.1
    assert abs(fee_at_depth(vb, 700_000, floor=0.1) - (0.2 - 2 / 3 * 0.1)) < 1e-12


def test_vsize_at_or_above():
    vb = buckets(f10=500_000, f1=200_000, f0_5=300_000)
    assert vsize_at_or_above(vb, 1) == 700_000


def series(arrivals, removed, minutes=120, inflow=50_000, start=T0):
    """A mempool sampled every 60 s, growing by `inflow` a minute, falling by removed[i] at arrivals[i]."""
    t = np.arange(start, start + 60 * minutes, 60)
    total = 30_000_000 + inflow * (t - start) / 60
    for a, r in zip(arrivals, removed):
        total -= r * (t > a)
    return t, total


def first_after(t, a):
    return int(np.searchsorted(t, a, side="right"))


def test_blocks_match_the_fall_after_their_arrival_even_with_headers_stamped_ahead():
    arr = [T0 + 1817, T0 + 2421, T0 + 3333]
    t, total = series(arr, [0.9 * V] * 3)
    headers = [arr[0] - 30, arr[1] + 300, arr[2] - 20]          # the second header is five minutes ahead
    assert match_arrivals(t, total, headers, [V] * 3) == [first_after(t, a) for a in arr]


def test_two_blocks_in_one_minute_share_a_fall():
    arr = [T0 + 1817, T0 + 1850]
    t, total = series(arr, [0.95 * V] * 2)
    m = match_arrivals(t, total, [a - 30 for a in arr], [V, V])
    assert m[0] == m[1] == first_after(t, arr[0])


def test_a_partial_fall_leaves_the_block_unmatched_instead_of_taking_the_next_blocks_fall():
    # Johoe's node had only 30% of the first block's transactions; the next block follows 100 s later.
    arr = [T0 + 1817, T0 + 1917]
    t, total = series(arr, [0.3 * V, 0.9 * V])
    m = match_arrivals(t, total, [a - 30 for a in arr], [V, V])
    assert m[0] is None
    s = decision_snapshots(t, [a - 30 for a in arr], m)
    assert t[s[0]] < arr[0] and t[s[1]] < arr[1]


def test_a_shared_fall_too_small_for_two_blocks_does_not_push_the_second_onto_the_next_fall():
    # Blocks 979,412 and 979,413 (8 December 2026): 40 s apart, one fall of 1.17 MvB,
    # the second header 468 s ahead, and block 979,414 arriving 487 s later.
    arr = [T0 + 1810, T0 + 1850, T0 + 2337]
    t, total = series(arr, [0.6 * V, 0.57 * V, 0.87 * V])
    headers = [arr[0] - 40, arr[1] + 468, arr[2] + 54]
    m = match_arrivals(t, total, headers, [V] * 3)
    assert m[0] == first_after(t, arr[0])
    assert m[1] is None                                           # not the third block's fall
    s = decision_snapshots(t, headers, m)
    assert all(t[s[k]] < arr[k] for k in range(3))


def test_small_blocks_are_not_matched():
    arr = [T0 + 1817]
    t, total = series(arr, [300_000])
    assert match_arrivals(t, total, [arr[0] - 30], [350_000]) == [None]


def test_a_matched_block_never_uses_a_snapshot_after_its_header_time():
    arr = [T0 + 1890]                                             # header 50 s before arrival
    t, total = series(arr, [0.9 * V])
    m = match_arrivals(t, total, [arr[0] - 50], [V])
    assert t[m[0] - 1] > arr[0] - 50                              # the pre-fall row is after the header...
    s = decision_snapshots(t, [arr[0] - 50], m)
    assert t[s[0]] <= arr[0] - 50                                 # ...so the one before it is used


def test_live_snapshot_respects_now():
    t = np.arange(T0, T0 + 600, 60)
    assert live_snapshot(t, T0 + 1000, None, now=T0 + 250) == 4  # rows at +0..+240 exist by then
    assert live_snapshot(t, T0 + 200, None, now=T0 + 250) == 3   # but none after the header time
    assert live_snapshot(t, T0 + 1000, 3, now=T0 + 500) == 2     # nor after the fall
