"""A wider training table for the rolling-week experiments (docs/training-log.md).

    uv run python -m model_a.wide          # build data/processed/model_a_wide.parquet

From your own code:

    from model_a.wide import load_wide, EXTRA_NAMES
    df = load_wide()                       # every 2026 row before the sealed test, both eras
    df = load_wide(unseal=True)            # also the sealed test rows: once, at the end

Differences from model_a/dataset.py:

* No split boundaries and no gaps: one row per block with complete inputs, so
  the rolling-week folds (model_a/walkforward.py) can cut anywhere. Each fold
  purges the training rows whose labels reach into its week.
* The 22 inputs of core.features plus EXTRA_NAMES: longer block windows (how
  often recent blocks were cheap, the cheap camp's level, streaks), how much
  is queued at several feerates, and how fast new transactions arrive.
* The sealed tests (15 November 2026 onward, and December 2023) are dropped by load_wide unless
  unseal=True. Dev rows whose labels reach a block at or after the seal get
  NaN labels for that horizon, so no dev label leaks a test block.

Every extra input reads only blocks at or below the tip and snapshots at or
before the decision snapshot (core.mempool.decision_snapshots).
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
from pathlib import Path

import numpy as np
import pandas as pd

from core.features import FEATURE_NAMES, WINDOW, History, MissingInput, build_features
from core.mempool import BLOCK_VSIZE, FEE_BUCKETS, fee_at_depth
from core.threshold import SUB_1_ERA_START_HEIGHT, relay_floor
from model_a.dataset import ERAS, PROCESSED, load_history

OUT = PROCESSED / "model_a_wide.parquet"
SEAL = int(dt.datetime(2026, 11, 15, tzinfo=dt.UTC).timestamp())
SEALS = {"2026": SEAL, "2023": int(dt.datetime(2023, 12, 1, tzinfo=dt.UTC).timestamp())}   # each era's test split
# Label horizons: 1 and 6 from the 14 Dec run, 2 and 3 for the duels with Bitcoin Core and
# mempool.space (docs/beat-mempool-core-log.md), 24 as before.
HORIZONS = (1, 2, 3, 6, 24)
CHEAP = 0.3                     # a block under this many sat/vB is in the cheap camp
MID_TOP = 0.95                  # 0.3-0.95 is the middle band that vanished on 18 October 2026
PENDING_LEVELS = (0.1, 0.2, 0.5, 1, 1.2, 1.4, 1.7, 2, 3, 5, 10, 20, 50)
INFLOW_MIN = (30, 60, 180)
LONG = (36, 144, 432)

EXTRA_NAMES = [
    *[f"cheap_share_{n}" for n in (12, *LONG)],
    *[f"mid_share_{n}" for n in LONG],
    "log_cheap_level_p50_144", "log_cheap_level_p90_144",
    "log_prem_level_p50_36", "log_prem_level_p90_36",
    "tip_cheap", "streak_same_camp", "log_min_since_cheap",
    "log_q10_36_rel", "log_q50_36_rel", "log_q90_36_rel", "log_max_12_rel", "log_min_12_rel",
    *[f"log_pending_{lv}" for lv in PENDING_LEVELS],
    *[f"log_inflow_1plus_{m}" for m in INFLOW_MIN],
    *[f"log_inflow_all_{m}" for m in INFLOW_MIN],
    "tip_log_thr_abs",
    *[f"log_proj_fee_{w}m_abs" for w in (5, 10, 20)],
    "log_inflow_2plus_60", "log_inflow_5plus_60",
]
WAITS = (5, 10, 20)
REGIME_NAMES = ["cheap_share_144", "cheap_share_432", "mid_share_144", "mid_share_432"]
QUEUE_NAMES = [*[f"log_proj_fee_{w}m_abs" for w in WAITS], "log_inflow_2plus_60", "log_inflow_5plus_60"]


def _cum_at_or_above(vb: np.ndarray) -> np.ndarray:
    """vsize at or above each bucket edge, for every snapshot: (snapshots, buckets)."""
    return np.cumsum(vb[:, ::-1], axis=1)[:, ::-1]


def _inflow(taken_at: np.ndarray, series: np.ndarray) -> np.ndarray:
    """Running total of positive minute-to-minute increases: gross arrivals, ignoring the falls blocks cause."""
    d = np.diff(series.astype(float), prepend=series[0])
    step = np.diff(taken_at, prepend=taken_at[0])
    d[(d < 0) | (step > 300)] = 0.0          # blocks, purges and feed gaps add nothing
    return np.cumsum(d)


def snapshot_inputs(h: History, i: int, s: int, cum: np.ndarray, in_1plus: np.ndarray, in_all: np.ndarray) -> dict:
    """The queue inputs for tip index i from decision snapshot s: what is pending at each level once the
    tip's vbytes are gone, and the arrival rates over the INFLOW_MIN minutes up to the snapshot.
    The same function serves training (whole history) and live (johoe's 2-hour feed)."""
    b = h.blocks
    row = {}
    tip_vsize = 0.0 if b["tx_count"][i] <= 1 else b["weight"][i] / 4
    for lv in PENDING_LEVELS:
        row[f"log_pending_{lv}"] = math.log1p(max(0.0, cum[s, FEE_BUCKETS.index(lv)] - tip_vsize) / BLOCK_VSIZE)
    t_s = h.taken_at[s]
    for m in INFLOW_MIN:
        k = int(np.searchsorted(h.taken_at, t_s - m * 60, side="left"))
        if h.taken_at[k] > t_s - m * 60 + 300:         # the feed does not reach back m minutes
            row[f"log_inflow_1plus_{m}"] = row[f"log_inflow_all_{m}"] = np.nan
            continue
        span = max((t_s - h.taken_at[k]) / 60, 1.0)
        row[f"log_inflow_1plus_{m}"] = math.log1p((in_1plus[s] - in_1plus[k]) / span / 1000)   # kvB per minute
        row[f"log_inflow_all_{m}"] = math.log1p((in_all[s] - in_all[k]) / span / 1000)
    row["snapshot_lag_min"] = (int(b["timestamp"][i]) - t_s) / 60

    # Arrivals per feerate bucket over the last hour, then the queue projected WAITS minutes ahead:
    # where would the next block's 1 MvB cutoff sit if the bus came then?
    lo = int(np.searchsorted(h.taken_at, t_s - 3600, side="left"))
    seg = h.vsize_by_bucket[lo:s + 1].astype(float)
    inc = np.clip(np.diff(seg, axis=0), 0, None)
    inc[np.diff(h.taken_at[lo:s + 1]) > 300] = 0.0
    rate = inc.sum(axis=0) / max((t_s - h.taken_at[lo]) / 60, 1.0)          # vB per minute per bucket
    vb = h.vsize_by_bucket[s].astype(float)
    floor = relay_floor(int(b["height"][i]))
    for wait in WAITS:
        fee = fee_at_depth(vb + wait * rate, tip_vsize + BLOCK_VSIZE, floor)
        row[f"log_proj_fee_{wait}m_abs"] = math.log(fee)
    for lv in (2, 5):
        row[f"log_inflow_{lv}plus_60"] = math.log1p(rate[FEE_BUCKETS.index(lv):].sum() / 1000)
    return row


def queue_series(h: History) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-snapshot running totals the queue inputs need: cumulative vsize by level, 1+ and total arrivals."""
    cum = _cum_at_or_above(h.vsize_by_bucket)
    return cum, _inflow(h.taken_at, cum[:, FEE_BUCKETS.index(1)]), _inflow(h.taken_at, h.total_vsize)


def live_inputs(h: History, tip_height: int) -> dict:
    """The 22 core inputs plus the queue inputs and physics for one tip, from a live History (core.features).
    Inputs that need more than the live feed holds (180-minute windows, long block windows) are left out."""
    x = build_features(h, tip_height)
    i = h.index(tip_height)
    s = h.snapshot_index(tip_height)
    cum, in_1plus, in_all = queue_series(h)
    row = {"height": tip_height, **dict(zip(FEATURE_NAMES, x.tolist())), **snapshot_inputs(h, i, s, cum, in_1plus, in_all)}
    return add_physics(pd.DataFrame([row])).iloc[0].to_dict()


def build_era(name: str) -> pd.DataFrame:
    era = ERAS[name]
    h = load_history(era.start_height, era.end_height)
    b = h.blocks
    cum, in_1plus, in_all = queue_series(h)
    thr_all = b["threshold"]
    rows = []
    for i, height in enumerate(b["height"]):
        height = int(height)
        if height < era.start_height:
            continue
        try:
            x = build_features(h, height)
        except MissingInput:
            continue
        s = h.snapshot_index(height)
        ts = int(b["timestamp"][i])
        row = {"height": height, "timestamp": ts, "era": name}
        row.update(zip(FEATURE_NAMES, x.tolist()))

        lo = max(0, i - max(LONG) + 1)
        # Untrusted (whole-number) blocks are left out of the long windows, as training never trusts them.
        hist = np.where(b["clean"][lo:i + 1], thr_all[lo:i + 1], np.nan)
        hist_ts = b["timestamp"][lo:i + 1]
        fin = np.isfinite(hist)
        last = math.exp(x[0])
        for n in (12, *LONG):
            w = hist[-n:]
            w = w[np.isfinite(w)]
            row[f"cheap_share_{n}"] = float(np.mean(w < CHEAP)) if len(w) else np.nan
            if n in LONG:
                row[f"mid_share_{n}"] = float(np.mean((w >= CHEAP) & (w < MID_TOP))) if len(w) else np.nan
        w144 = hist[-144:]
        cheap144 = w144[np.isfinite(w144) & (w144 < CHEAP)]
        row["log_cheap_level_p50_144"] = math.log(np.quantile(cheap144, 0.5)) if len(cheap144) >= 3 else np.nan
        row["log_cheap_level_p90_144"] = math.log(np.quantile(cheap144, 0.9)) if len(cheap144) >= 3 else np.nan
        w36 = hist[-36:]
        w36f = w36[np.isfinite(w36)]
        prem36 = w36f[w36f >= CHEAP]
        row["log_prem_level_p50_36"] = math.log(np.quantile(prem36, 0.5)) if len(prem36) >= 2 else np.nan
        row["log_prem_level_p90_36"] = math.log(np.quantile(prem36, 0.9)) if len(prem36) >= 2 else np.nan
        tip_cheap = last < CHEAP
        row["tip_cheap"] = float(tip_cheap)
        camps = (hist[fin] < CHEAP)[::-1]
        streak = int(np.argmax(camps != tip_cheap)) if (camps != tip_cheap).any() else len(camps)
        row["streak_same_camp"] = float(streak)
        cheap_pos = np.flatnonzero(fin & (hist < CHEAP))
        if len(cheap_pos):
            mins = (ts - int(hist_ts[cheap_pos[-1]])) / 60
            row["log_min_since_cheap"] = math.log1p(min(max(mins, 0.0), 10_000.0))
        else:
            row["log_min_since_cheap"] = math.log1p(10_000.0)
        lw = np.log(w36f) - x[0]
        row["log_q10_36_rel"], row["log_q50_36_rel"], row["log_q90_36_rel"] = np.quantile(lw, [0.1, 0.5, 0.9]).tolist()
        w12 = hist[-12:]
        w12 = np.log(w12[np.isfinite(w12)]) - x[0]
        row["log_max_12_rel"], row["log_min_12_rel"] = float(w12.max()), float(w12.min())

        row.update(snapshot_inputs(h, i, s, cum, in_1plus, in_all))
        row["tip_log_thr_abs"] = x[0]

        for k in HORIZONS:
            j = i + k
            ok = j < len(b["height"]) and b["height"][j] == height + k and b["clean"][i + 1:j + 1].all()
            if ok:
                low = float(np.min(thr_all[i + 1:j + 1]))
                row[f"thr_next{k}"] = low
                # Header times are not in height order, so the label counts as known at the latest
                # header time from the tip to N+k (found by review, docs/training-log.md section 7).
                row[f"label_ts{k}"] = int(b["timestamp"][i:j + 1].max())
            else:
                row[f"thr_next{k}"] = np.nan
                row[f"label_ts{k}"] = -1
        thr = thr_all[i - WINDOW + 1:i + 1]
        recent = thr[np.isfinite(thr)][-6:]
        row["thr_last"] = float(recent[-1])
        row["avg6"] = float(recent.mean())
        row["min6"] = float(recent.min())
        row["med6"] = float(np.median(recent))
        rows.append(row)
    return pd.DataFrame(rows)


CHEAP_ROOM = 0.85     # MvB: a block mined while less than this much pays 1 sat/vB or more comes out cheap
PHYSICS_NAMES = [*[f"log_fill_min_{m}" for m in INFLOW_MIN], *[f"p_cheap_phys_{m}" for m in INFLOW_MIN],
                 "p_cheap_within6_sim", "p_cheap_within24_sim"]


def add_physics(df: pd.DataFrame, draws: int = 256, seed: int = 0) -> pd.DataFrame:
    """Queue physics, from inputs the row already has (so no new information, only a better shape for it).

    In the dev weeks a block came out cheap 88-95% of the time when less than 0.75 MvB paying 1 sat/vB
    or more was queued as it was mined, and almost never above 0.9 MvB (docs/training-log.md). So the next
    bus is cheap if the 1+ queue left after the tip, plus what arrives before the bus, stays under
    CHEAP_ROOM. Buses come after an exponential wait (mean 10 minutes), which gives:

    * log_fill_min_m: minutes until the 1+ queue fills CHEAP_ROOM at the last m minutes' arrival rate
    * p_cheap_phys_m: chance the next bus comes before then, 1 - exp(-fill / 10)
    * p_cheap_withinK_sim: a small simulation of the next K buses (each expensive bus takes 1 MvB of
      the 1+ queue away): the chance at least one of them is cheap.

    Before the sub-1 sat/vB era (2023) nothing could be cheap, so these are 0 there.
    """
    df = df.copy()
    sub1 = (df["height"] >= SUB_1_ERA_START_HEIGHT).to_numpy()
    p0 = np.expm1(df["log_pending_1"].to_numpy())
    for m in INFLOW_MIN:
        r = np.expm1(df[f"log_inflow_1plus_{m}"].to_numpy()) / 1000          # MvB per minute
        fill = np.clip((CHEAP_ROOM - p0) / np.maximum(r, 1e-4), 0, 600)
        df[f"log_fill_min_{m}"] = np.where(sub1, np.log1p(fill), 0.0)
        df[f"p_cheap_phys_{m}"] = np.where(sub1 & (p0 < CHEAP_ROOM), 1 - np.exp(-fill / 10), 0.0)
    r = np.expm1(df["log_inflow_1plus_60"].to_numpy()) / 1000
    rng = np.random.default_rng(seed)
    elapsed = np.cumsum(rng.exponential(10.0, size=(draws, 24)), axis=1)    # the same bus timings for every row
    for k in (6, 24):
        out = np.empty(len(df))
        for lo in range(0, len(df), 4000):
            p, rr = p0[lo:lo + 4000, None, None], r[lo:lo + 4000, None, None]
            queued = p + rr * elapsed[None, :, :k] - np.arange(k)[None, None, :]
            out[lo:lo + 4000] = (queued < CHEAP_ROOM).any(axis=2).mean(axis=1)
        df[f"p_cheap_within{k}_sim"] = np.where(sub1, out, 0.0)
    return df


def load_wide(unseal: bool = False, path: Path = OUT) -> pd.DataFrame:
    """All rows of both eras, with the physics inputs. Without unseal, rows from each era's sealed test
    are dropped and dev labels that would read a sealed block become NaN."""
    df = add_physics(pd.read_parquet(path))
    if unseal:
        return df.reset_index(drop=True)
    seal = df["era"].map(SEALS)
    df = df[df["timestamp"] < seal].copy()
    for k in HORIZONS:
        bad = df[f"label_ts{k}"] >= df["era"].map(SEALS)
        df.loc[bad, f"thr_next{k}"] = np.nan
        df.loc[bad, f"label_ts{k}"] = -1
    return df.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    parts = []
    for name in ERAS:
        df = build_era(name)
        print(f"era {name}: {len(df)} rows, heights {df.height.min()}-{df.height.max()}")
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    df.to_parquet(tmp, compression="zstd")
    tmp.replace(args.out)
    print(f"{args.out.name}: {len(df)} rows, {len(df.columns)} columns")


if __name__ == "__main__":
    main()
