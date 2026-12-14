"""Rolling-week scoreboard: train on everything before a week, bid through that week, repeat.

    uv run python -m model_a.walkforward            # baselines, next block
    uv run python -m model_a.walkforward --k 6      # baselines, within 6 blocks

From your own code:

    from model_a.walkforward import run, report, margin_bids
    res = run(my_method, horizon=1)          # my_method(train, test, horizon) -> Bids
    report({"mine": res, ...})

The weeks run Sunday to Saturday (UTC). W0 (20-26 September) is only used to
set the knob for W1 in the "honest" column. The development score is the
regime the sealed test and the live board are in: the two-camp weeks W4-W7
(18 October - 14 November). W1-W3 cover the switch into it and are shown too.

Two ways to score each week, both at the same on-time target (76%):

* matched: each contestant's one knob (a margin, or the price it puts on an
  on-time bid) is set inside the week so that exactly 76% of its bids are on
  time; the score is what those bids cost. This compares contestants at equal
  reliability, like the earlier validation tables.
* honest: the knob is the one that would have hit 76% in the previous week,
  as a live bidder would set it. The score is the on-time rate and cost it
  actually gets this week.

A bid is on time if it is at or above the lowest threshold of the next k
blocks (live/scorer.py). Rows whose next k blocks were all empty have an
infinite threshold and are misses for everyone.
"""

from __future__ import annotations

import argparse
import datetime as dt
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from live.scorer import TX_VSIZE
from model_a.wide import load_wide

TARGET = 0.76
DAY = 86400


def _utc(day: str) -> int:
    return int(dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.UTC).timestamp())


WEEKS = [(f"W{i}", _utc(d)) for i, d in enumerate(
    ("2026-09-20", "2026-09-27", "2026-10-04", "2026-10-11", "2026-10-18", "2026-10-25", "2026-11-01", "2026-11-08"))]
DEV = ("W4", "W5", "W6", "W7")
SWITCH = ("W1", "W2", "W3")
# The sealed test, for the one look at the end (load_wide(unseal=True)). W7 runs first so the honest knob
# has its 3 days of history on 15 November; W11 is the partial week up to the end of the sealed data.
TEST_WEEKS = [("W7", _utc("2026-11-08")), ("W8", _utc("2026-11-15")), ("W9", _utc("2026-11-22")),
              ("W10", _utc("2026-11-29")), ("W11", _utc("2026-12-06"))]
TEST = ("W8", "W9", "W10", "W11")
TEST_END = _utc("2026-12-08") + 10 * 3600 + 50 * 60   # last block of the sealed data, 8 December 10:49 UTC


@dataclass
class Bids:
    """One week's bids as a family with one knob.

    kind "margin": bid = base * knob.
    kind "curve":  each row offers candidate bids B[:, j] with estimated on-time chances F[:, j];
                   with knob lam, a row bids the candidate that minimises B - lam * F
                   (the cheapest bid once an on-time bid is worth lam sat/vB).
    """
    kind: str
    base: np.ndarray | None = None
    B: np.ndarray | None = None
    F: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    def at(self, knob: float) -> np.ndarray:
        if self.kind == "margin":
            return self.base * knob
        j = np.argmin(self.B - knob * self.F, axis=1)
        return self.B[np.arange(len(self.B)), j]


def tune(bids: Bids, thr: np.ndarray, target: float = TARGET) -> float:
    """Smallest knob whose bids are on time for at least `target` of the rows."""
    if bids.kind == "margin":
        need = np.sort(thr / bids.base)
        k = int(np.ceil(target * len(need))) - 1
        # one step up, so base * knob cannot round to just under the threshold it was set from
        return float(np.nextafter(need[k], np.inf)) if np.isfinite(need[k]) else float("inf")
    lo, hi = -12.0, 18.0                     # log of the knob
    if (bids.at(np.exp(hi)) >= thr).mean() < target:
        return float(np.exp(hi))
    for _ in range(60):
        mid = (lo + hi) / 2
        if (bids.at(np.exp(mid)) >= thr).mean() >= target:
            hi = mid
        else:
            lo = mid
    return float(np.exp(hi))


def outcome(bid: np.ndarray, thr: np.ndarray) -> dict:
    return {"n": len(bid), "on_time": float((bid >= thr).mean()), "cost": float((bid * TX_VSIZE).mean())}


Method = Callable[[pd.DataFrame, pd.DataFrame, int], Bids]


def folds(df: pd.DataFrame, horizon: int, eras: tuple[str, ...] = ("2026", "2023"), step_days: int = 7,
          weeks: list | None = None, end_ts: int | None = None):
    """(week name, train rows, test rows), one per step_days within each week. Train: every row of `eras`
    whose label is known before the step starts. step_days=1 retrains every day, as a live bidder could."""
    y = f"thr_next{horizon}"
    lab = df[f"label_ts{horizon}"]
    for name, week_start in weeks or WEEKS:
        for start in range(week_start, week_start + 7 * DAY, step_days * DAY):
            end = min(start + step_days * DAY, week_start + 7 * DAY, end_ts or 2**62)
            test = df[(df.era == "2026") & (df.timestamp >= start) & (df.timestamp < end) & df[y].notna()]
            if len(test) == 0:
                continue
            train = df[df.era.isin(eras) & (lab >= 0) & (lab < start) & df[y].notna()]
            yield name, train, test


HONEST_LOOKBACK_DAYS = 3
HONEST_TARGETS = (0.60, 0.65, 0.70, 0.73, 0.76, 0.79, 0.82)


def _subset(b: Bids, idx: np.ndarray) -> Bids:
    if b.kind == "margin":
        return Bids("margin", base=b.base[idx])
    return Bids("curve", B=b.B[idx], F=b.F[idx])


def _stack(parts: list[Bids]) -> Bids:
    if parts[0].kind == "margin":
        return Bids("margin", base=np.concatenate([p.base for p in parts]))
    return Bids("curve", B=np.concatenate([p.B for p in parts]), F=np.concatenate([p.F for p in parts]))


def honest_bids(bids: Bids, ts: np.ndarray, label_ts: np.ndarray, thr: np.ndarray, target: float = TARGET,
                lookback_days: int = HONEST_LOOKBACK_DAYS) -> np.ndarray:
    """Bids with the knob re-set at the start of every UTC day from the last few days whose outcomes are known
    by then, as a live bidder would do it. NaN on days without enough history."""
    out = np.full(len(ts), np.nan)
    day = ts // DAY
    for d in np.unique(day):
        start = d * DAY
        prior = np.flatnonzero((ts >= start - lookback_days * DAY) & (label_ts >= 0) & (label_ts < start))
        if len(prior) < 100:
            continue
        knob = tune(_subset(bids, prior), thr[prior], target)
        today = np.flatnonzero(day == d)
        out[today] = _subset(bids, today).at(knob)
    return out


def run(method: Method, horizon: int = 1, df: pd.DataFrame | None = None, eras: tuple[str, ...] = ("2026", "2023"),
        target: float = TARGET, step_days: int = 7, weeks: list | None = None, end_ts: int | None = None) -> pd.DataFrame:
    """Score one contestant on every week. Returns one row per week.

    matched: knob set inside the week to hit the target exactly.
    honest:  knob re-set every day from the previous HONEST_LOOKBACK_DAYS days of known outcomes
             (those days' bids come from the model that was current then).
    """
    df = load_wide() if df is None else df
    y = f"thr_next{horizon}"
    out, all_bids, all_ts, all_lab, all_thr = [], [], [], [], []
    by_week: dict[str, list] = {}
    for name, train, test in folds(df, horizon, eras, step_days, weeks, end_ts):
        by_week.setdefault(name, []).append((method(train, test, horizon), test))
    for name, parts in by_week.items():
        bids = _stack([b for b, _ in parts])
        test = pd.concat([t for _, t in parts])
        thr = test[y].to_numpy()
        knob = tune(bids, thr, target)
        matched = outcome(bids.at(knob), thr)
        out.append({"week": name, "n": len(test), "knob": knob, "matched_on_time": matched["on_time"],
                    "matched_cost": matched["cost"], "_bid": bids.at(knob), "_thr": thr,
                    "_ts": test.timestamp.to_numpy()})
        all_bids.append(bids)
        all_ts.append(test.timestamp.to_numpy())
        all_lab.append(test[f"label_ts{horizon}"].to_numpy())
        all_thr.append(thr)
    stacked, ts, lab, thr_all = _stack(all_bids), np.concatenate(all_ts), np.concatenate(all_lab), np.concatenate(all_thr)
    honest = {t: honest_bids(stacked, ts, lab, thr_all, t) for t in sorted({target, *HONEST_TARGETS})}
    pos = 0
    for row in out:
        sl = slice(pos, pos + row["n"])
        h = honest[target][sl]
        ok = np.isfinite(h)
        if ok.mean() > 0.9:
            o = outcome(h[ok], row["_thr"][ok])
            row.update(honest_on_time=o["on_time"], honest_cost=o["cost"])
        else:
            row.update(honest_on_time=np.nan, honest_cost=np.nan)
        row["_honest"] = h
        row["_honest_curve"] = {t: v[sl] for t, v in honest.items()}
        pos += row["n"]
    res = pd.DataFrame(out)
    res.attrs["stacked"] = (stacked, ts, lab, thr_all)       # for honest variants without retraining
    return res


def rehonest(res: pd.DataFrame, lookback_days: int, targets=HONEST_TARGETS) -> pd.DataFrame:
    """The same bids with a different honest knob look-back: returns a copy whose honest columns are redone."""
    stacked, ts, lab, thr_all = res.attrs["stacked"]
    honest = {t: honest_bids(stacked, ts, lab, thr_all, t, lookback_days) for t in sorted({TARGET, *targets})}
    res = res.copy()
    pos, curves, on, cost = 0, [], [], []
    for _, row in res.iterrows():
        sl = slice(pos, pos + row["n"])
        curves.append({t: v[sl] for t, v in honest.items()})
        h = honest[TARGET][sl]
        ok = np.isfinite(h)
        o = outcome(h[ok], row["_thr"][ok]) if ok.mean() > 0.9 else {"on_time": np.nan, "cost": np.nan}
        on.append(o["on_time"])
        cost.append(o["cost"])
        pos += row["n"]
    res["_honest_curve"], res["honest_on_time"], res["honest_cost"] = curves, on, cost
    return res


def honest_at(res: pd.DataFrame, weeks: tuple[str, ...], on_time: float = TARGET) -> float:
    """Honest cost at exactly `on_time`: the honest runs at several targets give (on-time, cost) pairs
    over these weeks, and the cost is read off that curve. Contestants that land above or below 76% with
    their daily knob are then compared at the same reliability."""
    r = res[res.week.isin(weeks)]
    if r.empty:
        return float("nan")
    pts = []
    for t in r.iloc[0]["_honest_curve"]:
        bids = np.concatenate([c[t] for c in r._honest_curve])
        thr = np.concatenate(r._thr.tolist())
        ok = np.isfinite(bids)
        if ok.mean() < 0.9:
            return float("nan")
        o = outcome(bids[ok], thr[ok])
        pts.append((o["on_time"], o["cost"]))
    pts.sort()
    x, y = np.array(pts).T
    if not (x[0] <= on_time <= x[-1]):
        return float("nan")
    return float(np.interp(on_time, x, y))


def summary(res: pd.DataFrame, weeks: tuple[str, ...]) -> dict:
    r = res[res.week.isin(weeks)]
    if r.empty:
        return dict.fromkeys(("matched_cost", "honest_on_time", "honest_cost", "honest_at_76"), float("nan"))
    w = r.n / r.n.sum()
    return {"matched_cost": float((r.matched_cost * w).sum()),
            "honest_on_time": float((r.honest_on_time * w).sum()),
            "honest_cost": float((r.honest_cost * w).sum()),
            "honest_at_76": honest_at(res, weeks)}


def report(results: dict[str, pd.DataFrame], ref: str | None = None, main: tuple[str, ...] = DEV,
           side: tuple[str, ...] = SWITCH) -> pd.DataFrame:
    """One line per contestant: the main weeks (dev: W4-W7) and side weeks (switch: W1-W3), plus each week's
    matched cost. The columns keep the dev_/switch_ names whichever weeks are passed."""
    rows = []
    for name, res in results.items():
        d, s = summary(res, main), summary(res, side)
        row = {"contestant": name, "dev_matched": d["matched_cost"], "dev_honest_on_time": d["honest_on_time"],
               "dev_honest_cost": d["honest_cost"], "dev_honest_at_76": d["honest_at_76"],
               "switch_matched": s["matched_cost"]}
        for _, r in res.iterrows():
            if r.week in main or r.week in side:
                row[r.week] = r.matched_cost
        rows.append(row)
    table = pd.DataFrame(rows)
    if ref is not None:
        base = table.loc[table.contestant == ref, "dev_matched"].iloc[0]
        table.insert(2, "dev_vs_ref", table.dev_matched / base - 1)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))
    return table


def margin_bids(column: str) -> Method:
    def method(train: pd.DataFrame, test: pd.DataFrame, horizon: int) -> Bids:
        return Bids("margin", base=test[column].to_numpy())
    method.__name__ = column
    return method


def bootstrap_vs(res_a: pd.DataFrame, res_b: pd.DataFrame, weeks: tuple[str, ...] = DEV, n: int = 2000,
                 seed: int = 0) -> dict:
    """Day-block bootstrap of the matched-cost difference a - b over `weeks`, knobs held at their matched values.
    Share of resamples where a is cheaper, and the 90% interval of the relative difference."""
    rng = np.random.default_rng(seed)
    a = res_a[res_a.week.isin(weeks)]
    b = res_b[res_b.week.isin(weeks)]
    ca = np.concatenate(a._bid.tolist()) * TX_VSIZE
    cb = np.concatenate(b._bid.tolist()) * TX_VSIZE
    day = np.concatenate(a._ts.tolist()) // DAY
    days = np.unique(day)
    idx = {d: np.flatnonzero(day == d) for d in days}
    rel = []
    for _ in range(n):
        pick = np.concatenate([idx[d] for d in rng.choice(days, len(days))])
        rel.append(ca[pick].mean() / cb[pick].mean() - 1)
    rel = np.array(rel)
    return {"p_a_cheaper": float((rel < 0).mean()), "rel_lo": float(np.quantile(rel, 0.05)),
            "rel_hi": float(np.quantile(rel, 0.95)), "rel_mean": float(rel.mean())}


BASELINES = {"last block": "thr_last", "average of 6": "avg6", "median of 6": "med6", "lowest of 6": "min6"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1)
    args = ap.parse_args()
    df = load_wide()
    results = {name: run(margin_bids(col), args.k, df) for name, col in BASELINES.items()}
    print(f"Horizon {args.k}: cost in sats for a 140 vB transaction at {TARGET:.0%} on time")
    report(results, ref="last block")


if __name__ == "__main__":
    main()
