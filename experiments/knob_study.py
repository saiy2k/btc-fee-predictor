"""How should the live knob be set so the model is really on time 76% of the time?

The knob (lambda, the price of being late) turns the model's chances into one bid per block. Three ways
to set it, all using only what a live bidder knows at the time:

  outcome  (what the verdict used): once a day, the lambda that would have hit the target over the
           previous 3 days of known outcomes.
  hourly   the same, re-set every hour from the last 24 or 72 hours of known outcomes.
  self     every block, the lambda at which the model's own chances, averaged over the last W blocks,
           come to the target. No outcomes needed, so it reacts within hours to a change in the mix of
           easy and hard blocks; but it trusts the model's chances to be right.
  self+fix like self, but the target is raised each day by how much the model's chances overshot
           what really happened over the previous 3 days (a running calibration fix).

Scored on the dev weeks (W4-W7) and on the days after the sealed test (8-14 December). The sealed test
itself is not used again.

    uv run python -m experiments.knob_study
"""
from __future__ import annotations

import json
import pickle

import numpy as np

from experiments.common import RESULTS
from model_a.walkforward import DAY, DEV, _subset, honest_bids, outcome, tune

LAMS = np.exp(np.linspace(-7, 10, 341))
ASKS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.73, 0.76, 0.79, 0.82, 0.85, 0.90)
LOOKBACK = 3


def families(S):
    """Each row's bid and the model's own on-time chance at that bid, for every lambda on LAMS."""
    n = len(S.B)
    bid, chance = np.empty((n, len(LAMS))), np.empty((n, len(LAMS)))
    for k, lam in enumerate(LAMS):
        j = np.argmin(S.B - lam * S.F, axis=1)
        bid[:, k], chance[:, k] = S.B[np.arange(n), j], S.F[np.arange(n), j]
    return bid, chance


def self_knob(bid, chance, ask, window):
    """Per row: the smallest lambda whose average chance over the last `window` rows reaches `ask`.
    `ask` may differ per row."""
    n = len(bid)
    cs = np.vstack([np.zeros(chance.shape[1]), np.cumsum(chance, axis=0)])
    lo = np.maximum(0, np.arange(n) - window + 1)
    roll = (cs[np.arange(n) + 1] - cs[lo]) / (np.arange(n) + 1 - lo)[:, None]
    ask = np.broadcast_to(np.asarray(ask, float), (n,))
    hit = roll >= ask[:, None]
    k = np.where(hit.any(axis=1), np.argmax(hit, axis=1), len(LAMS) - 1)
    return k


def self_fix_knob(bid, chance, ts, lab, thr, ask, window):
    """self, with the ask raised each UTC day by the previous days' gap between chance and outcome."""
    base_k = self_knob(bid, chance, ask, window)
    rows = np.arange(len(bid))
    gap_rows = chance[rows, base_k] - (bid[rows, base_k] >= thr)
    asks = np.full(len(bid), np.nan)
    day = ts // DAY
    for d in np.unique(day):
        start = d * DAY
        prior = (ts >= start - LOOKBACK * DAY) & (lab >= 0) & (lab < start)
        if prior.sum() < 100:
            continue
        asks[day == d] = np.clip(ask + gap_rows[prior].mean(), 0.5, 0.98)
    k = self_knob(bid, chance, np.nan_to_num(asks, nan=ask), window)
    k[np.isnan(asks)] = -1
    return k


def outcome_hourly(S, ts, lab, thr, ask, hours):
    """The outcome knob, but re-set every hour from the last `hours` hours of known outcomes."""
    out = np.full(len(ts), np.nan)
    hour = ts // 3600
    for h in np.unique(hour):
        start = h * 3600
        prior = np.flatnonzero((ts >= start - hours * 3600) & (lab >= 0) & (lab < start))
        if len(prior) < 100:
            continue
        now = np.flatnonzero(hour == h)
        out[now] = _subset(S, now).at(tune(_subset(S, prior), thr[prior], ask))
    return out


def score(b, thr, ts, mask):
    ok = mask & np.isfinite(b)
    o = outcome(b[ok], thr[ok])
    day = ts[ok] // DAY
    per = np.array([(b[ok][day == d] >= thr[ok][day == d]).mean() for d in np.unique(day)])
    return {"on_time": o["on_time"], "cost": o["cost"], "daily_sd": float(per.std()), "worst_day": float(per.min()),
            "covered": float(ok.sum() / mask.sum())}


def at_76(points):
    pts = sorted((p["on_time"], p["cost"]) for p in points)
    x, y = np.array(pts).T
    return float(np.interp(0.76, x, y)) if x[0] <= 0.76 <= x[-1] else float("nan")


def study(res, mask_fn, label, windows=(36, 144)):
    S, ts, lab, thr = res.attrs["stacked"]
    # only rows where the daily outcome knob has its 3 days of history. The hourly knobs need 100 known rows in
    # their window and can cover fewer of these rows ("covered" in the output); on the dev weeks all cover ~100%
    mask = mask_fn(res, ts) & np.isfinite(honest_bids(S, ts, lab, thr, 0.76))
    out = {}
    pts = [score(honest_bids(S, ts, lab, thr, a), thr, ts, mask) for a in ASKS]
    out["outcome"] = {"at_ask_76": pts[ASKS.index(0.76)], "cost_at_76": at_76(pts)}
    for hours in (24, 72):
        pts = [score(outcome_hourly(S, ts, lab, thr, a, hours), thr, ts, mask) for a in ASKS]
        out[f"hourly {hours}h"] = {"at_ask_76": pts[ASKS.index(0.76)], "cost_at_76": at_76(pts)}
    if S.kind != "margin":
        bid, chance = families(S)
        rows = np.arange(len(bid))
        for w in windows:
            pts = [score(bid[rows, self_knob(bid, chance, a, w)], thr, ts, mask) for a in ASKS]
            out[f"self W{w}"] = {"at_ask_76": pts[ASKS.index(0.76)], "cost_at_76": at_76(pts)}
            pts = []
            for a in ASKS:
                k = self_fix_knob(bid, chance, ts, lab, thr, a, w)
                b = np.where(k >= 0, bid[rows, np.maximum(k, 0)], np.nan)
                pts.append(score(b, thr, ts, mask))
            out[f"self+fix W{w}"] = {"at_ask_76": pts[ASKS.index(0.76)], "cost_at_76": at_76(pts)}
    print(f"\n{label} ({mask.sum()} blocks)")
    for name, r in out.items():
        a = r["at_ask_76"]
        print(f"  {name:14s} ask 76%: on time {a['on_time']:.1%}, cost {a['cost']:6.1f}, daily sd {a['daily_sd']:.3f}, "
              f"worst day {a['worst_day']:.0%} | cost at exactly 76%: {r['cost_at_76']:6.1f}")
    return out


def main():
    dev = lambda res, ts: np.isin(np.repeat(res.week.to_numpy(), res.n.to_numpy()), DEV)
    post = lambda res, ts: np.repeat(res.week.to_numpy(), res.n.to_numpy()) == "post"
    out = {}
    with open(RESULTS / "h1_frozen_dev.pkl", "rb") as f:
        h1 = {k: v[0] for k, v in pickle.load(f).items()}
    with open(RESULTS / "h6_frozen_dev.pkl", "rb") as f:
        h6 = pickle.load(f)
    with open(RESULTS / "post_test.pkl", "rb") as f:
        pt = pickle.load(f)
    for name, res in h1.items():
        out[f"h1 dev {name}"] = study(res, dev, f"next block, dev weeks: {name}")
    for name, res in pt[1].items():
        out[f"h1 post {name}"] = study(res, post, f"next block, 8-14 Dec: {name}")
    for name, res in h6.items():
        out[f"h6 dev {name}"] = study(res, dev, f"within 6, dev weeks: {name}")
    for name, res in pt[6].items():
        out[f"h6 post {name}"] = study(res, post, f"within 6, 8-14 Dec: {name}")
    (RESULTS / "knob_study.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
