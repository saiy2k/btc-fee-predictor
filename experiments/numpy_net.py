"""The hand-written numpy network on the rolling-week scoreboard (it was one contestant in the rules of
this run, but had only ever been scored on the old fixed split).

Three versions: as it was (all 2026 rows weighed equally, retrained weekly); with Model A's recipe
(4-day half-life, retrained daily); and doing Model A's job (the on-time chance of every candidate bid,
4-day half-life, retrained weekly). Dev weeks only; the sealed test is not opened again.

    uv run python -m experiments.numpy_net
"""
import sys

import numpy as np

from core.features import FEATURE_NAMES
from experiments.common import compare
from learn.hidden_layers import ON_TIME, adam, backward, forward, init
from model_a.models import GRID, change_target, recency_weights
from model_a.walkforward import DAY, Bids


def numpy_net_margin(hidden=16, depth=2, half_life_days=None, rounds=2000, holdout_days=2, learning_rate=0.003,
                     seed=0, features=None, window_days=None, name="numpy net"):
    """The hand-written numpy network of learn/change_target.py (22 inputs -> 16 -> 16 -> 1, ReLU, Adam,
    pinball loss at 76%, change target, output layer starting at zero so round 0 is the lazy rule),
    as a margin contestant. The newest `holdout_days` of the training rows are its mock exam: training
    keeps the round with the lowest (recency-weighted) mock-exam loss. With half_life_days the loss
    weighs newer rows more, as the CDF model's does; window_days drops rows too old to matter."""
    features = features or FEATURE_NAMES

    def pinball(miss, w):
        too_low = miss < 0
        loss = np.where(too_low, -ON_TIME * miss, (1 - ON_TIME) * miss)
        slope = np.where(too_low, -ON_TIME, 1 - ON_TIME)
        return float((w * loss).sum() / w.sum()), slope * w * len(w) / w.sum()

    def method(train, test, horizon):
        y = change_target(train, horizon)
        w = recency_weights(train, test, half_life_days, era_2023=0.0)
        ts = train.timestamp.to_numpy()
        start = test.timestamp.min()
        keep = np.isfinite(y) & (w > 0)
        if window_days:
            keep &= ts >= start - window_days * DAY
        X, y, w, ts = train.loc[keep, features].to_numpy(), y[keep], w[keep], ts[keep]
        mean, spread = X.mean(axis=0), X.std(axis=0)
        spread[spread == 0] = 1.0
        X = (X - mean) / spread
        mock = ts >= ts.max() - holdout_days * DAY
        Xp, yp, wp, Xm, ym, wm = X[~mock], y[~mock], w[~mock], X[mock], y[mock], w[mock]
        params = init([X.shape[1], *[hidden] * depth, 1], np.random.default_rng(seed))
        for knob in params[-1]:
            knob[:] = 0.0
        memory = [[[np.zeros_like(k), np.zeros_like(k)] for k in layer] for layer in params]
        best, best_params = np.inf, [[W.copy(), b.copy()] for W, b in params]
        for r in range(rounds + 1):
            guess, seen = forward(params, Xp)
            _, push = pinball(guess - yp, wp)
            mock_loss, _ = pinball(forward(params, Xm)[0] - ym, wm)
            if mock_loss < best:
                best, best_params = mock_loss, [[W.copy(), b.copy()] for W, b in params]
            adam(params, backward(params, seen, push), memory, r + 1, learning_rate)
        Xt = (test[features].to_numpy() - mean) / spread
        return Bids("margin", base=np.exp(test["log_thr_last"].to_numpy() + forward(best_params, Xt)[0]))
    method.__name__ = name
    return method


def numpy_net_cdf(hidden=16, depth=2, half_life_days=4, rounds=1500, holdout_days=2, learning_rate=0.003, seed=0,
                  per_row=8, window_days=60, features=None, grid=GRID, name="numpy net curve"):
    """The hand-written numpy network doing the CDF model's job: inputs are the 22 clues plus a candidate bid
    g (as log g and log g - log last), the output goes through a sigmoid and is trained with log loss on
    "was g on time?". Same random bids per row and recency weights as lgb_cdf_curve. Not forced to rise
    with g while training; the curve is made non-decreasing afterwards, as the LightGBM one is."""
    features = features or FEATURE_NAMES

    def logloss(logit, y, w):
        p = 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
        loss = -(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
        return float((w * loss).sum() / w.sum()), (p - y) * w * len(w) / w.sum()

    def method(train, test, horizon):
        rng = np.random.default_rng(seed)
        thr = train[f"thr_next{horizon}"].to_numpy()
        w = recency_weights(train, test, half_life_days, era_2023=0.0)
        ts = train.timestamp.to_numpy()
        keep = np.isfinite(thr) & (w > 0) & (ts >= test.timestamp.min() - window_days * DAY)
        X, last, thr, w, ts = (train.loc[keep, features].to_numpy(), train.loc[keep, "log_thr_last"].to_numpy(),
                               thr[keep], w[keep], ts[keep])
        rel = rng.uniform(-4.0, 4.0, size=(len(X), per_row))
        logg = last[:, None] + rel
        Xa = np.column_stack([np.repeat(X, per_row, axis=0), logg.ravel(), rel.ravel()])
        ya = (np.exp(logg) >= thr[:, None]).ravel().astype(float)
        wa, tsa = np.repeat(w, per_row), np.repeat(ts, per_row)
        mean, spread = Xa.mean(axis=0), Xa.std(axis=0)
        spread[spread == 0] = 1.0
        Xa = (Xa - mean) / spread
        mock = tsa >= ts.max() - holdout_days * DAY
        params = init([Xa.shape[1], *[hidden] * depth, 1], np.random.default_rng(seed))
        memory = [[[np.zeros_like(k), np.zeros_like(k)] for k in layer] for layer in params]
        best, best_params = np.inf, [[W.copy(), b.copy()] for W, b in params]
        for r in range(rounds + 1):
            out, seen = forward(params, Xa[~mock])
            _, push = logloss(out, ya[~mock], wa[~mock])
            if r % 10 == 0:
                mock_loss, _ = logloss(forward(params, Xa[mock])[0], ya[mock], wa[mock])
                if mock_loss < best:
                    best, best_params = mock_loss, [[W.copy(), b.copy()] for W, b in params]
            adam(params, backward(params, seen, push), memory, r + 1, learning_rate)
        Xt, lt = test[features].to_numpy(), test["log_thr_last"].to_numpy()
        J, lg = len(grid), np.log(grid)
        Xq = np.column_stack([np.repeat(Xt, J, axis=0), np.tile(lg, len(Xt)), (lg[None, :] - lt[:, None]).ravel()])
        F = 1.0 / (1.0 + np.exp(-forward(best_params, (Xq - mean) / spread)[0]))
        F = np.maximum.accumulate(F.reshape(len(Xt), J), axis=1)
        return Bids("curve", B=np.tile(grid, (len(Xt), 1)), F=F)
    method.__name__ = name
    return method


if __name__ == "__main__" and "curve" in sys.argv:
    compare({"numpy net curve, weekly hl4": numpy_net_cdf(learning_rate=0.01, rounds=3000)}, horizon=1,
            tag="numpy_net_curve")
elif __name__ == "__main__":
    compare({"numpy net, weekly": numpy_net_margin(name="numpy net, weekly")}, horizon=1, tag="numpy_net_weekly")
    compare({"numpy net, daily, 4-day half-life": numpy_net_margin(half_life_days=4, window_days=60,
                                                                    name="numpy net, daily hl4")},
            horizon=1, tag="numpy_net_daily", step_days=1)
