"""Contestants for the rolling-week scoreboard (model_a/walkforward.py).

Each one is a function (train, test, horizon) -> Bids. They all see the same
rows; the scoreboard decides what they are allowed to train on.

Two shapes of bid:

* margin: one price per row, scaled by one margin for everybody (like the lazy rule).
* curve:  several prices per row, each with the model's estimated chance of being on time.
          The scoreboard puts one price on "being on time" and every row picks the price
          that is the best deal at that rate, so a row with a likely-cheap next bus bids low and a
          row with a coin flip pays up. This is how a fixed 76% over all rows is reached at the
          lowest total cost (a Lagrange multiplier, if you have seen one).
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from core.features import FEATURE_NAMES
from model_a.walkforward import DAY, Bids
from model_a.wide import EXTRA_NAMES

ALL_FEATURES = FEATURE_NAMES + EXTRA_NAMES
ALPHAS = (0.03, 0.08, 0.15, 0.25, 0.35, 0.45, 0.55, 0.62, 0.68, 0.73, 0.78, 0.83, 0.87, 0.9, 0.93, 0.96, 0.98)


def recency_weights(train: pd.DataFrame, test: pd.DataFrame, half_life_days: float | None, era_2023: float) -> np.ndarray:
    """Newer rows count more: a row half_life_days older than the test week counts half. 2023 rows get era_2023."""
    w = np.ones(len(train))
    if half_life_days is not None:
        age = (test.timestamp.min() - train.timestamp.to_numpy()) / DAY
        w = 0.5 ** (np.clip(age, 0, None) / half_life_days)
    is23 = (train.era == "2023").to_numpy()
    if era_2023 == 0:
        return w * ~is23
    w[is23] = era_2023 * (w[~is23].mean() if (~is23).any() else 1.0)
    return w


def change_target(df: pd.DataFrame, horizon: int) -> np.ndarray:
    """log(threshold over the next k blocks) - log(last block's threshold)."""
    return np.log(df[f"thr_next{horizon}"].to_numpy()) - df["log_thr_last"].to_numpy()


def _fit_quantile(X, y, w, alpha, params, rounds):
    p = {"objective": "quantile", "alpha": alpha, "verbose": -1, "seed": 0, **params}
    return lgb.train(p, lgb.Dataset(X, y, weight=w), rounds)


DEFAULT_LGB = {"learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 100, "feature_fraction": 0.8,
               "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0}


def lgb_quantile_curve(features=None, alphas=ALPHAS, half_life_days=None, era_2023=0.0, params=None, rounds=200,
                       name="lgb quantile curve"):
    """One LightGBM quantile regression per alpha on the change target; the curve is (quantile, alpha)."""
    features = features or ALL_FEATURES
    params = {**DEFAULT_LGB, **(params or {})}

    def method(train, test, horizon):
        y = change_target(train, horizon)
        ok = np.isfinite(y)
        w = recency_weights(train, test, half_life_days, era_2023)
        ok &= w > 0
        X, Xt = train.loc[ok, features].to_numpy(), test[features].to_numpy()
        qs = np.column_stack([_fit_quantile(X, y[ok], w[ok], a, params, rounds).predict(Xt) for a in alphas])
        qs = np.maximum.accumulate(qs, axis=1)              # quantiles may not cross
        B = np.exp(test["log_thr_last"].to_numpy()[:, None] + qs)
        F = np.tile(np.asarray(alphas), (len(test), 1))
        return Bids("curve", B=B, F=F)
    method.__name__ = name
    return method


def lgb_quantile_margin(alpha=0.76, features=None, half_life_days=None, era_2023=0.0, params=None, rounds=200):
    """One quantile regression; its prediction times one margin, like the lazy rule."""
    features = features or ALL_FEATURES
    params = {**DEFAULT_LGB, **(params or {})}

    def method(train, test, horizon):
        y = change_target(train, horizon)
        ok = np.isfinite(y)
        w = recency_weights(train, test, half_life_days, era_2023)
        ok &= w > 0
        m = _fit_quantile(train.loc[ok, features].to_numpy(), y[ok], w[ok], alpha, params, rounds)
        return Bids("margin", base=np.exp(test["log_thr_last"].to_numpy() + m.predict(test[features].to_numpy())))
    return method


# Candidate bids in sat/vB: a log-spaced ladder plus the exact values thresholds often sit on (0.1 floor,
# whole sat/vB from the 1 sat/vB pile upward). Without exact 1.0 the model's cheapest on-time bid for the
# most common next threshold was 1.044 (found by review, docs/training-log.md section 7).
GRID = np.unique(np.round(np.concatenate([np.exp(np.linspace(np.log(0.1), np.log(60.0), 121)), [0.1],
                                 np.arange(1.0, 11.0), [12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0]]), 9))


def lgb_cdf_curve(features=None, half_life_days=None, era_2023=0.0, params=None, rounds=300, per_row=12, seed=0,
                  grid=GRID, name="lgb cdf curve", seeds=None):
    """A classifier for "is a bid of g sat/vB on time?", with g as one more input (kept monotone).
    Training pairs each row with per_row random bids around its last threshold. The curve is
    (g, chance on time) over a fixed grid of g."""
    features = features or ALL_FEATURES
    params = {**DEFAULT_LGB, **(params or {})}

    def method(train, test, horizon):
        if seeds:
            parts = [one(train, test, horizon, s) for s in seeds]
            return Bids("curve", B=parts[0].B, F=np.mean([p.F for p in parts], axis=0))
        return one(train, test, horizon, seed)

    def one(train, test, horizon, seed):
        rng = np.random.default_rng(seed)
        thr = train[f"thr_next{horizon}"].to_numpy()
        w = recency_weights(train, test, half_life_days, era_2023)
        keep = w > 0
        X = train.loc[keep, features].to_numpy()
        last = train.loc[keep, "log_thr_last"].to_numpy()
        thr, w = thr[keep], w[keep]
        n = len(X)
        rel = rng.uniform(-4.0, 4.0, size=(n, per_row))
        logg = last[:, None] + rel
        Xa = np.column_stack([np.repeat(X, per_row, axis=0), logg.ravel(), rel.ravel()])
        ya = (np.exp(logg) >= thr[:, None]).ravel().astype(float)
        mono = [0] * len(features) + [1, 1]
        p = {"objective": "binary", "verbose": -1, "seed": seed, "monotone_constraints": mono, **params}
        model = lgb.train(p, lgb.Dataset(Xa, ya, weight=np.repeat(w, per_row)), rounds)
        Xt = test[features].to_numpy()
        lt = test["log_thr_last"].to_numpy()
        J = len(grid)
        lg = np.log(grid)
        Xq = np.column_stack([np.repeat(Xt, J, axis=0), np.tile(lg, len(Xt)), (lg[None, :] - lt[:, None]).ravel()])
        F = model.predict(Xq).reshape(len(Xt), J)
        F = np.maximum.accumulate(F, axis=1)
        B = np.tile(grid, (len(Xt), 1))
        return Bids("curve", B=B, F=F)
    method.__name__ = name
    return method


def mix(*methods, name="mix"):
    """Average the on-time chances of several curve contestants that share one grid (e.g. a fast and a slow memory)."""
    def method(train, test, horizon):
        parts = [m(train, test, horizon) for m in methods]
        return Bids("curve", B=parts[0].B, F=np.mean([p.F for p in parts], axis=0))
    method.__name__ = name
    return method


def numpy_net_margin(hidden=16, depth=2, half_life_days=None, rounds=2000, holdout_days=2, learning_rate=0.003,
                     seed=0, features=None, window_days=None, name="numpy net"):
    """The hand-written numpy network of learn/change_target.py (22 inputs -> 16 -> 16 -> 1, ReLU, Adam,
    pinball loss at 76%, change target, output layer starting at zero so round 0 is the lazy rule),
    as a margin contestant. The newest `holdout_days` of the training rows are its mock exam: training
    keeps the round with the lowest (recency-weighted) mock-exam loss. With half_life_days the loss
    weighs newer rows more, as the CDF model's does; window_days drops rows too old to matter."""
    from learn.hidden_layers import ON_TIME, adam, backward, forward, init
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
    from learn.hidden_layers import adam, backward, forward, init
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
