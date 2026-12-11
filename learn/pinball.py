import numpy as np

from core.features import FEATURE_NAMES
from model_a.dataset import load
from model_a.evaluate import score, tune_margin

# Same 22 inputs and the same straight-line model as twenty_two_inputs.py.
# Only the scorekeeper changes: missing the bus hurts ON_TIME per unit short,
# overpaying hurts 1 - ON_TIME per unit extra. Run: uv run python -m learn.pinball
ON_TIME = 0.76

X_train, y_train, _ = load("train", era="2026")
X_val, y_val, _ = load("val", era="2026")

mean = X_train.mean(axis=0)
spread = X_train.std(axis=0)
spread[spread == 0] = 1.0
X_train = (X_train - mean) / spread
X_val = (X_val - mean) / spread


def pinball_loss(miss):
    """Average score over the rows. miss = guess - actual, so below zero means the bid was too low."""
    # YOUR TURN: ON_TIME x how far too low, or (1 - ON_TIME) x how far too high, averaged.
    raise NotImplementedError("write pinball_loss in learn/pinball.py")


def pinball_push(miss):
    """One push per row: -ON_TIME where the bid was too low, +(1 - ON_TIME) where it was too high."""
    # YOUR TURN: a fixed number per row; how big the miss was doesn't matter.
    raise NotImplementedError("write pinball_push in learn/pinball.py")


w = np.zeros(22)
b = 0.0
learning_rate = 0.1   # pushes never shrink here, so if the loss keeps bouncing try 0.01 and more rounds

for round_number in range(501):
    guess = X_train @ w + b
    miss = guess - y_train
    loss = pinball_loss(miss)

    if round_number in (0, 1, 2, 5, 10, 25, 50, 100, 200, 500):
        val_loss = pinball_loss(X_val @ w + b - y_val)
        print(f"round {round_number:3d}: practice loss = {loss:.4f}   mock-exam loss = {val_loss:.4f}"
              f"   practice on time = {np.mean(miss >= 0):.1%}")

    # The same slope formula as before, with each row's push in place of 2 * miss
    push = pinball_push(miss)
    slope_w = X_train.T @ push / len(y_train)
    slope_b = np.mean(push)

    w = w - learning_rate * slope_w
    b = b - learning_rate * slope_b

print("\nthe knobs that moved most (features are rescaled, so sizes compare):")
for i in np.argsort(-np.abs(w))[:6]:
    print(f"  {FEATURE_NAMES[i]:26s} {w[i]:+.3f}")

X_bid, _, meta = load("val", era="2026", keep_empty=True)
bid = np.exp(((X_bid - mean) / spread) @ w + b)
lazy = meta["thr_last"]
models = (("pay what the last bus cost", lazy), ("22-input model, pinball", bid))

print("\nmock exam, each bid as it is (no margin):")
for name, pred in models:
    s = score(pred, meta["thr_next"])
    print(f"  {name:28s}                on time {s['on_time']:.1%}   cost {s['cost_sats']:6.1f} sats")

print(f"\nmock exam, each bid times a margin tuned for {ON_TIME:.0%} on time:")
for name, pred in models:
    m = tune_margin(pred, meta["thr_next"], target=ON_TIME)
    s = score(pred * m, meta["thr_next"])
    print(f"  {name:28s} margin {m:5.2f}   on time {s['on_time']:.1%}   cost {s['cost_sats']:6.1f} sats")

print("\nto beat: 234.3 sats, the squared-error model in learn/twenty_two_inputs.py")
