import numpy as np

from core.features import FEATURE_NAMES
from model_a.dataset import load
from model_a.evaluate import score, tune_margin

# The real examples now: 22 numbers per row (X) and the log of the next bus's price (y).
X_train, y_train, _ = load("train", era="2026")
X_val, y_val, _ = load("val", era="2026")

# Rescale every feature to a similar size, using the training rows only,
# so no knob sits in a long narrow valley like the two-knob version did.
mean = X_train.mean(axis=0)
spread = X_train.std(axis=0)
spread[spread == 0] = 1.0
X_train = (X_train - mean) / spread
X_val = (X_val - mean) / spread

w = np.zeros(22)     # 22 knobs, one per feature
b = 0.0              # still one bias
learning_rate = 0.1

for round_number in range(501):
    # 1. Guess: each feature times its own knob, added up, plus the bias. For every row at once.
    guess = X_train @ w + b

    # 2. Measure how wrong
    miss = guess - y_train
    loss = np.mean(miss ** 2)

    if round_number in (0, 1, 2, 5, 10, 25, 50, 100, 200, 500):
        val_loss = np.mean((X_val @ w + b - y_val) ** 2)
        print(f"round {round_number:3d}: practice loss = {loss:.4f}   mock-exam loss = {val_loss:.4f}")

    # 3. One slope per knob: the same formula as before, for all 22 at once
    slope_w = 2 * X_train.T @ miss / len(y_train)
    slope_b = np.mean(2 * miss)

    # 4. Nudge every knob
    w = w - learning_rate * slope_w
    b = b - learning_rate * slope_b

print("\nthe knobs that moved most (features are rescaled, so sizes compare):")
for i in np.argsort(-np.abs(w))[:6]:
    print(f"  {FEATURE_NAMES[i]:26s} {w[i]:+.3f}")

# Bids on the mock exam, scored like the live benchmark. Rows where only empty
# blocks followed count as misses for everyone, so load them back in for scoring.
X_bid, _, meta = load("val", era="2026", keep_empty=True)
bid = np.exp(((X_bid - mean) / spread) @ w + b)
lazy = meta["thr_last"]
print("\nmock exam, each bid times a margin tuned for 76% on time:")
for name, pred in (("pay what the last bus cost", lazy), ("22-input model", bid)):
    m = tune_margin(pred, meta["thr_next"], target=0.76)
    s = score(pred * m, meta["thr_next"])
    print(f"  {name:28s} margin {m:5.2f}   on time {s['on_time']:.1%}   cost {s['cost_sats']:6.1f} sats")
