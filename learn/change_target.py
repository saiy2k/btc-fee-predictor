"""Predict the change from the last bus's price instead of the price itself.

The 22 inputs stay the same; only the answer key changes. Before, y was the log of the next bus's
price, so every model had to learn the fee level of the practice weeks, and the mock-exam weeks sit
much lower (median threshold 0.86 -> 0.14 sat/vB). Now y is how far the price moves from the last bus:
log(next) - log(last), a log ratio. 0 means "same price", +0.26 means "x1.3", -0.69 means "half".

At bid time: log price = log_thr_last + the model's output, then exp, then x margin.
Every model starts with its output layer at zero, so at round 0 it IS the lazy rule (copy the last
bus's price), and training has to earn every sat it saves from there.

Run:  uv run python -m learn.change_target            linear and 16x16, squared and pinball
      uv run python -m learn.change_target pinball    one loss
"""
import sys

import numpy as np

from learn.hidden_layers import ON_TIME, ROUNDS, bid_report, forward, loss_and_push, train
from model_a.dataset import load

RUNS = (  # name, hidden layers, clerks per layer, optimizer, learning rate
    ("linear", 0, 0, "gd", 0.1),
    ("hidden 16x16", 2, 16, "adam", 0.003),
)


def main():
    kinds = [sys.argv[1]] if len(sys.argv) > 1 else ["squared", "pinball"]

    X_train, y_train, _ = load("train", era="2026")
    X_val, y_val, _ = load("val", era="2026")
    X_bid, _, meta = load("val", era="2026", keep_empty=True)

    # log_thr_last is column 0. Take it before rescaling: it is what the model's output gets added to.
    last_train, last_val, last_bid = X_train[:, 0], X_val[:, 0], X_bid[:, 0]
    assert np.allclose(last_bid, np.log(meta["thr_last"]))
    change_train, change_val = y_train - last_train, y_val - last_val

    mean = X_train.mean(axis=0)
    spread = X_train.std(axis=0)
    spread[spread == 0] = 1.0
    X_train, X_val, X_bid = ((X - mean) / spread for X in (X_train, X_val, X_bid))
    thr_next = meta["thr_next"]

    print(f"how far the price moves from one bus to the next (log ratio): practice spread {change_train.std():.2f},"
          f" mock-exam spread {change_val.std():.2f}")
    print(f"\nmock exam bids, margin tuned for {ON_TIME:.0%} on time:")
    lazy_cost = bid_report("pay what the last bus cost", meta["thr_last"], thr_next)

    report = (0, 10, 100, 500, 1000, 2000, ROUNDS)
    summary = []
    for name, depth, hidden, optimizer, learning_rate in RUNS:
        for kind in kinds:
            print(f"\n{name}, {kind}, {optimizer} lr {learning_rate}, output starts at zero (= lazy rule)")
            params, val_loss, best_round, how_far = train(
                X_train, change_train, X_val, change_val, hidden, kind, learning_rate=learning_rate,
                optimizer=optimizer, depth=depth, zero_output=True, report=report)
            start_loss = loss_and_push(-change_val, kind)[0]
            layers = "/".join(f"{m:.0%}" for m in how_far)
            print(f"  lowest mock-exam loss {val_loss:.4f} at round {best_round} (round 0: {start_loss:.4f}),"
                  f" layers moved {layers} by then")
            cost = bid_report(f"{name}, {kind}", np.exp(last_bid + forward(params, X_bid)[0]), thr_next)
            summary.append((f"{name}, {kind}", best_round, start_loss, val_loss, cost))

    print(f"\n{'model':26s} {'best round':>10s} {'mock-exam loss':>21s} {'cost':>7s}   vs lazy {lazy_cost:.1f}")
    for label, best_round, start_loss, val_loss, cost in summary:
        print(f"  {label:24s} {best_round:10d}   {start_loss:.4f} -> {val_loss:.4f}  {cost:7.1f}   {cost - lazy_cost:+.1f}")


if __name__ == "__main__":
    main()
