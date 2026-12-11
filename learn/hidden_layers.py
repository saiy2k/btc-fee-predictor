"""Two hidden layers on the same 22 inputs: 22 -> H -> H -> 1, with ReLU, He init and backprop by hand.

The linear warm-ups had one clerk adding up points from 22 clues. Here H clerks each watch
for a pattern and stay silent unless they see it (ReLU), H more combine what those noticed,
and the output adds that up. Same data, rescaling and mock-exam scoring as before.
"moved" is how far each layer's weights have gone from their random start: a layer that
stays near 0% never learned anything, whatever the loss says.

Run:  uv run python -m learn.hidden_layers                  both losses, H = 16, 32, 64
      uv run python -m learn.hidden_layers pinball 32       one loss, one size
"""
import sys

import numpy as np

from model_a.dataset import load
from model_a.evaluate import score, tune_margin

ON_TIME = 0.76
OPTIMIZER = "adam"                              # or "gd": plain gradient descent, as in the warm-ups
LEARNING_RATE = {"gd": 0.1, "adam": 0.003}
ROUNDS = 4000
SEED = 0


def init(sizes, rng):
    """He initialization: small random knobs, scaled by sqrt(2 / inputs) so numbers keep their size through ReLU."""
    return [[rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out)), np.zeros(n_out)]
            for n_in, n_out in zip(sizes[:-1], sizes[1:])]


def forward(params, X):
    """Guess for every row, plus what each layer received (backprop needs those)."""
    a = X
    seen = [a]
    for W, b in params[:-1]:
        a = np.maximum(0.0, a @ W + b)       # ReLU: positives pass, negatives become 0
        seen.append(a)
    W, b = params[-1]
    return (a @ W + b)[:, 0], seen


def loss_and_push(miss, kind):
    """Average score and each row's push (the score's slope at that row's guess). miss = guess - actual."""
    if kind == "squared":
        return float(np.mean(miss ** 2)), 2 * miss
    too_low = miss < 0                       # missed the bus
    loss = float(np.mean(np.where(too_low, -ON_TIME * miss, (1 - ON_TIME) * miss)))
    return loss, np.where(too_low, -ON_TIME, 1 - ON_TIME)


def backward(params, seen, push):
    """Slope for every knob. The output's blame flows back one layer at a time (the chain rule)."""
    g = push[:, None] / len(push)            # blame on each row's guess; / rows because the loss is an average
    grads = [None] * len(params)
    for k in range(len(params) - 1, -1, -1):
        W, _ = params[k]
        a = seen[k]
        grads[k] = [a.T @ g, g.sum(axis=0)]  # each knob's slope: what came in, times the blame that went out
        if k > 0:
            g = (g @ W.T) * (a > 0)          # pass blame back, only through clerks who spoke
    return grads


def adam(params, grads, memory, t, learning_rate, beta1=0.9, beta2=0.999):
    """Adam: each knob remembers its recent pushes, their direction and their typical size, and steps by
    direction / size. Knobs deep inside only ever get faint pushes; dividing by size lets them move anyway."""
    for layer, layer_grads, layer_memory in zip(params, grads, memory):
        for knob, slope, mem in zip(layer, layer_grads, layer_memory):
            mem[0] = beta1 * mem[0] + (1 - beta1) * slope          # average push: keeps rolling the same way
            mem[1] = beta2 * mem[1] + (1 - beta2) * slope ** 2     # average push size (squared)
            direction = mem[0] / (1 - beta1 ** t)                  # early rounds: undo the start at zero
            size = np.sqrt(mem[1] / (1 - beta2 ** t))
            knob -= learning_rate * direction / (size + 1e-8)


def moved(params, start):
    """How far each layer's weights are from their random start, as a share of their starting size.
    A layer that started at zero is measured against the size a He start would have given it."""
    def start_size(W0):
        return np.abs(W0).mean() or np.sqrt(2.0 / W0.shape[0]) * np.sqrt(2.0 / np.pi)
    return [float(np.abs(W - W0).mean() / start_size(W0)) for (W, _), (W0, _) in zip(params, start)]


def train(X, y, X_val, y_val, hidden, kind, rounds=ROUNDS, learning_rate=None, seed=SEED, report=(),
          optimizer=OPTIMIZER, depth=2, zero_output=False):
    """Full-batch training. Keeps the knobs from the round with the lowest mock-exam loss.

    depth is how many hidden layers of `hidden` clerks; 0 is the straight-line model of the warm-ups.
    zero_output starts the output layer at zero, so every guess at round 0 is exactly 0."""
    learning_rate = learning_rate or LEARNING_RATE[optimizer]
    params = init([X.shape[1], *[hidden] * depth, 1], np.random.default_rng(seed))
    if zero_output:
        for knob in params[-1]:
            knob[:] = 0.0
    start = [[W.copy(), b.copy()] for W, b in params]
    memory = [[[np.zeros_like(k), np.zeros_like(k)] for k in layer] for layer in params]
    best_val, best_params, best_round = np.inf, None, 0
    for r in range(rounds + 1):
        guess, seen = forward(params, X)
        loss, push = loss_and_push(guess - y, kind)
        val_loss, _ = loss_and_push(forward(params, X_val)[0] - y_val, kind)
        if val_loss < best_val:
            best_val, best_round = val_loss, r
            best_params = [[W.copy(), b.copy()] for W, b in params]
        if r in report:
            layers = "/".join(f"{m:.0%}" for m in moved(params, start))
            print(f"  round {r:4d}: practice loss = {loss:.4f}   mock-exam loss = {val_loss:.4f}"
                  f"   practice on time = {np.mean(guess >= y):.1%}   moved {layers}")
        grads = backward(params, seen, push)
        if optimizer == "adam":
            adam(params, grads, memory, r + 1, learning_rate)
        else:
            for (W, b), (gW, gb) in zip(params, grads):
                W -= learning_rate * gW
                b -= learning_rate * gb
    return best_params, best_val, best_round, moved(best_params, start)


def bid_report(name, pred, thr_next):
    raw = score(pred, thr_next)
    m = tune_margin(pred, thr_next, target=ON_TIME)
    tuned = score(pred * m, thr_next)
    print(f"  {name:30s} no margin: on time {raw['on_time']:5.1%}  cost {raw['cost_sats']:6.1f}"
          f"   |  margin {m:4.2f}: cost {tuned['cost_sats']:6.1f} sats")
    return tuned["cost_sats"]


def main():
    kinds = [sys.argv[1]] if len(sys.argv) > 1 else ["squared", "pinball"]
    sizes = [int(s) for s in sys.argv[2:]] or [16, 32, 64]

    X_train, y_train, _ = load("train", era="2026")
    X_val, y_val, _ = load("val", era="2026")
    X_bid, _, meta = load("val", era="2026", keep_empty=True)
    mean = X_train.mean(axis=0)
    spread = X_train.std(axis=0)
    spread[spread == 0] = 1.0
    X_train, X_val, X_bid = ((X - mean) / spread for X in (X_train, X_val, X_bid))
    thr_next = meta["thr_next"]

    report = (0, 10, 100, 500, 1000, 2000, ROUNDS)
    results = {}
    for kind in kinds:
        best = None
        for hidden in sizes:
            print(f"\n{kind}, 22 -> {hidden} -> {hidden} -> 1, {OPTIMIZER}")
            params, val_loss, best_round, how_far = train(X_train, y_train, X_val, y_val, hidden, kind,
                                                          report=report)
            layers = "/".join(f"{m:.0%}" for m in how_far)
            print(f"  lowest mock-exam loss {val_loss:.4f} at round {best_round}, layers moved {layers} by then")
            if best is None or val_loss < best[0]:
                best = (val_loss, hidden, params)
        results[kind] = best

    print(f"\nmock exam bids (sizes picked by mock-exam loss; margin tuned for {ON_TIME:.0%} on time):")
    bid_report("pay what the last bus cost", meta["thr_last"], thr_next)
    for kind, (_, hidden, params) in results.items():
        bid_report(f"hidden {hidden}x{hidden}, {kind}", np.exp(forward(params, X_bid)[0]), thr_next)
    print("  linear squared, for reference: 234.3 sats (learn/twenty_two_inputs.py)")


if __name__ == "__main__":
    main()
