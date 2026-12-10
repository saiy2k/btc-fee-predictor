import numpy as np

# Three past examples: what the last bus cost, and what the next bus actually cost.
x = np.array([1.0, 2.0, 0.5])
y = np.array([0.7, 1.6, 0.4])

w = 1.5              # the one knob, starting from a guess
learning_rate = 0.1  # how big a nudge to give it each round

for round_number in range(31):
    # 1. Guess
    guess = w * x

    # 2. Measure how wrong: the average of the squared misses (the loss)
    miss = guess - y
    loss = np.mean(miss ** 2)

    if round_number <= 5 or round_number % 5 == 0:
        print(f"round {round_number:2d}: w = {w:.3f}   loss = {loss:.4f}")

    # 3. Which way to turn the knob, and how hard (the slope of the loss)
    slope = np.mean(2 * miss * x)

    # 4. Nudge the knob the other way, a little
    w = w - learning_rate * slope

best = np.sum(x * y) / np.sum(x * x)
print(f"\nthe exact best w, worked out directly: {best:.3f}")
