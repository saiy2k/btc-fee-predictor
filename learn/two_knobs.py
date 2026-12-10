import numpy as np

# Same three examples: what the last bus cost, and what the next bus actually cost.
x = np.array([1.0, 2.0, 0.5])
y = np.array([0.7, 1.6, 0.4])

w = 1.5              # knob 1: multiplies the last bus's price
b = 0.0              # knob 2: the bias, added to every guess
learning_rate = 0.1

for round_number in range(301):
    # 1. Guess
    guess = w * x + b

    # 2. Measure how wrong
    miss = guess - y
    loss = np.mean(miss ** 2)

    if round_number in (0, 1, 2, 3, 5, 10, 25, 50, 100, 200, 300):
        print(f"round {round_number:3d}: w = {w:.3f}   b = {b:+.3f}   loss = {loss:.4f}")

    # 3. One slope per knob
    slope_w = np.mean(2 * miss * x)
    slope_b = np.mean(2 * miss)

    # 4. Nudge both knobs at once
    w = w - learning_rate * slope_w
    b = b - learning_rate * slope_b

best_w, best_b = np.polyfit(x, y, 1)
print(f"\nthe exact best knobs, worked out directly: w = {best_w:.3f}   b = {best_b:+.3f}")
