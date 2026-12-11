import numpy as np
import pytest

from learn.hidden_layers import backward, forward, init, loss_and_push, train


@pytest.mark.parametrize("kind", ["squared", "pinball"])
def test_backprop_matches_nudging_each_knob(kind):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 5))
    y = rng.normal(size=40)
    params = init([5, 4, 3, 1], rng)

    def loss():
        return loss_and_push(forward(params, X)[0] - y, kind)[0]

    guess, seen = forward(params, X)
    grads = backward(params, seen, loss_and_push(guess - y, kind)[1])

    eps = 1e-6
    for (W, b), (gW, gb) in zip(params, grads):
        for knob, slope in ((W, gW), (b, gb)):
            for idx in np.ndindex(knob.shape):
                keep = knob[idx]
                knob[idx] = keep + eps
                up = loss()
                knob[idx] = keep - eps
                down = loss()
                knob[idx] = keep
                assert (up - down) / (2 * eps) == pytest.approx(slope[idx], abs=1e-6)


def test_relu_silences_negative_inputs():
    params = [[np.array([[1.0, -1.0]]), np.zeros(2)], [np.array([[1.0], [1.0]]), np.zeros(1)]]
    guess, seen = forward(params, np.array([[2.0], [-3.0]]))
    assert seen[1].tolist() == [[2.0, 0.0], [0.0, 3.0]]
    assert guess.tolist() == [2.0, 3.0]


def test_hidden_layers_learn_a_bend_a_straight_line_cannot():
    # y = |x|: a V shape. The best straight line still scores about 0.36 (the variance of |x|).
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 2))
    y = np.abs(X[:, 0])
    params, best, _, how_far = train(X, y, X, y, hidden=8, kind="squared", rounds=1500)
    assert best < 0.01
    assert min(how_far) > 0.2     # every layer learned, not just the output
