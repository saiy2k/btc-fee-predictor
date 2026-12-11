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


def test_zero_output_starts_at_zero_and_every_layer_still_learns():
    # A silent output layer blocks the blame to the hidden layers for one round only.
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 2))
    y = np.abs(X[:, 0])
    _, _, best_round, _ = train(X, y, X, -y, hidden=8, kind="squared", rounds=50, zero_output=True)
    assert best_round == 0        # mock-exam answers are -y, so the all-zero start is the best it ever gets
    _, best, _, how_far = train(X, y, X, y, hidden=8, kind="squared", rounds=1500, zero_output=True)
    assert best < 0.01
    assert min(how_far) > 0.2


def test_depth_zero_is_a_straight_line():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 3))
    y = 2 * X[:, 0] - X[:, 1] + 3
    params, best, _, _ = train(X, y, X, y, hidden=0, kind="squared", rounds=1000, optimizer="gd",
                               depth=0, zero_output=True)
    assert len(params) == 1
    assert params[0][0][:, 0] == pytest.approx([2, -1, 0], abs=1e-3)
    assert params[0][1][0] == pytest.approx(3, abs=1e-3)
