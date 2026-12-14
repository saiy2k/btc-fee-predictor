"""Horizon 6, round 2: daily retraining, 4-day half-life (the next-block settings), fine grid in the cheap camp."""
from experiments.common import compare
from experiments.h6_round1 import FINE, S
from model_a.live_model import FEATURES
from model_a.models import lgb_cdf_curve

compare({
    "cdf hl4 live inputs, fine grid, daily": lgb_cdf_curve(half_life_days=4, features=FEATURES, seeds=S, grid=FINE),
}, horizon=6, tag="h6_round2", step_days=1)
