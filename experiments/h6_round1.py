"""Horizon 6, round 1: confirm within 6 blocks, weekly retraining. The rule to beat is "lowest of the last 6 x margin"."""
import numpy as np

from experiments.common import compare
from model_a.live_model import FEATURES
from model_a.models import GRID, lgb_cdf_curve

FINE = np.unique(np.round(np.concatenate([GRID, np.linspace(0.1, 0.2, 101)]), 9))   # finer where the cheap camp sits
S = (0, 1, 2)
if __name__ == "__main__":
    compare({
        "cdf hl14 live inputs": lgb_cdf_curve(half_life_days=14, features=FEATURES, seeds=S),
        "cdf hl4 live inputs": lgb_cdf_curve(half_life_days=4, features=FEATURES, seeds=S),
        "cdf hl4 live inputs, fine grid": lgb_cdf_curve(half_life_days=4, features=FEATURES, seeds=S, grid=FINE),
    }, horizon=6, tag="h6_round1")
