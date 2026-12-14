"""Horizon 6, round 1: confirm within 6 blocks. Baselines include "lowest of the last 6 x margin"."""
import numpy as np

from core.features import FEATURE_NAMES
from experiments.common import compare
from model_a.live_model import FEATURES
from model_a.models import lgb_cdf_curve
from model_a.wide import PHYSICS_NAMES

FINE = np.unique(np.concatenate([np.exp(np.linspace(np.log(0.1), np.log(60.0), 241)), np.linspace(0.1, 0.2, 101),
                                 [1.0, 1.001, 1.005, 1.01, 1.02, 1.03, 1.05]]))
S = (0, 1, 2)
compare({
    "cdf hl14 live inputs": lgb_cdf_curve(half_life_days=14, features=FEATURES, seeds=S),
    "cdf hl14 live inputs, fine grid": lgb_cdf_curve(half_life_days=14, features=FEATURES, seeds=S, grid=FINE),
    "cdf hl14 22+all physics, fine grid": lgb_cdf_curve(half_life_days=14, features=FEATURE_NAMES + PHYSICS_NAMES,
                                                       seeds=S, grid=FINE),
}, horizon=6, tag="h6_round1")
