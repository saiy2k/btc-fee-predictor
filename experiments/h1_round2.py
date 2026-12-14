"""Round 2, next block: CDF model, finer bid grid, recency half-life, 2023 rows, input sets."""
import numpy as np

from core.features import FEATURE_NAMES
from experiments.common import compare
from model_a.models import GRID, lgb_cdf_curve

FINE = np.unique(np.concatenate([np.exp(np.linspace(np.log(0.1), np.log(60.0), 241)),
                                 np.linspace(0.1, 0.2, 51), [1.0, 1.001, 1.005, 1.01, 1.02, 1.03, 1.05]]))
compare({
    "cdf hl14": lgb_cdf_curve(half_life_days=14),
    "cdf hl14 fine grid": lgb_cdf_curve(half_life_days=14, grid=FINE),
    "cdf hl7 fine grid": lgb_cdf_curve(half_life_days=7, grid=FINE),
    "cdf hl28 fine grid": lgb_cdf_curve(half_life_days=28, grid=FINE),
    "cdf hl14 fine, 2023 x0.1": lgb_cdf_curve(half_life_days=14, grid=FINE, era_2023=0.1),
    "cdf hl14 fine, base 22 inputs": lgb_cdf_curve(half_life_days=14, grid=FINE, features=FEATURE_NAMES),
}, horizon=1, tag="h1_round2")
