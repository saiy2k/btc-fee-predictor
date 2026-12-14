"""Round 6, next block: retrain every day instead of every week (live inputs, 3 seeds)."""
from experiments.common import compare
from model_a.live_model import FEATURES
from model_a.models import lgb_cdf_curve

S = (0, 1, 2)
compare({
    "cdf hl14 live inputs, daily retrain": lgb_cdf_curve(half_life_days=14, features=FEATURES, seeds=S),
    "cdf hl7 live inputs, daily retrain": lgb_cdf_curve(half_life_days=7, features=FEATURES, seeds=S),
}, horizon=1, tag="h1_round6", step_days=1)
