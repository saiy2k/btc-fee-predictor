"""Round 10, next block: daily retraining, half-life 2 and 3 days (does shorter keep paying?)."""
from experiments.common import compare
from model_a.live_model import FEATURES
from model_a.models import lgb_cdf_curve

S = (0, 1, 2)
compare({
    "cdf hl3 live inputs, daily": lgb_cdf_curve(half_life_days=3, features=FEATURES, seeds=S),
    "cdf hl2 live inputs, daily": lgb_cdf_curve(half_life_days=2, features=FEATURES, seeds=S),
}, horizon=1, tag="h1_round10", step_days=1)
