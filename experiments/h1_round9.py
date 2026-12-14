"""Round 9, next block: daily retraining with shorter memories (half-life 4 and 7 days), after the review fixes."""
from experiments.common import compare
from model_a.live_model import FEATURES
from model_a.models import lgb_cdf_curve

S = (0, 1, 2)
compare({
    "cdf hl7 live inputs, daily": lgb_cdf_curve(half_life_days=7, features=FEATURES, seeds=S),
    "cdf hl4 live inputs, daily": lgb_cdf_curve(half_life_days=4, features=FEATURES, seeds=S),
}, horizon=1, tag="h1_round9", step_days=1)
