"""Round 8, next block: regime inputs (share of cheap and middle-band blocks over the last 1 and 3 days),
so the model can tell the middle band is gone instead of having to forget it."""
from experiments.common import compare
from model_a.live_model import FEATURES
from model_a.models import lgb_cdf_curve
from model_a.wide import REGIME_NAMES

S = (0, 1, 2)
compare({
    "cdf hl14 live inputs": lgb_cdf_curve(half_life_days=14, features=FEATURES, seeds=S),
    "cdf hl14 live + regime": lgb_cdf_curve(half_life_days=14, features=FEATURES + REGIME_NAMES, seeds=S),
    "cdf hl28 live + regime": lgb_cdf_curve(half_life_days=28, features=FEATURES + REGIME_NAMES, seeds=S),
    "cdf no decay, live + regime": lgb_cdf_curve(half_life_days=None, features=FEATURES + REGIME_NAMES, seeds=S),
}, horizon=1, tag="h1_round8")
