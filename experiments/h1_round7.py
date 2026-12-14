"""Round 7, next block: add the projected-queue inputs (cutoff 5/10/20 minutes ahead, 2+ and 5+ arrival rates)."""
from experiments.common import compare
from model_a.live_model import FEATURES
from model_a.models import lgb_cdf_curve
from model_a.wide import QUEUE_NAMES

S = (0, 1, 2)
compare({
    "cdf hl14 live inputs": lgb_cdf_curve(half_life_days=14, features=FEATURES, seeds=S),
    "cdf hl14 live inputs + queue": lgb_cdf_curve(half_life_days=14, features=FEATURES + QUEUE_NAMES, seeds=S),
}, horizon=1, tag="h1_round7")
