"""Round 5, next block: inputs a live bidder can compute from johoe's 2-hour feed (no 180-minute windows)."""
from core.features import FEATURE_NAMES
from experiments.common import compare
from model_a.models import lgb_cdf_curve
from model_a.wide import PHYSICS_NAMES

LIVE = FEATURE_NAMES + [n for n in PHYSICS_NAMES if not n.endswith("_180")]
S = (0, 1, 2)
compare({
    "cdf hl14 3 seeds, live inputs": lgb_cdf_curve(half_life_days=14, features=LIVE, seeds=S),
    "cdf hl10 3 seeds, live inputs": lgb_cdf_curve(half_life_days=10, features=LIVE, seeds=S),
}, horizon=1, tag="h1_round5")
