"""Round 3, next block: add the queue-physics inputs (model_a/wide.py add_physics)."""
from core.features import FEATURE_NAMES
from experiments.common import compare
from model_a.models import ALL_FEATURES, lgb_cdf_curve
from model_a.wide import PHYSICS_NAMES

compare({
    "cdf hl14 base22": lgb_cdf_curve(half_life_days=14, features=FEATURE_NAMES),
    "cdf hl14 base22+physics": lgb_cdf_curve(half_life_days=14, features=FEATURE_NAMES + PHYSICS_NAMES),
    "cdf hl14 all+physics": lgb_cdf_curve(half_life_days=14, features=ALL_FEATURES + PHYSICS_NAMES),
    "cdf hl7 all+physics": lgb_cdf_curve(half_life_days=7, features=ALL_FEATURES + PHYSICS_NAMES),
}, horizon=1, tag="h1_round3")
