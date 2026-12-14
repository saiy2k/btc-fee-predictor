"""Round 4, next block: base 22 + physics, 3-seed average, small hyperparameter sweep. Honest = daily re-tuned knob."""
from core.features import FEATURE_NAMES
from experiments.common import compare
from model_a.models import lgb_cdf_curve
from model_a.wide import PHYSICS_NAMES

F = FEATURE_NAMES + PHYSICS_NAMES
S = (0, 1, 2)
compare({
    "cdf hl14 3 seeds": lgb_cdf_curve(half_life_days=14, features=F, seeds=S),
    "  leaves 7": lgb_cdf_curve(half_life_days=14, features=F, seeds=S, params={"num_leaves": 7}),
    "  leaves 31": lgb_cdf_curve(half_life_days=14, features=F, seeds=S, params={"num_leaves": 31}),
    "  min leaf 400": lgb_cdf_curve(half_life_days=14, features=F, seeds=S, params={"min_data_in_leaf": 400}),
    "  600 rounds lr .025": lgb_cdf_curve(half_life_days=14, features=F, seeds=S, rounds=600, params={"learning_rate": 0.025}),
    "  hl 21": lgb_cdf_curve(half_life_days=21, features=F, seeds=S),
    "  hl 10": lgb_cdf_curve(half_life_days=10, features=F, seeds=S),
}, horizon=1, tag="h1_round4")
