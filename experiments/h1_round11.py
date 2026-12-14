"""Round 11, next block (daily retraining): more random bids per training row, more seeds,
and a fast + slow memory mix (half-lives 4 and 14 averaged)."""
from experiments.common import compare
from model_a.live_model import FEATURES
from model_a.models import lgb_cdf_curve, mix

S = (0, 1, 2)
compare({
    "cdf hl4, 24 bids per row": lgb_cdf_curve(half_life_days=4, features=FEATURES, seeds=S, per_row=24),
    "cdf hl4 + hl14 mix": mix(lgb_cdf_curve(half_life_days=4, features=FEATURES, seeds=S),
                              lgb_cdf_curve(half_life_days=14, features=FEATURES, seeds=S)),
}, horizon=1, tag="h1_round11", step_days=1)
