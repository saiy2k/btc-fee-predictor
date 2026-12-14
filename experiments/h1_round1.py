"""Round 1, next block: first LightGBM contestants with all 58 inputs."""
from experiments.common import compare
from model_a.models import lgb_cdf_curve, lgb_quantile_curve, lgb_quantile_margin

compare({
    "lgb q0.76 x margin": lgb_quantile_margin(0.76),
    "lgb quantile curve": lgb_quantile_curve(),
    "lgb quantile curve, half-life 14d": lgb_quantile_curve(half_life_days=14),
    "lgb cdf curve": lgb_cdf_curve(),
    "lgb cdf curve, half-life 14d": lgb_cdf_curve(half_life_days=14),
}, horizon=1, tag="h1_round1")
