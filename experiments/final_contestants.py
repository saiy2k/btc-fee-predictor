"""The contestants frozen on the dev weeks for the one look at the sealed test (experiments/final_verdict.py).

Chosen in docs/training-log.md sections 11-12: the CDF curve on the 22 core inputs plus the queue physics a
2-hour feed allows, a 4-day half-life, retrained every day, three seeds averaged. Do not change these after
the sealed test has been opened.
"""
from experiments.h6_round1 import FINE
from model_a.live_model import FEATURES
from model_a.models import lgb_cdf_curve

S = (0, 1, 2)
STEP_DAYS = 1
H1 = {"Model A, next block": lgb_cdf_curve(half_life_days=4, features=FEATURES, seeds=S)}
H6 = {"Model A, within 6": lgb_cdf_curve(half_life_days=4, features=FEATURES, seeds=S, grid=FINE)}
