"""The hand-written numpy network on the rolling-week scoreboard (it was one contestant in the rules of
this run, but had only ever been scored on the old fixed split).

Three versions: as it was (all 2026 rows weighed equally, retrained weekly); with Model A's recipe
(4-day half-life, retrained daily); and doing Model A's job (the on-time chance of every candidate bid,
4-day half-life, retrained weekly). Dev weeks only; the sealed test is not opened again.

    uv run python -m experiments.numpy_net
"""
from experiments.common import compare
import sys

from model_a.models import numpy_net_cdf, numpy_net_margin

if __name__ == "__main__" and "curve" in sys.argv:
    compare({"numpy net curve, weekly hl4": numpy_net_cdf(learning_rate=0.01, rounds=3000)}, horizon=1,
            tag="numpy_net_curve")
elif __name__ == "__main__":
    compare({"numpy net, weekly": numpy_net_margin(name="numpy net, weekly")}, horizon=1, tag="numpy_net_weekly")
    compare({"numpy net, daily, 4-day half-life": numpy_net_margin(half_life_days=4, window_days=60,
                                                                    name="numpy net, daily hl4")},
            horizon=1, tag="numpy_net_daily", step_days=1)
