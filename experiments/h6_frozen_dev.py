"""Frozen 6-block model and its rule on the dev weeks, saved for the knob study
(experiments/results/h6_frozen_dev.pkl). Same runs as h6 round 2, nothing new is tuned here."""
import pickle

from experiments.common import RESULTS
from experiments.final_contestants import H6, STEP_DAYS
from model_a.walkforward import DEV, margin_bids, run, summary
from model_a.wide import load_wide

df = load_wide()
res = {"model": run(H6["Model A, within 6"], 6, df, step_days=STEP_DAYS), "rule": run(margin_bids("min6"), 6, df)}
for name, r in res.items():
    print(name, summary(r, DEV))
RESULTS.mkdir(exist_ok=True)
with open(RESULTS / "h6_frozen_dev.pkl", "wb") as f:
    pickle.dump({k: v.drop(columns=["_honest_curve"]) for k, v in res.items()}, f)
