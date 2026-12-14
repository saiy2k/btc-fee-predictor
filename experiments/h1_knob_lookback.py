"""Frozen next-block model on the dev weeks: how many past days should the daily knob look at?
Also saves the run for the write-up's breakdowns (experiments/results/h1_frozen_dev.pkl)."""
import pickle

from experiments.common import RESULTS
from experiments.final_contestants import H1, STEP_DAYS
from model_a.walkforward import DEV, margin_bids, rehonest, run, summary
from model_a.wide import load_wide

df = load_wide()
res = {"model": run(H1["Model A, next block"], 1, df, step_days=STEP_DAYS), "rule": run(margin_bids("thr_last"), 1, df)}
for name, r in res.items():
    for lb in (1, 2, 3, 5, 7):
        s = summary(rehonest(r, lb), DEV)
        print(f"{name:6s} look back {lb} days: honest on time {s['honest_on_time']:.3f}, cost {s['honest_cost']:.1f}, "
              f"at exactly 76%: {s['honest_at_76']:.1f}")
RESULTS.mkdir(exist_ok=True)
with open(RESULTS / "h1_frozen_dev.pkl", "wb") as f:
    pickle.dump({k: (v.drop(columns=["_honest_curve"]), ) for k, v in res.items()}, f)
