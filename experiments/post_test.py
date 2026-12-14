"""A third look, after the sealed test: 8 December 10:50 UTC to the end of the data (14 December).

These days were not used to choose anything. The frozen contestants run exactly as in the verdict:
retrained every day, with the honest knob set from the previous 3 days. "pre" (the 7 days up to the
end of the sealed data) is there only so the knob has history on the first days; it is not scored.

Also checks a knob-target correction for the next-block model: asking the daily knob for 77.5%
to get a real 76% (dev weeks landed 1.7 points short).

    uv run python -m experiments.post_test
"""
import json
import pickle

import numpy as np

from experiments.common import RESULTS
from experiments.final_contestants import H1, H6, STEP_DAYS
from model_a.walkforward import (BASELINES, DAY, TEST_END, honest_at, honest_bids, margin_bids, outcome, run)
from model_a.wide import load_wide

# weeks run 7 days from their start, so "pre" must start exactly 7 days before "post" or they overlap
WEEKS = [("pre", TEST_END - 7 * DAY), ("post", TEST_END)]
MAIN = ("post",)
TARGETS = (0.76, 0.775)

df = load_wide(unseal=True)
out, saved = {}, {}
for horizon, models, rule in ((1, H1, "last block"), (6, H6, "lowest of 6")):
    results = {rule: run(margin_bids(BASELINES[rule]), horizon, df, weeks=WEEKS)}
    for name, m in models.items():
        results[name] = run(m, horizon, df, weeks=WEEKS, step_days=STEP_DAYS)
    saved[horizon] = {k: v.drop(columns=["_honest_curve"]) for k, v in results.items()}
    print(f"\n=== after the sealed test, horizon {horizon}: 8 Dec 10:50 - 14 Dec ===")
    for name, res in results.items():
        row = res[res.week == "post"].iloc[0]
        stacked, ts, lab, thr = res.attrs["stacked"]
        post = np.repeat(res.week.to_numpy(), res.n.to_numpy()) == "post"
        line = {"rows": int(row.n), "matched_cost": float(row.matched_cost), "honest_at_76": honest_at(res, MAIN)}
        for t in TARGETS:
            h = honest_bids(stacked, ts, lab, thr, t)
            ok = post & np.isfinite(h)
            o = outcome(h[ok], thr[ok])
            line[f"knob_{t}"] = {"on_time": o["on_time"], "cost": o["cost"]}
        out[f"h{horizon}/{name}"] = line
        knobs = "  ".join(f"ask {t:.1%}: {line[f'knob_{t}']['on_time']:.1%} for {line[f'knob_{t}']['cost']:.1f}"
                          for t in TARGETS)
        print(f"{name:22s} rows {line['rows']:4d}  matched {line['matched_cost']:6.1f}  "
              f"honest at 76% {line['honest_at_76']:6.1f}  |  {knobs}")
RESULTS.mkdir(exist_ok=True)
(RESULTS / "post_test.json").write_text(json.dumps(out, indent=1, default=float))
with open(RESULTS / "post_test.pkl", "wb") as f:
    pickle.dump(saved, f)
