"""THE ONE LOOK at the sealed test (15 November - 8 December 2026). Run once, at the end.

Every contestant runs exactly as on the dev weeks: walk forward through the test weeks, training only on
rows whose answers were known before each step, with the knob re-set daily from the previous 3 days for
the honest score. Nothing here is tuned on the test weeks; the contestants and their settings were
frozen on the dev weeks (docs/training-log.md).

    uv run python -m experiments.final_verdict
"""
import json
import sys

from experiments.final_contestants import H1, H6, STEP_DAYS
from model_a.walkforward import (BASELINES, TEST, TEST_END, TEST_WEEKS, bootstrap_vs, margin_bids, report, run,
                                 summary)
from model_a.wide import load_wide
from experiments.common import RESULTS

if "--i-know-this-is-the-one-look" not in sys.argv:
    sys.exit("This opens the sealed test. Pass --i-know-this-is-the-one-look to run it.")

df = load_wide(unseal=True)
out = {}
for horizon, models, rules in ((1, H1, ("last block", "average of 6")), (6, H6, ("lowest of 6", "last block", "average of 6"))):
    results = {r: run(margin_bids(BASELINES[r]), horizon, df, weeks=TEST_WEEKS, end_ts=TEST_END) for r in rules}
    for name, m in models.items():
        results[name] = run(m, horizon, df, weeks=TEST_WEEKS, end_ts=TEST_END, step_days=STEP_DAYS)
    print(f"\n=== SEALED TEST, horizon {horizon}: 15 Nov - 8 Dec (W8-W11), cost in sats at 76% on time ===")
    report(results, ref=rules[0], main=TEST, side=())
    for name in models:
        b = bootstrap_vs(results[name], results[rules[0]], weeks=TEST)
        print(f"  {name} vs {rules[0]}: cheaper in {b['p_a_cheaper']:.0%} of day-resamples, "
              f"{b['rel_mean']:+.1%} (90% {b['rel_lo']:+.1%} .. {b['rel_hi']:+.1%})")
    out[f"h{horizon}"] = {name: {"test": summary(res, TEST),
                                 "weeks": res.drop(columns=["_bid", "_thr", "_ts", "_honest", "_honest_curve"]).to_dict("records")}
                          for name, res in results.items()}
RESULTS.mkdir(exist_ok=True)
(RESULTS / "final_verdict.json").write_text(json.dumps(out, indent=1, default=float))
