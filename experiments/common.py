"""Shared runner for the experiment scripts: score contestants on the rolling weeks, print, save."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from model_a.walkforward import BASELINES, DEV, bootstrap_vs, margin_bids, report, run, summary
from model_a.wide import load_wide

RESULTS = Path(__file__).parent / "results"


def compare(methods: dict, horizon: int = 1, ref: str | None = None, tag: str = "", df=None, eras=("2026", "2023"),
            step_days: int = 7):
    df = load_wide() if df is None else df
    ref = ref or ("last block" if horizon == 1 else "lowest of 6")
    results = {ref: run(margin_bids(BASELINES[ref]), horizon, df)}
    for name, m in methods.items():
        t0 = time.time()
        results[name] = run(m, horizon, df, eras=eras, step_days=step_days)
        print(f"  {name}: {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    print(f"\nhorizon {horizon}, matched cost in sats at 76% on time (dev = W4-W7, 18 Oct - 14 Nov)")
    table = report(results, ref=ref)
    print("\nday-block bootstrap vs", ref, "(dev weeks)")
    for name, res in results.items():
        if name == ref:
            continue
        b = bootstrap_vs(res, results[ref])
        print(f"  {name:40s} cheaper in {b['p_a_cheaper']:.0%} of resamples, relative {b['rel_mean']:+.1%} "
              f"(90% {b['rel_lo']:+.1%} .. {b['rel_hi']:+.1%})")
    if tag:
        RESULTS.mkdir(exist_ok=True)
        out = {name: {"dev": summary(res, DEV), "weeks": res.drop(columns=["_bid", "_thr", "_ts", "_honest", "_honest_curve"]).to_dict("records")}
               for name, res in results.items()}
        (RESULTS / f"{tag}.json").write_text(json.dumps(out, indent=1, default=float))
    return results, table
