"""Model A against mempool.space and Bitcoin Core, on blocks the live board already scored.

The live board (main checkout's collector, then this run's) logged mempool.space's fastestFee and hourFee
and Bitcoin Core's estimates from tip 979,275 (8 December). Their past bids can't be replayed, but
these tips fall inside the after-the-test window, where Model A and the rules were already walked
forward (experiments/post_test.py, saved bids in experiments/results/post_test.pkl). So on the tips both
have, everyone can be scored against the same threshold: the repaired one the models are scored on.
The live board's own thresholds match it on 92% of these tips; the rest were repaired later.

mempool.space and Core have no knob: each lands wherever it lands. Model A and the rule are shown twice:
at 76%, and with their knob set (with hindsight, over these same tips) to match each estimator's own
on-time rate, so cost is compared at equal reliability.

    uv run python -m experiments.external_replay
"""
import json
import pickle
import sqlite3

import numpy as np
import pandas as pd

from core.cost import TX_VSIZE
from experiments.common import RESULTS
from model_a.walkforward import _subset, tune
from model_a.wide import load_wide

DB = "live/bids.sqlite"
SETS = {1: ("Model A, next block", "last block", "last bus × margin",
            ["mempool.space/fastestFee", "mempool.space/fastestFee-integer"]),
        6: ("Model A, within 6", "lowest of 6", "lowest of 6 × margin",
            ["mempool.space/hourFee", "bitcoin-core/target-6"])}


def main():
    df = load_wide(unseal=True).query("era == '2026'").drop_duplicates("timestamp")
    ts_to_height = df.set_index("timestamp")["height"]
    with open(RESULTS / "post_test.pkl", "rb") as f:
        runs = pickle.load(f)
    con = sqlite3.connect(DB)
    out = {}
    for k, (model_name, rule_name, rule_label, externals) in SETS.items():
        model, rule = runs[k][model_name], runs[k][rule_name]
        S, ts, _, thr = model.attrs["stacked"]
        R = rule.attrs["stacked"][0]
        post = np.flatnonzero(np.repeat(model.week.to_numpy(), model.n.to_numpy()) == "post")
        heights = ts_to_height.reindex(ts[post]).to_numpy().astype(int)
        q = pd.read_sql(
            f"select tip_height, contestant, bid_feerate from bids where horizon_k = ? and status = 'on_time' "
            f"and bid_feerate is not null and contestant in ({','.join('?' * len(externals))})",
            con, params=(k, *externals))
        wide = q.pivot_table(index="tip_height", columns="contestant", values="bid_feerate", aggfunc="first")
        shared = np.isin(heights, wide.dropna().index.to_numpy())
        rows = post[shared]
        h = heights[shared]
        t = thr[rows]
        m, r = _subset(S, rows), _subset(R, rows)

        def at(bids, target):
            b = bids.at(tune(bids, t, target))
            return {"on_time": float(np.mean(b >= t)), "cost": float(TX_VSIZE * b.mean())}

        res = {"tips": int(len(rows)), "from": int(h.min()), "to": int(h.max()),
               "Model A at 76%": at(m, 0.76), f"{rule_label} at 76%": at(r, 0.76)}
        print(f"\nwithin {k} block{'s' if k > 1 else ''}: {len(rows)} tips, {h.min()}-{h.max()} (8-10 December)")
        print(f"  {'Model A at 76%':44s} on time {res['Model A at 76%']['on_time']:6.1%}  cost {res['Model A at 76%']['cost']:6.1f}")
        print(f"  {rule_label + ' at 76%':44s} on time {res[rule_label + ' at 76%']['on_time']:6.1%}  cost {res[rule_label + ' at 76%']['cost']:6.1f}")
        for e in externals:
            b = wide.loc[h, e].to_numpy()
            own = {"on_time": float(np.mean(b >= t)), "cost": float(TX_VSIZE * b.mean())}
            ma, ru = at(m, own["on_time"]), at(r, own["on_time"])
            res[e] = {"own": own, "Model A at the same on-time": ma, f"{rule_label} at the same on-time": ru}
            print(f"  {e:44s} on time {own['on_time']:6.1%}  cost {own['cost']:6.1f}   |  at that rate: "
                  f"Model A {ma['cost']:6.1f} ({ma['cost'] / own['cost'] - 1:+.0%}), {rule_label} {ru['cost']:6.1f}")
        out[f"h{k}"] = res
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "external_replay.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
