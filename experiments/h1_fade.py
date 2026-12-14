"""Where does the next-block model save against the rule, and why less in December?
Splits the matched bids by whether the last bus was cheap (< 0.3 sat/vB). Analysis only; nothing is tuned.

    uv run python -m experiments.h1_fade
"""
import pickle, numpy as np, pandas as pd
from model_a.wide import load_wide
from model_a.walkforward import DEV
df = load_wide(unseal=True).query("era == '2026'").drop_duplicates("timestamp").set_index("timestamp")
def rows(res, weeks):
    r = res[res.week.isin(weeks)]
    return pd.DataFrame({"ts": np.concatenate(r._ts.tolist()), "bid": np.concatenate(r._bid.tolist()), "thr": np.concatenate(r._thr.tolist())})
pt = pickle.load(open("experiments/results/post_test.pkl", "rb"))[1]
dv = {k: v[0] for k, v in pickle.load(open("experiments/results/h1_frozen_dev.pkl", "rb")).items()}
for label, model, rule, weeks in (("dev W4-W7", dv["model"], dv["rule"], DEV), ("8-14 Dec", pt["Model A, next block"], pt["last block"], ("post",))):
    m, r = rows(model, weeks), rows(rule, weeks)
    assert (m.ts.values == r.ts.values).all()
    last = df.loc[m.ts, "thr_last"].to_numpy()
    cheap_last, cheap_next = last < 0.3, m.thr.to_numpy() < 0.3
    print(f"\n{label}: {len(m)} rows; cheap share last {cheap_last.mean():.0%}, next {cheap_next.mean():.0%}; "
          f"cheap->cheap {np.mean(cheap_next[cheap_last]):.0%}, dear->cheap {np.mean(cheap_next[~cheap_last]):.0%}")
    for name, mask in (("last cheap", cheap_last), ("last dear", ~cheap_last)):
        for who, x in (("model", m), ("rule", r)):
            b, t = x.bid.to_numpy()[mask], x.thr.to_numpy()[mask]
            print(f"  {name:10s} {who:5s} n {mask.sum():4d} on time {np.mean(b >= t):.0%} cost {140*b.mean():6.1f} "
                  f"share of all cost {140*b.sum()/ (140*x.bid.sum()):.0%}  median bid {np.median(b):.3f}")
    # where the model saves: cost difference by cell
    d = 140*(m.bid.to_numpy() - r.bid.to_numpy())
    for name, mask in (("last cheap", cheap_last), ("last dear", ~cheap_last)):
        print(f"  model minus rule, {name}: {d[mask].sum()/len(d):+.1f} sats per row of the window")
