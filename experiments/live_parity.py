"""Live/training parity check (docs/training-log.md).

For blocks the collector saw live on 8-9 December, rebuild Model A's inputs the way the live adapter does
(the collector's own block rows, johoe rows up to the moment it first saw the block) and compare them with
the training table. Run: uv run python -m experiments.live_parity
"""
import sqlite3, json, numpy as np, pandas as pd, pyarrow.parquet as pq
from live.model_a_adapter import history_from
from model_a.wide import live_inputs, load_wide
from model_a.live_model import FEATURES
from core.features import MissingInput
con = sqlite3.connect("live/bids.sqlite"); con.row_factory = sqlite3.Row
blocks = [dict(r) for r in con.execute("select * from blocks order by height")]
byh = {b["height"]: b for b in blocks}
wide = load_wide(unseal=True).set_index("height")
snaps = pq.read_table("data/processed/mempool_snapshots.parquet", columns=["taken_at","vsize_by_bucket"],
                      filters=[("taken_at", ">=", 1796700000)]).to_pandas()
diffs, n, miss = [], 0, {}
for b in blocks:
    h0 = b["height"]
    if b["first_seen"] is None or h0 not in wide.index: continue
    win = [byh.get(h) for h in range(h0 - 19, h0 + 1)]
    if any(w is None for w in win): continue
    fs = b["first_seen"]
    s = snaps[(snaps.taken_at > fs - 7200) & (snaps.taken_at <= fs)]
    rows = [[int(t), [], list(v), []] for t, v in zip(s.taken_at, s.vsize_by_bucket)]
    try:
        hist = history_from(win, rows, fs)
        r = live_inputs(hist, h0)
    except MissingInput as e:
        miss[str(e)] = miss.get(str(e), 0) + 1; continue
    w = wide.loc[h0]
    diffs.append({f: r[f] - w[f] for f in FEATURES}); n += 1
d = pd.DataFrame(diffs)
print("blocks compared", n, "skipped", miss)
print(d.abs().describe().T[["mean","50%","max"]].sort_values("mean", ascending=False).head(15).to_string())
print("share of blocks where log_thr_last differs:", (d.log_thr_last.abs() > 1e-6).mean())
