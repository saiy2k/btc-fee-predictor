"""Train the live CDF models the duel contestants bid with (live/contestants.py).

    uv run python -m model_a.duel_live                 # k = 1, 2, 3 with each one's recipe in LIVE_RECIPES
    uv run python -m model_a.duel_live --k 3

Each model is trained on every label known now, with three seeds, and written to models/cdf_h{k}/:
seed files carry the version in their name and meta.json is written last, so the collector (which
reloads when meta.json changes) never reads a half-written model. Files of older versions are
removed, except the one before, in case the collector is reading it at that moment.

A model only goes live if its data and its chances pass the checks of model_a/gate.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from experiments.opponents import DB, load
from model_a import gate
from model_a.duel import RECIPES, chances, grid_of, known_before, train
from model_a.wide import load_wide

MODELS = Path(__file__).resolve().parent.parent / "models"
LIVE_RECIPES = {1: "r14w_hl8", 2: "r14w_hl8", 3: "r14w_hl8"}   # r14 until 07:57 UTC 14 Dec, then r14w until 08:20 (run log, section 7)
SEEDS = (0, 1, 2)


def curves_of(meta: dict | None, out: Path, recipe_name: str, X: np.ndarray, log_last: np.ndarray) -> np.ndarray | None:
    """The live model's chances on these rows; None if there is none to compare with, or it cannot be read."""
    if meta is None or meta["recipe"] != recipe_name:
        return None
    try:
        live = [lgb.Booster(model_file=str(out / f)) for f in meta["seed_files"]]
    except lgb.basic.LightGBMError:
        return None
    return chances(live, X, log_last, grid_of(RECIPES[recipe_name]))


def build(k: int, recipe_name: str) -> dict:
    rec = RECIPES[recipe_name]
    df = load_wide(unseal=True)
    if rec.get("era"):
        df = df[df.era == rec["era"]]
    newest = int(df.timestamp.max())
    rows = known_before(df, newest + 1, k)
    version = f"cdf-h{k}-{recipe_name}-{time.strftime('%Y%m%d%H%M', time.gmtime(newest))}"
    out = MODELS / f"cdf_h{k}"
    out.mkdir(parents=True, exist_ok=True)
    gate.check_data(rows, k, rec["features"], load(DB).set_index("tip_height")[f"min_next_{k}"])
    boosters = [train(rows, k, rec, newest, s) for s in SEEDS]
    old = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else None
    last = rows.sort_values("timestamp").tail(gate.TIPS)
    X, log_last = last[rec["features"]].to_numpy(), last["log_thr_last"].to_numpy()
    note = gate.check_model(chances(boosters, X, log_last, grid_of(rec)), curves_of(old, out, recipe_name, X, log_last),
                            grid_of(rec), last[f"thr_next{k}"].to_numpy())
    files = [f"{version}-seed{s}.txt" for s in SEEDS]
    for b, name in zip(boosters, files):
        b.save_model(str(out / name))
    meta = {"version": version, "horizon": k, "recipe": recipe_name, "features": rec["features"],
            "grid": grid_of(rec).tolist(), "seed_files": files, "train_rows": len(rows),
            "trained_until": newest, "trained_at": int(time.time()), "half_life_days": rec["half_life"]}
    tmp = out / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(out / "meta.json")
    keep = set(files) | set(old["seed_files"] if old else [])
    for p in out.glob("*-seed*.txt"):
        if p.name not in keep:
            p.unlink()
    return {**meta, "note": note}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=None)
    a = ap.parse_args()
    for k in ([a.k] if a.k else sorted(LIVE_RECIPES)):
        t0 = time.time()
        meta = build(k, LIVE_RECIPES[k])
        print(f"k={k}: {meta['version']}, {meta['train_rows']} rows, {meta['note']}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
