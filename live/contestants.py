"""Model contestants for the duels with mempool.space and Bitcoin Core (docs/beat-mempool-core-log.md).

`live/contestants.json` lists the contestants and `models/<model>/` holds each model (meta.json and
seed*.txt, retrained daily). Both are re-read at a block whenever their files have changed, so a
retrained model or a new contestant joins on the next block without restarting the collector.

A model answers, for every bid g on its grid, "what is the chance F(g) that g is on time within k
blocks?". Two optional steps sharpen that curve: "formula": w averages it with the queue formula's
(model_a/queue_formula.py, weight w), and "stage2" corrects it with mempool.space's projected blocks
(true: models/stage2_h{k}.json, fitted on the model alone; "q": models/stage2q_h{k}.json, fitted on the
model mixed with the formula). A contestant turns the curve into one bid with a policy:

* "lam": bid the grid point that minimises g - lam x F(g). lam, the price put on being on time
  (sat/vB per unit of chance), is fixed in the JSON.
* "duel": the same rule, with lam = kappa x scale.
  - scale sets lam's units, so lam follows the fee level: "opp" is the opponent's own quote at this
    block (read from the same frozen quote the opponent bids with), "opp^a" that quote to the power a
    (0 < a < 1: between "opp" and "one"), "self_g90" the cheapest bid the model thinks is on time 90%
    of the time, "one" is 1 sat/vB.
  - kappa follows the duel since `start`. Over the blocks where both our bid and the opponent's are
    scored, S = (our on-time bids) - (theirs). kappa = kappa0 x exp(eta x (eps x n - S)): each block
    where they were on time and we were not raises it, each block the other way round lowers it,
    and it drifts up slowly while S stays below the small lead eps x n we aim for. So the contestant
    pays for reliability when it falls behind its opponent and saves when it is ahead.
  Only facts known at bid time are used: matured outcomes of earlier blocks, never the current one.
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "live" / "contestants.json"
MODELS = ROOT / "models"

_spec_cache: dict = {"mtime": None, "spec": []}
_model_cache: dict[str, tuple[float, dict, list]] = {}
_inputs_cache: dict[str, dict] = {}


def specs() -> list[dict]:
    """The contestant list, re-read when the file changes. A broken file keeps the last good list."""
    try:
        m = SPEC.stat().st_mtime
    except FileNotFoundError:
        return []
    if m != _spec_cache["mtime"]:
        try:
            _spec_cache["spec"] = [c for c in json.loads(SPEC.read_text())["contestants"] if c.get("enabled", True)]
            _spec_cache["mtime"] = m
        except (json.JSONDecodeError, KeyError):
            pass
    return _spec_cache["spec"]


def model(name: str) -> tuple[dict, list]:
    """(meta, boosters) for models/<name>/, reloaded when meta.json changes (it is written last)."""
    import lightgbm as lgb
    d = MODELS / name
    m = (d / "meta.json").stat().st_mtime
    hit = _model_cache.get(name)
    if hit is None or hit[0] != m:
        meta = json.loads((d / "meta.json").read_text())
        boosters = [lgb.Booster(model_file=str(d / f)) for f in meta["seed_files"]]
        _model_cache[name] = (m, meta, boosters)
    return _model_cache[name][1], _model_cache[name][2]


def model_inputs(x) -> dict:
    """The live inputs for this tip, computed once and shared by every contestant."""
    from live.model_a_adapter import history_from
    from model_a import queue_formula
    from model_a.wide import live_inputs
    if x.tip_hash not in _inputs_cache:
        if x.johoe_2h is None or x.first_seen is None:
            raise ValueError("no johoe feed or first-seen time")
        h = history_from(x.blocks, json.loads(x.johoe_2h), x.first_seen)
        row = live_inputs(h, x.tip_height)
        s = h.snapshot_index(x.tip_height)
        row["_snapshot_at"] = int(h.taken_at[s])
        row["_queue"] = queue_formula.levels(h, h.index(x.tip_height), s)
        _inputs_cache.clear()
        _inputs_cache[x.tip_hash] = row
    return _inputs_cache[x.tip_hash]


def curve(name: str, x) -> tuple[dict, np.ndarray, np.ndarray]:
    """(meta, grid, F) for model `name` at this tip."""
    from model_a.live_model import chances
    meta, boosters = model(name)
    row = model_inputs(x)
    X = np.array([[row[f] for f in meta["features"]]], dtype=float)
    grid = np.array(meta["grid"])
    F = chances(boosters, X, np.array([row["log_thr_last"]]), grid)[0]
    return meta, grid, F


_stage2_cache: dict[str, tuple[float, object]] = {}


def stage2_model(k: int, kind: str = ""):
    """models/stage2{kind}_h{k}.json, reloaded when it changes (model_a/stage2_live.py writes it)."""
    from model_a import stage2
    path = MODELS / f"stage2{kind}_h{k}.json"
    m = path.stat().st_mtime
    hit = _stage2_cache.get(path.name)
    if hit is None or hit[0] != m:
        _stage2_cache[path.name] = (m, stage2.Saved(json.loads(path.read_text())))
    return _stage2_cache[path.name][1]


def sharpen(F: np.ndarray, grid: np.ndarray, k: int, x, kind: str = "") -> tuple[np.ndarray, str]:
    """Stage 2 on top of stage 1, from mempool.space's projected blocks as fetched at this tip."""
    from model_a import stage2
    proj = stage2.projected((x.snapshot or {}).get("mempool_blocks"))
    if proj is None:
        raise ValueError("no projected blocks at this tip")
    m = stage2_model(k, kind)
    return stage2.apply(m, F, grid, proj, k, m.landings), m.info["version"]


# Where each opponent's current quote sits in the collector's frozen quotes: (source, key).
OPP_QUOTE = {
    "mempool.space/fastestFee": ("mempool_precise", "fastestFee"),
    "mempool.space/fastestFee-integer": ("mempool_recommended", "fastestFee"),
    "mempool.space/halfHourFee": ("mempool_precise", "halfHourFee"),
    "bitcoin-core/target-2": ("core", "2"),
    "bitcoin-core/target-3": ("core", "3"),
}


def opp_quote(x, opponent: str) -> float | None:
    src, key = OPP_QUOTE[opponent]
    raw = x.quotes.get(src)
    try:
        return float(json.loads(raw)[key]) if raw else None
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def duel_state(con: sqlite3.Connection, me: str, opponent: str, k: int, start: float) -> tuple[int, int]:
    """(n, S) over tips bid since `start` where both bids are scored: S = our on-time count - theirs."""
    r = con.execute("""
        select count(*) as n, coalesce(sum(sm.on_time - so.on_time), 0) as s
        from bids m join scores sm on sm.bid_id = m.id
        join bids o on o.tip_hash = m.tip_hash and o.contestant = ? and o.horizon_k = m.horizon_k
        join scores so on so.bid_id = o.id
        where m.contestant = ? and m.horizon_k = ? and m.bid_at >= ?
    """, (opponent, me, k, start)).fetchone()
    return int(r[0]), int(r[1])


def g_at(grid: np.ndarray, F: np.ndarray, p: float) -> float:
    """Cheapest grid bid with chance at least p (the top of the grid if none)."""
    ok = np.flatnonzero(F >= p)
    return float(grid[ok[0]] if len(ok) else grid[-1])


def scale_of(name: str, g90: float, q: float | None) -> float:
    """lam's unit for a duel policy (module docstring). Without an opponent quote, the model's own 90% bid."""
    base = q if q else g90
    if name.startswith("opp^"):
        return float(base) ** float(name[4:])
    return {"self_g90": g90, "opp": base, "one": 1.0}[name]


def bid(spec: dict, x, con: sqlite3.Connection | None) -> tuple[float, str]:
    """The contestant's bid. If the model cannot bid at this block (most often because the newest block's
    fee figures are still raw on mempool.space), a duel contestant bids its opponent's own quote: that
    block is then a tie, so no block is skipped and none is won by the fallback."""
    try:
        return model_bid(spec, x, con)
    except Exception as e:
        pol = spec["policy"]
        q = opp_quote(x, pol["opponent"]) if pol["type"] == "duel" else None
        if q is None:
            raise
        return q, json.dumps({"fallback": "opponent quote", "error": repr(e)})


def model_bid(spec: dict, x, con: sqlite3.Connection | None) -> tuple[float, str]:
    meta, grid, F = curve(spec["model"], x)
    pol = spec["policy"]
    raw: dict = {"model_version": meta["version"]}
    k = int(meta["horizon"])
    if spec.get("formula"):
        from model_a import queue_formula
        F = queue_formula.mix(F[None], model_inputs(x)["_queue"][None], grid, k, float(spec["formula"]))[0]
        raw["formula"] = spec["formula"]
    if spec.get("stage2"):
        raw["F1"] = [round(float(v), 4) for v in F]
        F, raw["stage2_version"] = sharpen(F, grid, k, x, "" if spec["stage2"] is True else spec["stage2"])
    if pol["type"] == "lam":
        lam = float(pol["lam"])
    elif pol["type"] == "duel":
        if con is None:
            raise ValueError("duel policy needs the database")
        n, s = duel_state(con, spec["name"], pol["opponent"], k, float(pol["start"]))
        expo = float(np.clip(pol["eta"] * (pol["eps"] * n - s), -pol.get("clip", 3.0), pol.get("clip", 3.0)))
        kappa = pol["kappa0"] * math.exp(expo)
        g90 = g_at(grid, F, 0.9)
        q = opp_quote(x, pol["opponent"])
        scale = scale_of(pol.get("scale", "opp"), g90, q)
        lam = kappa * scale
        raw.update({"n": n, "S": s, "kappa": round(kappa, 5), "scale": scale, "opp_quote": q})
    else:
        raise ValueError(f"unknown policy {pol['type']}")
    j = int(np.argmin(grid - lam * F))
    raw.update({"lam": round(lam, 5), "chance_on_time": round(float(F[j]), 4),
                "snapshot_at": model_inputs(x)["_snapshot_at"],
                "F": [round(float(v), 4) for v in F]})
    return float(grid[j]), json.dumps(raw)
