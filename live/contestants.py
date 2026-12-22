"""Model contestants for the duels with mempool.space and Bitcoin Core (docs/beat-mempool-core-log.md).

`live/contestants.json` lists the contestants and `models/<model>/` holds each model (meta.json and
seed*.txt, retrained daily). Both are re-read at a block whenever their files have changed, so a
retrained model or a new contestant joins on the next block without restarting the collector.

A model answers, for every bid g on its grid, "what is the chance F(g) that g is on time within k
blocks?". Two optional steps sharpen that curve: "formula": w averages it with the queue formula's
(model_a/queue_formula.py, weight w), and "stage2" corrects it with mempool.space's projected blocks
(true: models/stage2_h{k}.json, fitted on the model alone; "q": models/stage2q_h{k}.json, fitted on the
model mixed with the formula; "b": stage2b_h{k}.json, the same with the bucket shares the file carries).
"average": [{...}, {...}] averages the curves of several such sets of steps.
A contestant turns the curve into one bid with a policy:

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
* "race": plan for a finish line at `end`, on time and on cost, from the score since `start` (Race in
  model_a/duel_policy.py). For a race with an end: after it, the plan has one block left at every tip.
* "rolling": the race plan with a finish line that is always `ahead` blocks away and a score that covers the bids on
  the last `memory` blocks (Rolling in model_a/duel_policy.py). For bidding without an end.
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
    """(meta, boosters) for models/<name>/, reloaded when meta.json changes (it is written last). If the new files
    cannot be read, the last good model keeps bidding."""
    import lightgbm as lgb
    d = MODELS / name
    hit = _model_cache.get(name)
    try:
        m = (d / "meta.json").stat().st_mtime
        if hit is None or hit[0] != m:
            meta = json.loads((d / "meta.json").read_text())
            hit = _model_cache[name] = (m, meta, [lgb.Booster(model_file=str(d / f)) for f in meta["seed_files"]])
    except Exception as e:
        if hit is None:
            raise
        print(f"models/{name}: cannot load the new files, still using {hit[1].get('version')}: {e!r}", flush=True)
    return hit[1], hit[2]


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
    """models/stage2{kind}_h{k}.json, reloaded when it changes (model_a/stage2_live.py writes it). If the new file
    cannot be read, the last good one stays in use."""
    from model_a import stage2
    path = MODELS / f"stage2{kind}_h{k}.json"
    hit = _stage2_cache.get(path.name)
    try:
        m = path.stat().st_mtime
        if hit is None or hit[0] != m:
            hit = _stage2_cache[path.name] = (m, stage2.Saved(json.loads(path.read_text())))
    except Exception as e:
        if hit is None:
            raise
        print(f"models/{path.name}: cannot load the new file, still using {hit[1].info.get('version')}: {e!r}", flush=True)
    return hit[1]


def sharpen(F: np.ndarray, grid: np.ndarray, k: int, x, kind: str = "") -> tuple[np.ndarray, str]:
    """Stage 2 on top of stage 1, from mempool.space's projected blocks as fetched at this tip. If they are missing
    or incomplete, stage 1's chances as they are."""
    from model_a import stage2
    snap = x.snapshot or {}
    proj = stage2.projected(snap.get("mempool_blocks"), snap.get("johoe"))
    if proj is None:
        return F, "skipped: no complete projection"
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


_outlooks: dict[tuple[int, float, tuple], tuple | None] = {}


def outlook_of(con: sqlite3.Connection, bid_id: int, grid: np.ndarray, power: float, risks: tuple = (0.0,)) -> tuple | None:
    """(the opponent's quote, our bid and our expected lead for every way of bidding) at a past tip, from the curve
    logged with that bid. None if it has none (a fallback) or an old grid. Kept in memory: a logged bid never changes."""
    from model_a.duel_policy import outlook
    key = (bid_id, power, risks)
    if key not in _outlooks:
        if len(_outlooks) > 30_000:
            _outlooks.clear()
        raw = json.loads(con.execute("select raw_response from bids where id = ?", (bid_id,)).fetchone()[0])
        F, q = raw.get("F"), raw.get("opp_quote")
        if F is None or q is None or len(F) != len(grid):
            _outlooks[key] = None
        else:
            bids, lead = outlook(grid, np.array([F], dtype=float), np.array([q], dtype=float), power, risks)
            _outlooks[key] = (float(q), bids[0], lead[0])
    return _outlooks[key]


def recent_tips(con: sqlite3.Connection, names: list[str], k: int, tip: int, grid: np.ndarray, pol) -> list[tuple]:
    """The last pol.back tips before this one that a `names` contestant bid with a curve, oldest first:
    (height, the lowest threshold within k blocks or NaN while unknown, quote, our bids, expected leads)."""
    rows = con.execute(f"""
        select b.id, b.tip_height, b.contestant, s.min_threshold from bids b left join scores s on s.bid_id = b.id
        where b.contestant in ({",".join("?" * len(names))}) and b.horizon_k = ? and b.status = 'on_time'
              and b.tip_height >= ? and b.tip_height < ?
    """, (*names, k, tip - pol.back, tip)).fetchall()
    out: dict[int, tuple] = {}
    for bid_id, height, name, low in sorted(rows, key=lambda r: (r[1], names.index(r[2]))):
        if height not in out and (seen := outlook_of(con, bid_id, grid, pol.power, pol.risks)) is not None:
            out[height] = (height, math.nan if low is None else low, *seen)
    return list(out.values())


def race_so_far(con: sqlite3.Connection, me: str, opponent: str, k: int, start: float, first_tip: int = 0) -> dict:
    """The race since `start`, from height `first_tip` on, over the tips both bid: S, our on-time count less theirs;
    saved and quoted, the sums of (their quote - our bid) and of their quotes; how many bids still wait for their
    blocks, and the lead those expect."""
    rows = con.execute("""
        select m.bid_feerate, o.bid_feerate, sm.on_time - so.on_time, case when sm.bid_id is null then m.raw_response end
        from bids m join bids o on o.tip_hash = m.tip_hash and o.contestant = ? and o.horizon_k = m.horizon_k
        left join scores sm on sm.bid_id = m.id left join scores so on so.bid_id = o.id
        where m.contestant = ? and m.horizon_k = ? and m.bid_at >= ? and m.tip_height >= ?
              and m.status = 'on_time' and o.status = 'on_time'
    """, (opponent, me, k, start, first_tip)).fetchall()
    waiting = [json.loads(r[3]).get("expected_lead", 0.0) for r in rows if r[2] is None and r[3]]
    return {"S": int(sum(r[2] for r in rows if r[2] is not None)), "saved": float(sum(r[1] - r[0] for r in rows)),
            "quoted": float(sum(r[1] for r in rows)), "waiting": len(waiting), "waiting_lead": float(sum(waiting))}


def race_bid(con: sqlite3.Connection, spec: dict, k: int, tip: int, now: float, grid: np.ndarray, F: np.ndarray,
             q: float) -> tuple[float, dict]:
    """(bid, what to log) for a "race" or "rolling" contestant at this tip."""
    from model_a.duel_policy import Race, Rolling, chance_at, outlook, plan, way
    p = spec["policy"]
    kind = Rolling if p["type"] == "rolling" else Race
    pol = kind(**{f: type(getattr(kind, f))(p[f]) for f in kind.__dataclass_fields__ if f in p})
    past = recent_tips(con, p["lookback"], k, tip, grid, pol)
    bids, lead = outlook(grid, F[None], np.array([q]), pol.power, pol.risks)
    if kind is Rolling:
        state, left = race_so_far(con, spec["name"], p["opponent"], k, 0.0, tip - pol.memory), pol.ahead
    else:
        state, left = race_so_far(con, spec["name"], p["opponent"], k, float(p["start"])), max((float(p["end"]) - now) / 600, 1.0)
    i, expects = plan(pol, k, np.vstack([r[3] for r in past] + [bids]), np.vstack([r[4] for r in past] + [lead]),
                      np.array([r[2] for r in past] + [q]), np.array([r[1] for r in past] + [math.nan]),
                      np.array([tip - r[0] for r in past] + [0]), left, **state)
    price, risk = way(i, pol.risks)
    log = {**{n: round(v, 4) for n, v in {**state, **expects}.items()}, "left": round(left, 1), "looked_back": len(past),
           "opp_quote": q, "expected_lead": round(float(lead[0, i]), 4),
           "opp_chance": round(float(chance_at(grid, F[None], np.array([q]))[0]), 4),
           "lam": round(price * q ** pol.power, 5), "risk": risk}
    return float(bids[0, i]), log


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
    fee figures are still raw on mempool.space), a contestant with an opponent bids that opponent's own quote: that
    block is then a tie, so no block is skipped and none is won by the fallback."""
    try:
        return model_bid(spec, x, con)
    except Exception as e:
        pol = spec["policy"]
        q = opp_quote(x, pol["opponent"]) if "opponent" in pol else None
        if q is None:
            raise
        return q, json.dumps({"fallback": "opponent quote", "error": repr(e)})


def sharpened(steps: dict, F: np.ndarray, grid: np.ndarray, k: int, x) -> tuple[np.ndarray, dict]:
    """Stage 1's curve F after a contestant's own steps ("formula", "stage2", or the "average" of several such sets of
    steps), and what to log about them."""
    raw: dict = {}
    if steps.get("average"):
        parts = [sharpened(part, F, grid, k, x) for part in steps["average"]]
        raw["stage2_version"] = [log.get("stage2_version") for _, log in parts]
        return np.mean([curve for curve, _ in parts], axis=0), raw
    kind = "" if steps.get("stage2") is True else steps.get("stage2")
    if steps.get("formula"):
        from model_a import queue_formula
        shares = None if kind is None else stage2_model(k, kind).shares
        F = queue_formula.mix(F[None], model_inputs(x)["_queue"][None], grid, k, float(steps["formula"]), shares)[0]
        raw["formula"] = steps["formula"]
    if kind is not None:
        raw["F1"] = [round(float(v), 4) for v in F]
        F, raw["stage2_version"] = sharpen(F, grid, k, x, kind)
    return F, raw


def model_bid(spec: dict, x, con: sqlite3.Connection | None) -> tuple[float, str]:
    meta, grid, F = curve(spec["model"], x)
    pol = spec["policy"]
    k = int(meta["horizon"])
    F, steps = sharpened(spec, F, grid, k, x)
    raw: dict = {"model_version": meta["version"], **steps}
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
    elif pol["type"] in ("race", "rolling"):
        if con is None:
            raise ValueError(f"{pol['type']} policy needs the database")
        q = opp_quote(x, pol["opponent"])
        if q is None:
            raise ValueError("no quote from the opponent")
        g, log = race_bid(con, spec, k, x.tip_height, x.first_seen, grid, F, q)
        raw.update(log)
    else:
        raise ValueError(f"unknown policy {pol['type']}")
    if pol["type"] in ("race", "rolling"):
        j = int(np.searchsorted(grid, g))
    else:
        j = int(np.argmin(grid - lam * F))
        raw["lam"] = round(lam, 5)
    raw.update({"chance_on_time": round(float(F[j]), 4),
                "snapshot_at": model_inputs(x)["_snapshot_at"],
                "F": [round(float(v), 4) for v in F]})
    return float(grid[j]), json.dumps(raw)
