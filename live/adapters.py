"""Contestants of the live fee benchmark.

Each adapter turns the inputs frozen at block N into one bid in sat/vB for a
stated horizon of k blocks. `raw` keeps the untouched quote for audit.

Horizons recorded on Day 0:

* mempool.space fastestFee targets the next block (k = 1). halfHourFee and
  hourFee are named for 30 and 60 minutes, entered as k = 3 and k = 6.
* Bitcoin Core has no 1-block estimate: estimatesmartfee answers a target of 1
  with its 2-block figure (the "1" and "2" entries from Esplora are equal).
  Its shortest entry is therefore k = 2.

Model A joined on 14 December 2026 (live/model_a_adapter.py), with the last-block rule at a
matched margin as its direct rival.

From 14 December 2026 (docs/beat-mempool-core-log.md): Bitcoin Core's target 3 is entered at k = 3,
the duel contestants come from live/contestants.json (live/contestants.py) and are re-read at every
block, and the external quotes are asked for a second time about a minute after the block
(REQUOTES, contestant names ending in "@60s"), to check that a quote taken a few seconds after a
block is not stale.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable

from live import contestants, model_a_adapter


@dataclass
class Inputs:
    tip_height: int
    tip_hash: str
    thresholds: list[float]        # last blocks up to and including the tip, oldest first
    quotes: dict[str, str | None]  # raw text per source, None if the fetch failed
    snapshot: dict[str, str | None]
    blocks: list[dict] = field(default_factory=list)  # collector's block rows up to the tip, oldest first
    johoe_2h: str | None = None    # johoe's whole 2-hour feed as fetched at bid time
    first_seen: float | None = None
    con: Any = None                # the collector's database, for policies that follow a duel's matured outcomes


@dataclass
class Adapter:
    contestant: str
    version: str
    horizon_k: int
    bid: Callable[[Inputs], tuple[float, str]]  # -> (sat/vB, raw quote)


def levels(x: Inputs) -> list[float]:
    """Recent thresholds, skipping empty blocks (their threshold is infinite)."""
    return [t for t in x.thresholds if math.isfinite(t)]


def last_block(x: Inputs) -> tuple[float, str]:
    seen = levels(x)
    if not seen:
        raise ValueError("no recent block with transactions")
    return seen[-1], json.dumps(seen[-1:])


def average_6(x: Inputs) -> tuple[float, str]:
    recent = levels(x)[-6:]
    if len(recent) < 6:
        raise ValueError("fewer than 6 recent blocks on record")
    return sum(recent) / 6, json.dumps(recent)


def from_quote(source: str, key: str) -> Callable[[Inputs], tuple[float, str]]:
    def bid(x: Inputs) -> tuple[float, str]:
        raw = x.quotes.get(source)
        if raw is None:
            raise ValueError(f"no quote from {source}")
        return float(json.loads(raw)[key]), raw
    return bid


def model_a(k: int) -> Callable[[Inputs], tuple[float, str]]:
    def bid(x: Inputs) -> tuple[float, str]:
        if x.johoe_2h is None or x.first_seen is None:
            raise ValueError("no johoe feed or first-seen time")
        return model_a_adapter.model_bid(x.blocks, x.johoe_2h, x.first_seen, x.tip_height, k)
    return bid


def last_block_margin(x: Inputs) -> tuple[float, str]:
    bid, raw = last_block(x)
    m = model_a_adapter.rival_margin(1)
    return bid * m, json.dumps({"last": json.loads(raw), "margin": m})


def lowest_6_margin(x: Inputs) -> tuple[float, str]:
    recent = levels(x)[-6:]
    if len(recent) < 6:
        raise ValueError("fewer than 6 recent blocks on record")
    m = model_a_adapter.rival_margin(6)
    return min(recent) * m, json.dumps({"last6": recent, "margin": m})


ADAPTERS = [
    Adapter("baseline/last-block", "v1", 1, last_block),
    Adapter("baseline/average-6", "v1", 1, average_6),
    Adapter("mempool.space/fastestFee", "fees/precise", 1, from_quote("mempool_precise", "fastestFee")),
    Adapter("mempool.space/fastestFee-integer", "fees/recommended", 1, from_quote("mempool_recommended", "fastestFee")),
    Adapter("mempool.space/halfHourFee", "fees/precise", 3, from_quote("mempool_precise", "halfHourFee")),
    Adapter("mempool.space/hourFee", "fees/precise", 6, from_quote("mempool_precise", "hourFee")),
    Adapter("bitcoin-core/target-2", "esplora fee-estimates", 2, from_quote("core", "2")),
    Adapter("bitcoin-core/target-6", "esplora fee-estimates", 6, from_quote("core", "6")),
    Adapter("bitcoin-core/target-3", "esplora fee-estimates", 3, from_quote("core", "3")),
]
if model_a_adapter.model_version(1) != "missing":
    ADAPTERS += [
        Adapter("model-a/cdf-h1", model_a_adapter.model_version(1), 1, model_a(1)),
        # The rule Model A has to beat, with its margin set on the same days as Model A's knob.
        Adapter("baseline/last-block-x-margin", f"{model_a_adapter.model_version(1)} m="
                f"{model_a_adapter.rival_margin(1):.3f}", 1, last_block_margin),
    ]
if model_a_adapter.model_version(6) != "missing":
    ADAPTERS += [
        Adapter("model-a/cdf-h6", model_a_adapter.model_version(6), 6, model_a(6)),
        Adapter("baseline/lowest-6-x-margin", f"{model_a_adapter.model_version(6)} m="
                f"{model_a_adapter.rival_margin(6):.3f}", 6, lowest_6_margin),
    ]

# The duel opponents asked again about a minute after the block (collector.REQUOTE_AFTER).
REQUOTES = [
    Adapter(f"{a.contestant}@60s", a.version, a.horizon_k, a.bid) for a in ADAPTERS
    if a.contestant in ("mempool.space/fastestFee", "mempool.space/fastestFee-integer", "mempool.space/halfHourFee",
                        "bitcoin-core/target-2", "bitcoin-core/target-3")
]


def model_contestant(spec: dict) -> Adapter:
    meta, _ = contestants.model(spec["model"])
    return Adapter(spec["name"], f"{meta['version']}|{spec.get('tag', 'v1')}", int(meta["horizon"]),
                   lambda x, spec=spec: contestants.bid(spec, x, x.con))


def current() -> list[Adapter]:
    """Every contestant for this block: the fixed ones, then the duel contestants as the JSON lists them now."""
    out = list(ADAPTERS)
    for spec in contestants.specs():
        try:
            out.append(model_contestant(spec))
        except Exception as e:   # a missing or half-written model skips one block, never stops the collector
            print(f"  contestant {spec.get('name')} unavailable: {e!r}", flush=True)
    return out


MAX_HORIZON = 6   # the longest horizon any contestant uses; reorganisations rescore this far back
