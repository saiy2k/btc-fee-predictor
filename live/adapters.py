"""Contestants of the live fee benchmark.

Each adapter turns the inputs frozen at block N into one bid in sat/vB for a
stated horizon of k blocks. `raw` keeps the untouched quote for audit.

Horizons recorded on Day 0:

* mempool.space fastestFee targets the next block (k = 1). halfHourFee and
  hourFee are named for 30 and 60 minutes, entered as k = 3 and k = 6.
* Bitcoin Core has no 1-block estimate: estimatesmartfee answers a target of 1
  with its 2-block figure (the "1" and "2" entries from Esplora are equal).
  Its shortest entry is therefore k = 2.

Model A and the language models join here from Day 1.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable


@dataclass
class Inputs:
    tip_height: int
    tip_hash: str
    thresholds: list[float]        # last blocks up to and including the tip, oldest first
    quotes: dict[str, str | None]  # raw text per source, None if the fetch failed
    snapshot: dict[str, str | None]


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


ADAPTERS = [
    Adapter("baseline/last-block", "v1", 1, last_block),
    Adapter("baseline/average-6", "v1", 1, average_6),
    Adapter("mempool.space/fastestFee", "fees/precise", 1, from_quote("mempool_precise", "fastestFee")),
    Adapter("mempool.space/fastestFee-integer", "fees/recommended", 1, from_quote("mempool_recommended", "fastestFee")),
    Adapter("mempool.space/halfHourFee", "fees/precise", 3, from_quote("mempool_precise", "halfHourFee")),
    Adapter("mempool.space/hourFee", "fees/precise", 6, from_quote("mempool_precise", "hourFee")),
    Adapter("bitcoin-core/target-2", "esplora fee-estimates", 2, from_quote("core", "2")),
    Adapter("bitcoin-core/target-6", "esplora fee-estimates", 6, from_quote("core", "6")),
]

MAX_HORIZON = max(a.horizon_k for a in ADAPTERS)
