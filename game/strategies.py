"""Fixed strategies for the score-spread check.

`Immediate` and `RuleBased` are the two leaderboard baselines from PLAN.md
section 5. The others are deliberately naive: they stand in for the mistakes
an agent might make, so the spread check can show how far apart plausible
contestants land.
"""

from __future__ import annotations

from game.sim import INPUT_VB, Observation


def worth_moving(obs: Observation, feerate: float) -> list[int]:
    """UTXOs whose value exceeds the fee for their own input."""
    return [u for u, v in obs.unspent.items() if v > INPUT_VB * feerate]


def quantile(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, round(p * (len(s) - 1))))]


class Immediate:
    """Migrate everything at block 0 at a next-block bid; bump if it gets stuck."""

    def __init__(self, margin: float = 1.2):
        self.margin = margin

    def act(self, obs: Observation) -> dict:
        latest = obs.levels[-1]
        if obs.step == 0:
            bid = self.margin * max(obs.levels[-3:])
            utxos = worth_moving(obs, bid)
            return {"type": "submit", "utxos": utxos, "feerate": bid} if utxos else {"type": "wait"}
        for tx_id, tx in obs.pending.items():
            stuck = obs.step - tx.submitted_at >= 3 or obs.blocks_left <= 10
            if stuck and self.margin * latest > tx.feerate:
                return {"type": "bump", "tx": tx_id, "feerate": self.margin * latest}
        return {"type": "wait"}


class RuleBased:
    """Wait for fees to dip below a recent low; accept more as the deadline nears."""

    def __init__(self, margin: float = 1.15, lookback: int = 144):
        self.margin = margin
        self.lookback = lookback

    def act(self, obs: Observation) -> dict:
        latest = obs.levels[-1]
        for tx_id, tx in obs.pending.items():
            stuck = obs.step - tx.submitted_at >= 6 or obs.blocks_left <= 10
            if stuck and self.margin * latest > tx.feerate:
                return {"type": "bump", "tx": tx_id, "feerate": self.margin * latest}
        if obs.pending or not obs.unspent:
            return {"type": "wait"}
        elapsed = 1 - obs.blocks_left / (obs.step + obs.blocks_left)
        accept_below = quantile(obs.levels[-self.lookback:], 0.10 + 0.90 * elapsed ** 2)
        if latest <= accept_below or obs.blocks_left <= 3:
            bid = self.margin * latest
            utxos = worth_moving(obs, bid)
            if utxos:
                return {"type": "submit", "utxos": utxos, "feerate": bid}
        return {"type": "wait"}


class Overpay:
    """Pay three times the going rate at block 0 and never look again."""

    def __init__(self, multiple: float = 3.0):
        self.multiple = multiple

    def act(self, obs: Observation) -> dict:
        if obs.step == 0:
            bid = self.multiple * obs.levels[-1]
            utxos = worth_moving(obs, bid)
            if utxos:
                return {"type": "submit", "utxos": utxos, "feerate": bid}
        return {"type": "wait"}


class PanicLate:
    """Do nothing until five blocks remain, then pay double and keep bumping."""

    def __init__(self, start: int = 5, multiple: float = 2.0):
        self.start = start
        self.multiple = multiple

    def act(self, obs: Observation) -> dict:
        latest = obs.levels[-1]
        if obs.blocks_left > self.start:
            return {"type": "wait"}
        for tx_id, tx in obs.pending.items():
            if self.multiple * latest > tx.feerate:
                return {"type": "bump", "tx": tx_id, "feerate": self.multiple * latest}
        if not obs.pending and obs.unspent:
            bid = self.multiple * latest
            utxos = worth_moving(obs, bid)
            if utxos:
                return {"type": "submit", "utxos": utxos, "feerate": bid}
        return {"type": "wait"}


class Trickle:
    """Ten UTXOs every ten blocks at a thin margin, never bumping."""

    def __init__(self, batch: int = 10, every: int = 10, margin: float = 1.05):
        self.batch = batch
        self.every = every
        self.margin = margin

    def act(self, obs: Observation) -> dict:
        if obs.step % self.every == 0 and obs.unspent:
            bid = self.margin * obs.levels[-1]
            good = set(worth_moving(obs, bid))
            utxos = sorted(good, key=lambda u: -obs.unspent[u])[: self.batch]
            if utxos:
                return {"type": "submit", "utxos": utxos, "feerate": bid}
        return {"type": "wait"}


class NeverMigrate:
    def act(self, obs: Observation) -> dict:
        return {"type": "wait"}


ALL = {
    "immediate": Immediate,
    "rule_based": RuleBased,
    "overpay_3x": Overpay,
    "panic_late": PanicLate,
    "trickle": Trickle,
    "never": NeverMigrate,
}
