"""Save the Sats: game rules (TECH_DESIGN section 5.2).

Day 0 version. Contestants see block thresholds only; mempool snapshots join
the observation on Day 2. The rules themselves are final:

* One block per step. Block 0 is already mined when the game starts; blocks
  1..deadline are the future. Q-Day falls after block `deadline`.
* A transaction submitted at step i is pending from block i+1 and confirms in
  the first later block whose threshold is at or below its feerate.
* A bump replaces a pending transaction: same UTXOs, higher feerate, higher fee.
* Score = value of confirmed UTXOs minus fees of confirmed transactions.
  Everything unconfirmed at Q-Day is lost.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

OVERHEAD_VB = 11
INPUT_VB = 68
OUTPUT_VB = 43  # one post-quantum destination output


def tx_vsize(n_inputs: int) -> int:
    return OVERHEAD_VB + INPUT_VB * n_inputs + OUTPUT_VB


def tx_fee(n_inputs: int, feerate: float) -> int:
    return math.ceil(tx_vsize(n_inputs) * feerate)


def make_wallet(seed: int = 0, n: int = 100, lo: int = 5_000, hi: int = 500_000) -> list[int]:
    """UTXO values in sats, log-uniform so small and large coins both appear."""
    rng = random.Random(seed)
    return [round(math.exp(rng.uniform(math.log(lo), math.log(hi)))) for _ in range(n)]


@dataclass
class Tx:
    utxos: tuple[int, ...]
    feerate: float
    fee: int
    submitted_at: int
    confirmed_at: int | None = None
    replaced: bool = False

    @property
    def pending(self) -> bool:
        return self.confirmed_at is None and not self.replaced


@dataclass
class Observation:
    step: int
    blocks_left: int
    thresholds: list[float]          # history, then game blocks 0..step (oldest first)
    unspent: dict[int, int]          # utxo id -> sats, not in any live transaction
    pending: dict[int, Tx]           # tx id -> transaction

    @property
    def levels(self) -> list[float]:
        """Visible thresholds without empty blocks, whose threshold is infinite."""
        return [t for t in self.thresholds if math.isfinite(t)]


@dataclass
class Game:
    thresholds: list[float]          # game blocks 0..deadline
    wallet: list[int]
    history: list[float] = field(default_factory=list)   # blocks before block 0
    deadline: int = 100
    step: int = 0
    txs: list[Tx] = field(default_factory=list)
    invalid_actions: int = 0

    def __post_init__(self) -> None:
        assert len(self.thresholds) >= self.deadline + 1

    # --- what a contestant sees -------------------------------------------
    def observe(self) -> Observation:
        used = {u for t in self.txs if not t.replaced for u in t.utxos}
        return Observation(
            step=self.step,
            blocks_left=self.deadline - self.step,
            thresholds=list(self.history) + self.thresholds[: self.step + 1],
            unspent={i: v for i, v in enumerate(self.wallet) if i not in used},
            pending={i: t for i, t in enumerate(self.txs) if t.pending},
        )

    # --- actions ------------------------------------------------------------
    def apply(self, action: dict) -> None:
        kind = action.get("type")
        if kind == "submit":
            utxos = tuple(sorted(set(action["utxos"])))
            free = self.observe().unspent
            if not utxos or any(u not in free for u in utxos) or not 0 < action["feerate"] < math.inf:
                self.invalid_actions += 1
                return
            self.txs.append(Tx(utxos, action["feerate"], tx_fee(len(utxos), action["feerate"]), self.step))
        elif kind == "bump":
            old = self.txs[action["tx"]] if 0 <= action["tx"] < len(self.txs) else None
            if old is None or not old.pending:
                self.invalid_actions += 1
                return
            fee = tx_fee(len(old.utxos), action["feerate"]) if action["feerate"] < math.inf else 0
            if not old.feerate < action["feerate"] < math.inf or fee <= old.fee:
                self.invalid_actions += 1
                return
            old.replaced = True
            self.txs.append(Tx(old.utxos, action["feerate"], fee, self.step))
        elif kind != "wait":
            self.invalid_actions += 1

    def advance(self) -> None:
        """The next block arrives."""
        self.step += 1
        level = self.thresholds[self.step]
        for t in self.txs:
            if t.pending and t.submitted_at < self.step and t.feerate >= level:
                t.confirmed_at = self.step

    @property
    def over(self) -> bool:
        return self.step >= self.deadline

    # --- result -------------------------------------------------------------
    def preserved(self) -> int:
        done = [t for t in self.txs if t.confirmed_at is not None]
        return sum(self.wallet[u] for t in done for u in t.utxos) - sum(t.fee for t in done)


def play(policy, thresholds: list[float], wallet: list[int], history: list[float], deadline: int = 100) -> Game:
    game = Game(thresholds, wallet, history, deadline)
    while not game.over:
        game.apply(policy.act(game.observe()))
        game.advance()
    return game


def oracle_preserved(thresholds: list[float], wallet: list[int], deadline: int = 100) -> tuple[int, int, float]:
    """Hindsight-best result: (sats preserved, block it confirms in, feerate).

    Contestants are price-takers, so nothing beats one transaction at exactly
    the cheapest future block's threshold, holding every UTXO worth more than
    the 68 vbytes it adds.
    """
    block = min(range(1, deadline + 1), key=lambda j: thresholds[j])
    rate = thresholds[block]
    keep = [v for v in wallet if v > INPUT_VB * rate]
    if not keep:
        return 0, block, rate
    return max(0, sum(keep) - tx_fee(len(keep), rate)), block, rate
