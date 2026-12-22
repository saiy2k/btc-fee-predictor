"""Duel policies: turn a CDF model's curve into one bid per block so that, over a window, we are on
time at least as often as an opponent while paying less (docs/beat-mempool-core-log.md).

Both put a price on being late and take the cheapest bid worth it at that price. They differ in how they
set the price: `Duel` is a knob that only reacts to the on-time score so far; `Race` plans for the end of
a race of known length, on both counts (run log, section 19).

The replays here mirror live/contestants.py: at tip t the policy only knows the outcomes of tips
whose k following blocks had arrived (s + k <= t), never the current one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from live.scorer import TX_VSIZE


@dataclass(frozen=True)
class Duel:
    kappa0: float = 4.0       # price on being on time, in units of the model's own 90% bid
    eta: float = 0.3          # how hard each matured block moves kappa
    eps: float = 0.01         # the lead (per block) we aim to keep over the opponent's on-time count
    clip: float = 3.0         # kappa stays within kappa0 x e^(+-clip)
    scale: str = "self_g90"   # see scale_of: "opp", "opp^a", "one" or "self_g90"


def g_at(grid: np.ndarray, F: np.ndarray, p: float) -> np.ndarray:
    """Per row: cheapest grid bid with chance at least p (top of the grid if none)."""
    ok = F >= p
    j = np.where(ok.any(axis=1), ok.argmax(axis=1), len(grid) - 1)
    return grid[j]


def scale_of(name: str, g90: float, opp: float) -> float:
    """lam's unit: "opp" the opponent's quote, "opp^a" that quote to the power a (0 < a < 1 sits between
    "opp" and "one"), "one" 1 sat/vB, "self_g90" our own 90% bid. A missing quote falls back to g90."""
    o = opp if np.isfinite(opp) else g90
    if name.startswith("opp^"):
        return float(o) ** float(name[4:])
    return {"self_g90": g90, "opp": o, "one": 1.0}[name]


def replay(grid: np.ndarray, F: np.ndarray, opp: np.ndarray, thr: np.ndarray, heights: np.ndarray, k: int,
           pol: Duel) -> dict:
    """Run the policy through tips in height order. thr is the lowest threshold of the next k blocks (NaN if
    unknown: such a tip is bid but never scored, like a live bid whose window has a raw-only block)."""
    order = np.argsort(heights)
    grid = np.asarray(grid)
    bids = np.full(len(heights), np.nan)
    kap = np.full(len(heights), np.nan)
    g90 = g_at(grid, F, 0.9)
    n = s = 0
    pending: list[int] = []          # tips bid but not yet matured, in height order
    for i in order:
        h = heights[i]
        still = []
        for j in pending:              # tip j matures once block j + k is known, i.e. before tip h if j + k <= h
            if heights[j] + k <= h:
                if np.isfinite(thr[j]) and np.isfinite(opp[j]):
                    n += 1
                    s += int(bids[j] >= thr[j]) - int(opp[j] >= thr[j])
            else:
                still.append(j)
        pending = still
        e = float(np.clip(pol.eta * (pol.eps * n - s), -pol.clip, pol.clip))
        kappa = pol.kappa0 * math.exp(e)
        scale = scale_of(pol.scale, g90[i], opp[i])
        lam = kappa * scale
        bids[i] = grid[int(np.argmin(grid - lam * F[i]))]
        kap[i] = kappa
        pending.append(i)
    return {"bid": bids, "kappa": kap}


def compare(bid: np.ndarray, opp: np.ndarray, thr: np.ndarray) -> dict:
    """Head to head on the tips where both bids and the outcome exist."""
    ok = np.isfinite(bid) & np.isfinite(opp) & np.isfinite(thr)
    b, o, t = bid[ok], opp[ok], thr[ok]
    ours, theirs = int((b >= t).sum()), int((o >= t).sum())
    return {"n": int(ok.sum()), "ours_on": ours, "opp_on": theirs, "lead": ours - theirs,
            "ours_cost": float(b.mean() * TX_VSIZE), "opp_cost": float(o.mean() * TX_VSIZE),
            "saving": float(1 - b.mean() / o.mean()), "wins": bool(ours >= theirs and b.mean() < o.mean())}


def hindsight_lam(grid: np.ndarray, F: np.ndarray, thr: np.ndarray, on_needed: int) -> float:
    """Smallest fixed lam (no controller) whose bids reach `on_needed` on-time bids: the best a constant
    knob could have done with hindsight, as a yardstick for the controller."""
    lo, hi = -8.0, 10.0
    for _ in range(50):
        mid = (lo + hi) / 2
        b = grid[np.argmin(grid[None, :] - math.exp(mid) * F, axis=1)]
        if int((b >= thr).sum()) >= on_needed:
            hi = mid
        else:
            lo = mid
    return math.exp(hi)


# --- Race: plan for the end --------------------------------------------------------------------------------

PRICES = np.exp(np.linspace(math.log(0.1), math.log(300), 81))     # what a whole unit of on-time chance may cost


@dataclass(frozen=True)
class Race:
    """At every tip, for each price: look at the recent tips, work out how the race would end at that price, and
    bid at the one with the best chance of ending on time at least as often as the opponent *and* cheaper. When
    the saving is safe it buys reliability with it; when the saving is thin it stops overpaying for a lead."""
    power: float = 0.5        # prices are in units of the opponent's quote ** power
    half: float = 150.0       # a recent tip's weight halves every `half` blocks
    back: int = 600           # and tips older than this are forgotten
    shrink: float = 200.0     # the model's own error on recent tips counts in full only with many more tips than this
    taste: float = 0.15       # a saving of 100% is worth this much win chance: it decides once the win is safe
    lead_noise: float = 1.0   # the on-time score's variance, in units of k x independent blocks' (history: about 1)
    cost_noise: float = 6.0   # costs come in stretches, so their variance counts this many times
    risks: tuple = (0.0,)     # the risk weights the plan may choose from (see `outlook`); (0.0,): none


def chance_at(grid: np.ndarray, F: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per tip, the curve's chance that a bid of q is on time."""
    return F[np.arange(len(q)), np.clip(np.searchsorted(grid, np.asarray(q) + 1e-9, side="right") - 1, 0, None)]


def outlook(grid: np.ndarray, F: np.ndarray, q: np.ndarray, power: float, risks: tuple = (0.0,)) -> tuple[np.ndarray, np.ndarray]:
    """For every tip (row) and way of bidding (column: each of PRICES at the first risk weight, then at the next, ...):
    our bid, and our chance of being on time less the opponent's.

    At risk weight a, a chance we give up against the opponent counts 1 + a times and one we gain 1 - a times. Both
    make the score swing by luck, so with a above 0 we stray from the opponent only where it is worth the swing."""
    q = np.asarray(q, dtype=float)
    lam = PRICES[None, :] * q[:, None] ** power
    ahead = F - chance_at(grid, F, q)[:, None]
    bids, lead = np.empty((len(q), len(risks), len(PRICES))), np.empty((len(q), len(risks), len(PRICES)))
    for r, a in enumerate(risks):
        worth = ahead - a * np.abs(ahead)
        for lo in range(0, len(q), 200):
            s = slice(lo, lo + 200)
            j = np.argmin(grid[None, None, :] - lam[s, :, None] * worth[s, None, :], axis=2)
            bids[s, r], lead[s, r] = grid[j], np.take_along_axis(ahead[s], j, axis=1)
    return bids.reshape(len(q), -1), lead.reshape(len(q), -1)


def way(i: int, risks: tuple) -> tuple[float, float]:
    """(price, risk weight) of column i of `outlook`."""
    return float(PRICES[i % len(PRICES)]), float(risks[i // len(PRICES)])


def _log_chance(z: np.ndarray) -> np.ndarray:
    """log P(a standard normal is below z), also far in the tail."""
    z = np.clip(np.asarray(z, dtype=float), -1e6, 8)
    near = np.log([0.5 * math.erfc(-v / math.sqrt(2)) for v in np.maximum(z, -6)])
    far = np.minimum(z, -6)
    return np.where(z > -6, near, -far**2 / 2 - np.log(-far) - 0.5 * math.log(2 * math.pi))


def plan(pol: Race, k: int, bids: np.ndarray, lead: np.ndarray, quotes: np.ndarray, thr: np.ndarray, age: np.ndarray,
         left: float, S: float, saved: float, quoted: float, waiting: int, waiting_lead: float) -> tuple[int, dict]:
    """Which way to bid now: (column of `outlook`, what it expects).

    Rows of bids and lead (see `outlook`), quotes, thr (NaN while unknown) and age (blocks ago) are the recent tips,
    this one included (age 0). left: blocks left in the race, this one included. So far in the race: S, our on-time
    count less theirs; saved and quoted, the sums of (their quote - our bid) and of their quotes over every tip bid;
    waiting bids have no outcome yet and are expected to add waiting_lead to S."""
    per_lead, per_saving, spread, swing, quote = prospects(pol, bids, lead, quotes, thr, age)
    return choose(pol, k, per_lead, per_saving, spread, swing, quote, left, S, saved, quoted, waiting, waiting_lead)


def prospects(pol: Race, bids: np.ndarray, lead: np.ndarray, quotes: np.ndarray, thr: np.ndarray, age: np.ndarray) -> tuple:
    """What a block like the recent ones brings, for every way of bidding: (lead, saving, how often the score moves,
    the saving's variance, the opponent's quote). The first half of `plan`: nothing here depends on the score."""
    w = 0.5 ** (np.asarray(age, dtype=float) / pol.half)
    known = np.isfinite(thr)
    real = (bids[known] >= thr[known, None]).astype(float) - (quotes[known] >= thr[known])[:, None]
    error = (w[known] @ (real - lead[known])) / (w[known].sum() + pol.shrink)      # the model's, at each price
    w = w / w.sum()
    saving = quotes[:, None] - bids
    per_lead, per_saving, quote = w @ lead + error, w @ saving, float(w @ quotes)
    spread = np.maximum(w @ np.abs(lead), 0.01)           # a tip moves the score only if one of us is late
    return per_lead, per_saving, spread, w @ (saving - per_saving) ** 2, quote


def choose(pol: Race, k: int, per_lead: np.ndarray, per_saving: np.ndarray, spread: np.ndarray, swing: np.ndarray, quote: float,
           left: float, S: float, saved: float, quoted: float, waiting: int, waiting_lead: float) -> tuple[int, dict]:
    """The second half of `plan`: the way of bidding that ends best from the score so far."""
    end_lead = S + waiting_lead + left * per_lead
    end_saved = saved + left * per_saving
    z_lead = (end_lead + 0.5) / np.sqrt(pol.lead_noise * k * (left + waiting) * spread + 0.25)   # k: neighbours share blocks
    z_saved = end_saved / np.sqrt(left * (pol.cost_noise * swing + (0.02 * quote) ** 2))
    log_win = _log_chance(z_lead) + _log_chance(z_saved)
    share = end_saved / (quoted + left * quote)
    # The log keeps a losing race a race: near a sure win it counts like the chance itself, but when the chance is
    # small it outweighs the taste for saving, which would otherwise make the contestant give up and bid the minimum.
    i = int(np.argmax(log_win + pol.taste * share))
    return i, {"win": float(np.exp(log_win[i])), "end_lead": float(end_lead[i]), "end_saving": float(share[i])}


def replay_race(pol: Race, k: int, grid: np.ndarray, F: np.ndarray, opp: np.ndarray, thr: np.ndarray, heights: np.ndarray,
                left: np.ndarray, first: int = 0, tables: tuple | None = None) -> np.ndarray:
    """Race bids on the tips from position `first` on (in height order); the ones before are only looked back on.
    left: blocks left in the race at each tip. Tips without a quote are not bid (NaN)."""
    bids, lead = tables or outlook(grid, F, np.where(np.isfinite(opp), opp, 1.0), pol.power, pol.risks)
    out = np.full(len(opp), np.nan)
    S = saved = quoted = 0.0
    waiting: list[tuple[int, int]] = []
    has = np.isfinite(opp)
    for i in range(first, len(opp)):
        still = []
        for j, l in waiting:
            if heights[j] + k > heights[i]:
                still.append((j, l))
            elif np.isfinite(thr[j]):
                S += float(out[j] >= thr[j]) - float(opp[j] >= thr[j])
        waiting = still
        if not has[i]:
            continue
        rows = np.arange(max(0, i - pol.back), i + 1)
        rows = rows[has[rows]]
        seen = np.where(heights[rows] + k <= heights[i], thr[rows], np.nan)
        l, _ = plan(pol, k, bids[rows], lead[rows], opp[rows], seen, i - rows, float(left[i]), S, saved, quoted,
                    len(waiting), sum(lead[j, m] for j, m in waiting))
        out[i] = bids[i, l]
        saved += opp[i] - out[i]
        quoted += opp[i]
        waiting.append((i, l))
    return out


# --- Rolling: a race with no end ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Rolling(Race):
    """A race whose finish line keeps moving: at every tip it is `ahead` blocks away, and only the bids on the last
    `memory` blocks count as the score so far. So the bids stay steady instead of buying a lead first and spending
    it at the end, and there is no end after which the plan has nothing left to plan for."""
    memory: int = 432         # blocks of our own bids that count as the score so far (0: the score is ignored)
    ahead: float = 432.0      # blocks to plan for, this one included


def replay_rolling(pol: Rolling, k: int, grid: np.ndarray, F: np.ndarray, opp: np.ndarray, thr: np.ndarray, heights: np.ndarray,
                   first: int = 0, tables: tuple | None = None, seen: list | None = None) -> np.ndarray:
    """Rolling bids on the tips from position `first` on, as replay_race. `seen`: the output of `prospects` at every tip
    (None where there is no quote), which settings that differ only in memory, ahead, taste or the noises share."""
    bids, lead = tables or outlook(grid, F, np.where(np.isfinite(opp), opp, 1.0), pol.power, pol.risks)
    seen = seen or prospects_of(pol, k, bids, lead, opp, thr, heights, first)
    out, expects = np.full(len(opp), np.nan), np.zeros(len(opp))
    real, saving = np.zeros(len(opp)), np.zeros(len(opp))
    has, known = np.isfinite(opp), np.isfinite(thr)
    for i in range(first, len(opp)):
        if not has[i]:
            continue
        j = np.arange(max(first, i - pol.memory), i)
        j = j[has[j] & (heights[j] >= heights[i] - pol.memory)]
        done = heights[j] + k <= heights[i]
        wait = j[~done]
        l, _ = choose(pol, k, *seen[i], pol.ahead, float(real[j[done & known[j]]].sum()), float(saving[j].sum()),
                      float(opp[j].sum()), len(wait), float(expects[wait].sum()))
        out[i], expects[i] = bids[i, l], lead[i, l]
        real[i] = float(out[i] >= thr[i]) - float(opp[i] >= thr[i])
        saving[i] = opp[i] - out[i]
    return out


def prospects_of(pol: Race, k: int, bids: np.ndarray, lead: np.ndarray, opp: np.ndarray, thr: np.ndarray, heights: np.ndarray,
                 first: int = 0) -> list:
    """`prospects` at every tip from position `first` on, from what was known when it was bid."""
    has, out = np.isfinite(opp), [None] * len(opp)
    for i in range(first, len(opp)):
        if has[i]:
            rows = np.arange(max(0, i - pol.back), i + 1)
            rows = rows[has[rows]]
            out[i] = prospects(pol, bids[rows], lead[rows], opp[rows], np.where(heights[rows] + k <= heights[i], thr[rows], np.nan),
                               i - rows)
    return out
