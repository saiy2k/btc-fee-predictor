# Beating mempool.space and Bitcoin Core (14 to 21 December 2026)

An autonomous 7-day run: train the fee predictor until its bids beat mempool.space's and Bitcoin Core's fee estimates on live blocks. It started on 14 December 2026 at 07:00 UTC, from the 14 December branch where Model A first beat the simple rules (docs/training-log.md). Every major change is logged here, newest last.

## Where things stand

*Updated as the run goes.*

- **Phase:** improving the models, until 18 December 07:00 UTC. Then everything is frozen and races live until 21 December 07:00 UTC. Those three frozen days are the verdict.
- **Live board:** the five duel contestants bid on every block from block 980,101 (14 December, 07:22 UTC).
- **Best so far (replay of 8 to 10 and 14 December, about 195 blocks per duel):** beats Bitcoin Core's 2- and 3-block estimates by about 25%, and mempool.space's next-block estimate by 5 to 10%. It does not yet beat mempool.space's `halfHourFee` (section 3).

## The rules of this run (agreed before it started)

| Question | Decision |
|---|---|
| What counts as beating them | On new live blocks, our bids, frozen before each block, must **cost less on average and be on time at least as often** as the opponent's, on the same blocks. No tuning with hindsight. |
| Which estimates | **Next block:** mempool.space `fastestFee` (the precise one, and the whole-number one). **Within 2 blocks:** Bitcoin Core's target 2. **Within 3 blocks:** Core's target 3 and mempool.space's `halfHourFee`. Core has no next-block estimate: its target 1 is the same number as target 2. |
| How long | 7 days. Improve until 18 December 07:00 UTC, then freeze and race live for 3 days (about 430 blocks). The frozen days decide. |
| Live collector | Moved from the 14 December run's worktree to this branch, with its whole bid log. |
| Where | Branch `claude/fee-predictor-training-09c4f0`, in a git worktree. Raw data is linked read-only from the main checkout; processed tables are copies. `main` is untouched. Local commits only, nothing pushed. |
| What "on time" means | As before: a bid is on time if it is at or above the lowest threshold of the next k blocks. A block's threshold is the 10th-percentile feerate of what it confirmed. At the end, the verdict is re-checked with a stricter line. |

## A reminder of the game

A block is a bus that leaves about every 10 minutes. Each bus has a cheapest ticket that still got a seat: the block's *threshold*. Right after a bus leaves, every contestant names a price for a ticket on one of the next k buses. It is **on time** if it is at or above the cheapest seat on one of those buses. The **cost** is the bid times 140 vB, one ordinary transaction, in sats.

mempool.space and Bitcoin Core are two well-known ticket advisers. Each gives one price per horizon. Neither can be tuned: each is on time however often it happens to be. So a duel is simple: **on the same buses, were we on time at least as often, and did we pay less?**

## How a duel contestant bids

1. **A model of chances.** For each horizon k (1, 2 or 3 buses) a LightGBM model answers: "if I bid g sat/vB now, what is the chance I'm on time?", for every g on a fine grid. It is retrained every 6 hours on everything known so far. A row 4 days old counts half as much as today's. This is the 14 December run's Model A, extended to 2 and 3 blocks.
2. **A price on lateness.** The contestant picks the cheapest bid worth taking, given a price λ on being on time. A bid that buys a lot of extra chance for a little more money is taken; one that buys little is not.
3. **A knob that watches the duel.** λ is the opponent's current quote times κ. Every bus where the opponent was on time and we were late raises κ. Every bus the other way round lowers it. κ also creeps up slowly while we aren't a little ahead. So the contestant pays for reliability when it falls behind and saves when it is ahead. It only uses buses that have already left, never the one it is bidding for.
4. **A fallback.** If the model can't bid, the contestant bids the opponent's own quote, so that bus is a tie and none is skipped. This happens when a recent block's fee figures are still incomplete on mempool.space.

The opponents are asked twice: a few seconds after each block, at the same moment as our bid, and again about a minute later. The second ask checks that a quote taken just after a block isn't stale.

## Log

### 1. Setup (07:20 UTC)

- This branch starts from the 14 December run's branch (Model A, the rolling scoreboard, the live adapters).
- The live collector was stopped in the old worktree and restarted here at 07:21 UTC. Its bid log was copied whole, and no block was missed. New on the board: Core's target 3, the second ask of every opponent a minute after each block, and the duel contestants, read from `live/contestants.json` at every block so a new contestant or a retrained model joins without a restart.
- `data/refresh.py` pulls new blocks and johoe's mempool log and rebuilds the tables, in about 1.5 minutes. `live/retrain_loop.py` runs it, then retrains the 1-, 2- and 3-block models (`model_a/duel_live.py`), every 6 hours.
- If a fresh block's effective feerates aren't on mempool.space yet, the collector now waits up to 45 seconds before anyone bids. It was missing for 3 of the first 17 blocks today.

### 2. How the opponents have done so far

The live board has kept every quote whole since 8 December, so each estimate can be scored at any horizon. These are all the blocks where they were recorded, before this run's contestants existed (`experiments/opponents.py`):

| Estimate | Horizon | Blocks | On time | Cost (sats) |
|---|---|---|---|---|
| mempool.space `fastestFee` | next block | 215 | 74.9% | 203.6 |
| mempool.space `fastestFee`, whole numbers | next block | 215 | 73.5% | 216.2 |
| Bitcoin Core target 2 | within 2 | 213 | 89.7% | 253.3 |
| Bitcoin Core target 3 | within 3 | 212 | 90.1% | 222.7 |
| mempool.space `halfHourFee` | within 3 | 212 | 83.0% | 130.6 |

Most of these blocks are from 8 to 10 December, an expensive stretch. On 14 December, a cheap stretch, they were far more reliable: Core's target 3 was on time 21 times out of 21 for only 34.7 sats, and `fastestFee` 20 out of 22. How hard a duel is depends on the stretch.

### 3. First replay: three duels won, one lost (07:15 UTC)

The duel contestants were replayed on those same blocks. Each day was bid by a model trained only on what was known before that day began (`experiments/duel_replay.py`). One knob setting, κ starting at 4, is shown here; the sweep tried 36.

| Duel | Opponent: on time, cost | Our contestant: on time, cost | Best fixed knob, with hindsight |
|---|---|---|---|
| `fastestFee`, next block (195 blocks) | 149, 207.6 sats | 150, 196.0 (−6%) | 149, 195.3 (−6%) |
| `fastestFee` whole numbers, next block | 146, 220.4 | 147, 202.7 (−8%) | 146, 185.6 (−16%) |
| Core target 2, within 2 (194) | 175, 260.5 | 175, 198.8 (−24%) | 175, 179.2 (−31%) |
| Core target 3, within 3 (192) | 173, 228.6 | 174, 166.1 (−27%) | 173, 159.8 (−30%) |
| `halfHourFee`, within 3 (192) | 166, 135.1 | 166, 142.6 (+6%) | 166, 148.7 (+10%) |

- Core's estimates are slow and cautious. Our 2- and 3-block contestants match their reliability for about a quarter less.
- `fastestFee` is close: about 6% cheaper, inside the noise of 195 blocks.
- `halfHourFee` wins. Even the best fixed knob, picked with hindsight, pays 10% more for the same reliability. `halfHourFee` and `fastestFee` are built from mempool.space's live picture of the queue, so beating them needs a better read of the queue, not a better knob. That is the next step.
- Using the opponent's current quote as the unit for λ did better than our own 90% bid in most settings. The quote is only used to set how much a unit of on-time chance is worth, not as a prediction of the bus.

### 4. Fewer blocks without a model bid (07:25 UTC)

On 8 to 10 December, 37 of 197 fresh blocks (19%) only had raw feerates on mempool.space when first seen. Their effective feerates usually appear within one or two blocks. The model refused to bid while *any* of the last 12 blocks was in that state, though it only reads the last 6. Each such block would become a fallback tie, which waters down any saving.

- The model now only needs trustworthy figures for the blocks it reads: the last six non-empty blocks, including the tip (`core/features.py`, with its test updated). In training this adds back a few rows that were dropped for a raw block further back.
- The collector now asks again for recent blocks still on raw feerates before the contestants bid, not after.
