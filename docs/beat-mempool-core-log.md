# Beating mempool.space and Bitcoin Core (14 to 21 December 2026)

An autonomous 7-day run: train the fee predictor until its bids beat mempool.space's and Bitcoin Core's fee estimates on live blocks. It started on 14 December 2026 at 07:00 UTC, from the 14 December branch where Model A first beat the simple rules (docs/training-log.md). Every major change is logged here, newest last.

## Where things stand

*Updated as the run goes.*

- **Phase:** finished. The frozen race ran from 18 December 07:00 UTC to 21 December 07:00 UTC, and `final/…` won all five duels (section 44). The branch is merged into `main` (section 45).
- **Live board:** six teams of five duel contestants bid on every block, all on the r14w_hl8 models, retrained every 6 hours. It paused from 08:15 to 09:00 UTC on 21 December for the move to the main checkout (section 45):
  - `duel/…`: the trained model alone (from block 980,101, 14 December 07:22 UTC);
  - `duel2/…`: adds stage 2, which reads mempool.space's projected blocks (from block 980,103);
  - `duel3/…`: averages the model with the queue formula, then applies its own stage 2 (from block 980,267, 15 December, section 18);
  - `duel4/…`: the same chances as `duel3/…`, priced by a plan for the end of the race instead of the knob (from block 980,270, section 19). Its rehearsal race ended when the race started; since then it races in the same three days as `final/…`, for comparison only;
  - `duel5/…`: the average of `duel2/…`'s and `duel3/…`'s chances, and a plan that also chooses how far to stray from the opponent (from block 980,321, section 23);
  - `duel6/…`: `duel5/…` with a queue formula that knows blocks mostly land exactly on 1.0 (from block 980,383, section 25). Best in the tests so far, by a little.
- **Knob of the first three teams:** κ0 4 for the next block, 8 within 2-3 blocks, η 0.4, ε 0.01 (section 9).
- **Running as:** macOS login agents `local.fee-race.collector` and `local.fee-race.retrain`, from the main checkout since 21 December 09:00 UTC (section 45; check with `live/launchd.sh status`).
- **The verdict (21 December, 08:15 UTC):** `final/…` won all five duels over 383 or 384 blocks, 3 to 13 blocks ahead on time and 4 to 27% cheaper. It is narrow against mempool.space's next-block estimate (section 44).
- **Before the race (14 December 07:20 to 18 December 07:00 UTC):** all six teams won all five duels, 10 to 41% cheaper and 3 to 9 blocks ahead on time, over 242 to 506 blocks (table in section 34). The frozen race decides.
- **mempool.space's servers:** some hold only part of the queue or do not answer since 15 December. The collector picks a good one by address (section 22), and since 16 December asks several at once, so a bad connection no longer delays the bids (section 24). It also knows each server's second, newer address, since five of them went silent at the old ones (section 26).
- **The finalist:** `duel6/…`, for all five duels. It was best or within a point of the best in all three comparisons (sections 28, 30 and 31), and a last look changed nothing (section 33). Its copy `final/…` bid for practice from block 980,539, and races since block 980,637 (18 December, 07:01 UTC).
- **Fee figures:** when mempool.space is slow, the models bid on figures rebuilt from the raw block (section 14). Live, these matched mempool.space's own within 0.3% (section 15).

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
4. **A fallback.** If the model can't bid, the contestant bids the opponent's own quote, so that bus is a tie and none is skipped. Until 14 December 12:57 UTC this happened when a recent block's fee figures were still incomplete on mempool.space. Since then the collector rebuilds those figures itself (section 14), and it has not happened again.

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

### 3. First replay: close against mempool.space, far cheaper than Core (07:15 UTC)

The duel contestants were replayed on those same blocks. Each day was bid by a model trained only on what was known before that day began (`experiments/duel_replay.py`, results in `experiments/results/duel_replay_r14.json`). The sweep tried 36 knob settings. One setting is shown for every duel: κ starting at 4, η 0.3, the opponent's quote as the unit, and ε 0 or 0.02 (ε is how far ahead the knob tries to stay; the live contestants use 0.01, in between). The last column is the yardstick: the best fixed price on lateness, picked with hindsight to be on time exactly as often as the opponent.

| Duel (blocks) | Opponent: on time, cost | Ours, ε 0 | Ours, ε 0.02 | Yardstick (hindsight) |
|---|---|---|---|---|
| `fastestFee`, next block (195) | 149, 207.6 sats | 150, 196.0 (−6%) **won** | 152, 209.6 (+1%) | 149, 195.3 (−6%) |
| `fastestFee` whole numbers, next block (195) | 146, 220.4 | 147, 202.7 (−8%) **won** | 151, 216.5 (−2%) **won** | 146, 185.6 (−16%) |
| Core target 2, within 2 (194) | 175, 260.5 | 172, 180.1 (−31%) | 174, 200.1 (−23%) | 175, 179.2 (−31%) |
| Core target 3, within 3 (192) | 173, 228.6 | 168, 152.7 (−33%) | 172, 162.1 (−29%) | 173, 159.8 (−30%) |
| `halfHourFee`, within 3 (192) | 166, 135.1 | 164, 145.5 (+8%) | 166, 155.2 (+15%) | 166, 148.7 (+10%) |

A duel is won only if we are on time at least as often *and* cheaper.

- Core's estimates are slow and cautious. Our 2- and 3-block contestants are about 30% cheaper, but in this replay they ended 1 to 5 blocks short of Core's on-time count, so those duels count as lost. The knob has to lean further towards reliability against Core: the saving is large enough to pay for it.
- `fastestFee` is close: about 6% cheaper at best, inside the noise of 195 blocks.
- `halfHourFee` wins. Even the yardstick pays 10% more for the same reliability. `halfHourFee` and `fastestFee` are built from mempool.space's live picture of the queue, so beating them needs a better read of the queue, not a better knob. That is section 5.
- Using the opponent's current quote as the unit for λ did better than our own 90% bid in most settings. The quote only sets how much a unit of on-time chance is worth. It is not a prediction of the bus.

### 4. Fewer blocks without a model bid (07:25 UTC)

On 8 to 10 December, 37 of 197 fresh blocks (19%) only had raw feerates on mempool.space when first seen. Their effective feerates usually appear within one or two blocks. The model refused to bid while *any* of the last 12 blocks was in that state, though it only reads the last 6. Each such block would become a fallback tie, which waters down any saving.

- The model now only needs trustworthy figures for the blocks it reads: the last six non-empty blocks, including the tip (`core/features.py`, with its test updated). In training this adds back a few rows that were dropped for a raw block further back.
- The collector now asks again for recent blocks still on raw feerates before the contestants bid, not after.

### 5. Reading the queue: stage 2 (07:30 UTC)

mempool.space keeps a live picture of the queue at the bus stop: its *projected blocks*, how the waiting transactions would fill the next few buses if they left right now. Its estimates come from that picture. Our model only saw the queue through johoe's coarse feerate buckets and the last few buses' cheapest seats. The live board has saved mempool.space's projected blocks at every block since 8 December, so they can now be learned from.

What the projected blocks say, over every block since 8 December:

- When the next bus is cheap, its cheapest seat is almost exactly the cheapest seat of the first projected block. The ratio is between 0.996 and 1.084 nine times out of ten, and 1.01 in the middle.
- mempool.space's precise `fastestFee` never went below 1.0 sat/vB, and was exactly 1.0 57% of the time. When the first projected block's median is about 1, `fastestFee` is about that median plus 0.5. On a cheap stretch, when seats go for 0.15, it overpays by design.
- `halfHourFee` is 0.5 on a cheap stretch, and 1.25 when the second projected block's median is 1.

**Stage 2** is a small correction on top of the model's chance curve (`model_a/stage2.py`). It is a logistic regression: a weighted sum of a few inputs, turned into a chance. For a bid g its inputs are:

- the model's own chance for g;
- where g stands against the cheapest seat of the projected next k buses: at least 4% below it, 2% below, at it, 1%, 2%, 4%, 8% or 15% above it (one yes/no input each);
- whether the first projected bus's cheapest seat is at least 0.9 sat/vB, the first bus's median seat, and whether g reaches that median.

It is fitted on live blocks only, because the projected blocks were only saved from 8 December, and refitted every 6 hours with the model (`model_a/stage2_live.py`).

**Test.** Each day was bid with a stage 2 fitted only on the days before it, so 9 and 14 December could be scored, 145 blocks (`experiments/stage2_eval.py`). Log loss scores how well the chances matched what happened: lower is better, and it punishes a confident miss hard.

| Horizon | Log loss, model alone | With stage 2 |
|---|---|---|
| Next block | 0.372 | 0.297 |
| Within 2 | 0.340 | 0.199 |
| Within 3 | 0.330 | 0.163 |

The saving it buys, on the yardstick (the best fixed price on lateness with hindsight, on time exactly as often as the opponent), and with the knob replayed without hindsight (κ starting at 8, η 0.3, ε 0.02):

| Duel (blocks) | Opponent: on time, cost | Yardstick, model alone | Yardstick, stage 2 | Replay, stage 2 |
|---|---|---|---|---|
| `fastestFee` (145) | 112, 220.9 sats | −0.4% | −8.1% | 115, 229.9 (+4%) |
| `fastestFee` whole numbers (145) | 110, 233.7 | −10.7% | −18.8% | 114, 228.4 (−2%) **won** |
| Core target 2 (144) | 131, 294.9 | −34.4% | −40.5% | 131, 198.2 (−33%) **won** |
| Core target 3 (142) | 128, 254.9 | −39.9% | −41.8% | 131, 156.7 (−39%) **won** |
| `halfHourFee` (142) | 127, 148.4 | +0.7% | −0.1% | 130, 141.8 (−4%) **won** |

- Stage 2 helps most where the queue picture matters most: the next block, and `halfHourFee`, which was out of reach before, is now level on the yardstick.
- In the replay the knob overshoots: against `fastestFee` it bought 3 more on-time blocks than needed and lost on cost. Choosing the knob settings is the next job (section 7).
- Only two test days and 145 blocks. The live board decides.

**Live.** Five more contestants, `duel2/…`, are the same as `duel/…` but with stage 2. Both sets bid on every block, so the board compares them directly on the same buses.

### 6. A block with one transaction no longer stops the model (07:38 UTC)

Block 980,099 held one transaction beside the coinbase: a pool's own zero-fee transaction that filled the block. mempool.space only had raw feerates for it, and a block with only raw feerates is never trusted, so the model refused to bid for the six blocks that read it, and those became ties. With a single transaction there are no chains of parent and child inside the block, so its raw feerate is its effective one. Such blocks now count as trusted (`live/sources.py`, with a test). The training data already treated them that way. The collector and the retrain loop were restarted at 07:38 UTC.

### 7. Bids just above 1 sat/vB: the wall grid (07:57 UTC)

Many wallets pay "1 sat/vB" but round the transaction size up, so a block full of them has its cheapest seat anywhere from 1.000 to about 1.03. Since block 970,000, 779 blocks had their threshold at exactly 1.0, and 687 more between 1.0 and 1.044. The bid grid jumped straight from 1.0 to 1.044, so the model could only choose "exactly 1.0" or "4.4% more".

That gap matters most in the next-block duel. When `fastestFee` said 1.0 (123 blocks on the live board), it was on time 78% of the time. A bid of 1.01 would have been on time 84.6% of the time, 8 more blocks, for 1% more cost. On-time blocks won that cheaply can then be spent elsewhere, by bidding the cheap seat (0.15-0.2) on some blocks instead of 1.0.

The new recipe, **r14w**, adds grid points at 0.25%, 0.5%, 0.75%, 1%, 1.5%, 2% and 3% above each whole number up to 5. It also trains on 4 extra bids per row at those points, so the trees can tell 1.000 from 1.005 from 1.01. The extra bids are chosen without looking at the outcome, so they don't bias the chances.

| Within | On time | r14 (cost, sats) | r14w | | Live yardstick | r14 | r14w |
|---|---|---|---|---|---|---|---|
| 1 block | 85% / 90% | 206.4 / 273.2 | 199.4 / 265.6 | | `fastestFee` / whole numbers | −5.9% / −15.8% | −5.3% / −17.8% |
| 2 blocks | 90% / 95% | 141.0 / 231.4 | 139.1 / 233.6 | | Core target 2 | −31.2% | −36.5% |
| 3 blocks | 90% / 95% | 91.8 / 160.6 | 89.2 / 161.6 | | Core target 3 / `halfHourFee` | −30.1% / +10.0% | −33.6% / **−3.0%** |

History is 18 October to 13 December, each day bid by a model trained only on what came before. The yardstick is the live board's blocks, at the opponent's own on-time count, as in section 3.

With stage 2 on top, walked forward on 9 and 14 December (145 blocks, knob as in section 5), the replay **won all five duels** for the first time:

| Duel | On time, ours / theirs | Cost, ours / theirs (sats) |
|---|---|---|
| `fastestFee` | 115 / 112 | 218.5 / 220.9 (−1%) |
| `fastestFee` whole numbers | 114 / 110 | 220.9 / 233.7 (−5%) |
| Core target 2 | 131 / 131 | 178.2 / 294.9 (−40%) |
| Core target 3 | 131 / 128 | 151.9 / 254.9 (−40%) |
| `halfHourFee` | 129 / 127 | 139.6 / 148.4 (−6%) |

The live models switched to r14w at 07:57 UTC (block 980,104 on), stage 2 refitted on top. Both live processes now run under `live/keepalive.sh`, which restarts them if they ever exit.

Two things tried on stage 2 that did not help: separate weights for cheap and dear stretches, and dropping the projected median. The first made log loss worse (next block 0.323 against 0.296); the second was about the same.

### 8. Six more recipes, and how much is luck (08:17 UTC)

Round 1 tried six variants of r14 on the same two yardsticks: the queue inputs from johoe's buckets (q), the regime inputs (r), both (qr), a half-life of 2 or 8 days instead of 4 (hl2, hl8), and a bigger model (big). Round 2 combined the wall grid with the best of them.

The live yardstick turned out too noisy to rank recipes. Against `halfHourFee` it ranged from 10% dearer to 7% cheaper across near-identical recipes, on 192 blocks. So the history decides. Even there, training the same recipe with a different random seed moved its cost by 2 to 5%, so only the average of two seeds is shown here:

| Within | On time | r14 (one seed) | r14w | r14w_hl8 |
|---|---|---|---|---|
| 1 block | 85% / 90% | 206.4 / 273.2 | 198.1 / 263.2 | **196.1 / 263.0** |
| 2 blocks | 90% / 95% | 141.0 / 231.4 | 140.9 / 237.0 | **139.9 / 229.8** |
| 3 blocks | 90% / 95% | 91.8 / 160.6 | 89.3 / 165.8 | 89.9 / 163.1 |

- The wall grid is the one clear gain.
- An 8-day half-life (older blocks fade more slowly) adds a little on top, mostly within 2 blocks, and costs nothing beyond noise elsewhere. The live models switched to **r14w_hl8** at 08:17 UTC, from block 980,107 on, with stage 2 refitted on top.
- Not kept: the regime inputs and the 2-day half-life were worse everywhere. The queue inputs and the bigger model were mixed, and slower.

### 9. Setting the knob: two tests that agree (08:40 UTC)

The knob has three settings (section "How a duel contestant bids"):

- **κ0**, where it starts: how much a unit of on-time chance is worth, in units of the opponent's quote.
- **η**, how fast it reacts: each block behind raises the price on lateness by a factor of e^η. With η 0.4 that is about +50% per block.
- **ε**, how far ahead it tries to stay: 0.01 aims for one block of lead per 100 blocks, about 4 over the frozen race.

A setting is good if it rarely ends a 3-day race behind the opponent's on-time count, and still saves a lot. Two tests, each with its own weakness:

1. **Live days** (`experiments/duel_sim.py --stage2`): the real opponents' quotes, r14w_hl8 with stage 2, and 3-day races strung together from 8-hour pieces of the live board, 300 races per setting. Weakness: only about three days of quotes, all fairly calm. The stage 2 used here is fitted on the other days, later ones included, which flatters it a little.
2. **Two months of history** (`experiments/duel_sim_hist.py`): every 3-day window from 18 October to 13 December, about 187 overlapping races, spikes included. Weakness: history has no mempool.space or Core quotes, so the opponents are stand-in rules: last block, lowest or median of the last 6, each times a margin. Each margin is set so the rule is on time as often as a real opponent (75% for the next block, 90% within 2, 83% and 90% within 3). Stage 1 only.

Both tests prefer the same η, and they agree on κ0 per horizon:

| Duels | κ0 | η | ε | Live days: races won, mean saving | History: windows won |
|---|---|---|---|---|---|
| `fastestFee`, `fastestFee` whole numbers | 4 | 0.4 | 0.01 | 95%, 10% · 100%, 16% | 93% |
| Core target 2 | 8 | 0.4 | 0.01 | 99%, 20% | 82% |
| Core target 3, `halfHourFee` | 8 | 0.4 | 0.01 | 100%, 38% · 98%, 13% | 86% |

- **η 0.4** beats both slower (0.1-0.2: falls behind and cannot catch up) and faster (0.6-1.2: overreacts and pays for it). At η 1.2 the Core 2 duel loses most races.
- **κ0** matters by horizon. Starting at 4 suits the next block. Within 2-3 blocks, starting at 4 ended up to a third of history's windows behind; starting at 8 ended 4-5% behind.
- The history rates are lower partly because some stand-in rules are tougher than the real opponents. For example, "lowest of the last 6 × 1.09" within 3 blocks is cheap and on time 83% of the time, and no setting beat it on cost.

All ten live contestants use these settings from 08:40 UTC (bid tags `v1-knob2` and `v2-knob2`). The final settings will be chosen again on 17 to 18 December, with every live day by then.

### 10. Where the setup stands, and two more ideas that did not help (09:00 UTC)

The live setup (r14w_hl8, stage 2, the per-horizon knob of section 9), walked forward on 9 and 14 December, 145 blocks. Each day was bid by models fitted only on earlier days, with the knob starting cold:

| Duel | On time, ours / theirs | Cost, ours vs theirs |
|---|---|---|
| `fastestFee` | 112 / 112 | 14% cheaper |
| `fastestFee` whole numbers | 110 / 110 | 19% cheaper |
| Core target 2 | 131 / 131 | 35% cheaper |
| Core target 3 | 130 / 128 | 41% cheaper |
| `halfHourFee` | 128 / 127 | 6% cheaper |

All five won, two of them by a tie on on-time count.

Taken day by day, the cheap day (14 December, 21-22 blocks) is the hard one for the next-block and 2-block duels. Our contestants were 60-66% cheaper there, but one block short on time from a cold start. Over the 430-block race the knob has room to spend part of that margin on reliability. Against Core target 3 and `halfHourFee` they won outright that day.

Not kept:

- **Extra training bids in the cheap camp** (0.12-0.25 sat/vB, recipe r14wc_hl8). Within 1.5% of r14w_hl8 at every horizon, inside seed noise.
- **A bendier stage 2** (hinge terms of the model's logit, so it can reshape the chance curve piecewise). It was meant to fix the next-block over-confidence: bids rated 90-95% were on time 85.5% of the time. Log loss got worse at every horizon (next block 0.264 to 0.269-0.276), and so did the savings. With a few hundred live blocks, the extra weights only fit noise. The knob corrects the overall level as the race goes.

### 11. Where points are won and lost; stand-ins with mempool.space's floors; a softer scale (09:50 UTC)

**Where the on-time points go.** I split the replay of section 10 by what each block's cheapest seat turned out to be:

- **Next block.** We lose points on blocks whose cheapest seat is exactly 1 sat/vB, right after a cheap block. There we bid about 0.2 and `fastestFee` bids 1.0. We win them back in dear stretches, where we bid a little above `fastestFee`. We also win blocks just above 1 (1.0-1.05), where the wall bids beat its 1.0.
- **Against `halfHourFee`.** The whole saving comes from cheap stretches, where we pay about half. When fees are higher we pay a little more than it does and gain a few points.
- **No fixable leak.** After cheap blocks the model is slightly cautious, not over-confident: it gives 0.25 sat/vB a 75% chance for the next block, and 80% of such bids were on time. On the live days, 12% of the blocks after a cheap block had their cheapest seat at 1 sat/vB or more.

**Stand-ins with floors.** mempool.space never quotes `fastestFee` below 1 sat/vB, and `halfHourFee` sits at 0.5 on cheap stretches. Section 9's stand-ins had no floor, which makes them stronger than the real opponents there: they could quote 0.15. With the floors added (`experiments/duel_sim_hist.py`; each margin set again for the same on-time rate), the live setting wins:

- the next block: 100% of the two-month windows, saving 26%;
- within 3 blocks: 99% of windows, saving 42%.

**A softer scale.** Today the price on lateness is κ × the opponent's quote. The new option `opp^a` makes it κ × quote^a: a = 1 is today's setting, and a = 0 is a fixed price in sat/vB.

| Test (κ0 4 next block, 8 within 2-3) | `opp` (today) | `opp^0.75` | fixed price (`one`) |
|---|---|---|---|
| Next block, live days: races won, precise / whole-number `fastestFee` | 95% / 100% | 97% / 100% | 97% / 100% |
| Next block, live days: saving, precise / whole-number | 9.6% / 16.1% | 10.1% / 17.9% | 11.9% / 21.2% |
| Next block, history: windows won | 93% | 95% | 80% |
| Within 2 blocks, history: windows won | 82% | 81% | 64% |
| Within 3 blocks, history: windows won | 86% | 86% | 79% |

A fixed price does well on the calm live days, but falls far behind in history's fee spikes. The gaps for the next block are within noise, so the live setting stays `opp`. The live code and the simulators both support `opp^a` now (tested to agree). If more live days confirm it on 17 December, only the settings file changes.

**One minute later.** In the 11 blocks so far, mempool.space's quotes had not changed a minute later. Core's 2-block quote averaged 0.83 then 0.76 sat/vB; its 3-block quote moved both ways. The verdict reports both comparisons.

### 12. A restart stopped the race; the live processes now run as login agents (10:20 UTC)

The Mac restarted twice, at 10:00 and 10:05 UTC, and the collector and the retrain loop stopped with it. I restarted them at 10:09.

- **Missed blocks:** 980,114 and 980,115 have no bids from anyone, the opponents included, so they count for no duel.
- **Nothing else lost:** the bid log and every duel's running score are kept in `live/bids.sqlite`.

So that a restart during the frozen race costs minutes rather than hours, both processes now run as macOS login agents (`live/launchd.sh`, installed with the user's OK).

- **How:** launchd starts `live/keepalive.sh` for each at login, and again if it ever exits. `keepalive.sh` restarts the Python process, as before.
- **Tested:**
  - Killing the watchdog left exactly one collector, which launchd had restarted within seconds.
  - The first block afterwards (980,116) was bid 8.2 s after it appeared, inside the earlier range of 2.5-12 s.
- **Limit:** the agents need a logged-in user. A Mac waiting at the login screen stays stopped until someone logs in.
- **After the verdict:** run `live/launchd.sh uninstall`.

### 13. Slow fee figures: the collector now waits up to 150 s (12:25 UTC)

The model needs the newest block's *effective* feerates, which mempool.space usually publishes within seconds. Three times today it took longer than the collector's 45-second wait:

| Block | Waited | Raw p10 | Effective p10 (later) |
|---|---|---|---|
| 980,120 | 54 s | 0.136 | 0.158 |
| 980,124 | 52 s | 0.100 | 0.158 |
| 980,134 | 48 s | 0.144 | (still raw at 12:25) |

- **What happened:** raw feerates understate the cheapest seat, so the model refused those tips. All ten duel contestants then bid their opponent's quote. Each of those blocks is a tie: no risk, but no saving. That is 3 of the 32 blocks since the duels began.
- **Change (commit 6084124):** the collector now waits up to 150 s. It asks every 5 s for the first 45 s, then every 15 s.
- **Still fair:** the opponents' quotes are fetched after the wait, so everyone bids at the same moment. The wait still ends if the next block arrives; those bids are then late and unscored for everyone.
- **New log line:** later refreshes record when a raw block's effective figures arrive, to show how long the delay really is.
- **Deployed:** collector restarted at 12:24 UTC.

The 12:20 UTC retrain was the first to include today's blocks. It ran cleanly:

- **Data:** refreshed to block 980,131.
- **Stage-1 models:** `cdf-h{1,2,3}-r14w_hl8-202612141210`, about 27,600 rows each.
- **Stage 2:** refit on 224-227 live tips (`s2-h{k}-202612141222`).

### 14. When mempool.space is slow, the collector rebuilds the fee figures itself (13:00 UTC)

Waiting longer (section 13) was not enough:

- **Block 980,134:** mempool.space's effective figures arrived 25 minutes after the block.
- **Block 980,135:** still raw after a 160 s wait, so the duel contestants copied their opponents again.

So far the model-only contestants copied their opponents on 6 of the 32 blocks they bid on, and the stage-2 contestants on 4 of 30. Two of the six were at the very start, with raw blocks in the window.

- **Cause:** mempool.space answers from several servers. Some have worked out a new block's effective feerates and some have not, so the same block's summary comes back raw or effective depending on which server replies. Five of the last sixteen summaries were raw again at 12:50 UTC, some of them 30 minutes after the block.

**The fix (commit 26fe24b):** the collector now rebuilds the effective feerates from the block itself, which is public the moment the block is.

- **Fees:** each transaction's fee comes from the block summary, raw or not.
- **Sizes and links:** each transaction's size, and which earlier transaction in the same block it spends, come from the raw block (about 1.5 MB, under a second to fetch).
- **Packages:** chosen with the greedy rule a block template uses, the same one mempool.space runs over a mined block's own transactions (`core/effective.py`). Take the transaction whose unmined in-block ancestors have the best combined feerate; all of them get that rate, capped by the rate of any package they depend on.

**Checked against mempool.space's own figures on the 35 blocks from 980,100 that have them:**

- **The cheapest seat:** our 10th percentile was within 0.5% of theirs, and identical on most blocks.
- **Per transaction:** on most blocks every one of thousands of rates matched exactly.
- **What's left over:** their servers disagree among themselves, some rounding transaction sizes up and some not, by about the same half percent.

**Where the rebuilt figures are used:**

- **Models only.** They go to a new table, `rebuilt_fees`, and only the models read them, through `collector.model_blocks`.
- **Scores unchanged.** The blocks table, and so every score, still waits for mempool.space's own figures, exactly as before.
- **Shorter wait.** The collector now waits only 10 s for mempool.space before rebuilding.

**Tests and deployment:**

- **New tests:** the genesis block's transaction id, segwit sizes and links, the three package cases, and that scores never see rebuilt figures. 71 tests pass.
- **Dry run:** on a copy of the live database, block 980,135 rebuilt to p10 1.218 (raw 1.205), and all ten duel contestants bid from the model instead of copying.
- **Deployed:** collector restarted at 12:57 UTC.

### 15. Afternoon check: the rebuilt figures hold up, and no more waiting (15:35 UTC)

**Rebuilt figures, live:**

- **Eight raw blocks:** from 13:18 to 15:04 UTC, eight blocks arrived with raw feerates only, and the models bid on rebuilt figures each time.
- **They matched:** when mempool.space's own figures arrived, up to 24 minutes later, the 10th percentile was within 0.3% of ours on all eight.
- **No more copying:** no duel contestant has copied its opponent since the 12:57 restart (19 blocks, 980,136 to 980,154).

**The wait never helped:**

- **Twelve waits:** all twelve waits for mempool.space's figures on 14 December, 10 to 160 s long, ended with the block still raw.
- **The cost:** on a raw block the wait added about 12 s, and bids came 25 to 32 s after the block.
- **The change:** `RAW_WAIT` is now 0, so raw blocks go straight to the rebuild. Collector restarted at 15:35 UTC.

The rest of the delay comes from mempool.space itself. It often answers a fresh block with whole-number fee ranges, so the collector asks again up to four times before reading the summary. Every contestant, opponents included, is quoted at the same moment, so this is fair to all; it only makes it a little more likely that the next block arrives first, and then the bids are marked late and not scored.

**Standings since 07:20 UTC (about 48 buses per duel):**

- **Model alone (`duel/…`):** wins all five duels, cheaper by 25% to 40%.
- **With stage 2 (`duel2/…`):** wins four. Against both `fastestFee`s it is 37 on time against 38, and 46% cheaper. The knob raises κ when it falls behind like this.
- **What fees did:** the cheapest seat jumped between a cheap camp (0.13 to 0.17 sat/vB) and just above 1 sat/vB (1.001 to 2.0). `fastestFee` sat at 1.0 and missed about one bus in five, each time the seat was above 1, often only by a hair (1.001 to 1.04). Our misses were mostly cheap bids of about 0.2 when the next bus landed above 1.

### 16. A night without network: the retrain now tries again (15 December, 02:15 UTC)

**What happened:**

- **The network failed, not the Mac.** From about 20:30 UTC the Mac's network dropped in and out: lookups of mempool.space failed and connections were reset. From 00:10 to 02:00 UTC it was down completely. The power log shows no sleep.
- **Nine blocks got no bids:** 980,184, 980,189 and 980,199, which arrived while a poll was failing, and 980,204 to 980,209 during the full outage. They are skipped for every contestant alike: no one bid on them.
- **The 00:20 UTC retrain failed** at its first step, the data download, and the loop would have waited for the next slot, 06:20 UTC.

**What changed (both done at 02:11 UTC):**

- **A manual retrain:** run by hand at 02:09 UTC, on blocks to 980,211, with stage 2 refitted on 271 to 275 tips.
- **The retrain loop retries:** after a failed run it now tries again every 15 minutes, as long as a retry still ends 15 minutes before the next slot (`live/retrain_loop.py`, four new tests, 75 in all). The loop was restarted.

### 17. A full live day: stage 2 earns its place, the knob stays (15 December, 06:45 UTC)

**The live race since 14 December 07:20 UTC (about 125 blocks per duel):** both teams win all five duels. The model alone is 7% to 63% cheaper, stage 2 17% to 61% cheaper, each on time at least as often. No duel contestant has copied its opponent since the fix of section 14.

**The bootstrap again** (`experiments/duel_sim.py`, as in section 9), now on eight 8-hour pieces of live days instead of five: 300 three-day races per setting, strung together from those pieces.

| Duel (live settings) | Races won, with stage 2 | Saving, with stage 2 | Races won, model alone | Saving, model alone |
|---|---|---|---|---|
| `fastestFee` | 100% | 17% | 95% | 11% |
| `fastestFee` whole numbers | 100% | 21% | 100% | 17% |
| Core target 2 | 99% | 19% | 100% | 18% |
| Core target 3 | 100% | 47% | 100% | 35% |
| `halfHourFee` | 98% | 17% | 26% | -4% |

- **Stage 2 for every horizon.** It decides the `halfHourFee` duel: that estimate sits at 0.5 sat/vB on cheap stretches, where the model alone is too cautious and often buys a bid just above 1 sat/vB instead. mempool.space's projected blocks tell it when a cheap block is likely soon. The simulated stage 2 is fitted on the other days, later ones included, which flatters it. But the live stage 2, fitted only on earlier blocks, shows the same saving against `halfHourFee`: 17%.
- **The knob stays:** κ0 4 for the next block, 8 within 2-3 blocks, η 0.4, ε 0.01, scale `opp`. The other 35 settings tried (κ0 from a quarter to four times the live value, ε 0 to 0.02, `opp^0.75`, a fixed price) won at most 1 point more races in any duel, which is noise. A fixed price would save 5 to 8 points more on the next-block and 2-block duels on these calm days, but it fell far behind in history's fee spikes (section 11), so `opp` stays.
- **Not settled yet:** the live days so far are all one kind of market, with cheap blocks and blocks just above 1 sat/vB side by side. The final choice is made on 17 December, on every live day by then.

### 18. The queue formula: a third team joins (15 December, 10:10 UTC)

**The idea.** Why does the cheapest seat jump from 0.17 sat/vB to above 1? Mostly not because that bus refuses cheap tickets. It jumps when the bus is late: in a long gap, enough better-paying passengers arrive to fill it. johoe's log shows both halves of that, at every price: how many are already waiting, and how fast more arrive. So the chance can be worked out instead of learned: *will a bus come before the queue above my price fills it?* (`model_a/queue_formula.py`)

A worked example: 0.5 MvB waits above your price, and 0.04 MvB more arrives each minute. The bus is full for you once about 0.9 MvB is ahead of you, so in 10 minutes. Buses come every 10 minutes on average, at random, and one comes within 10 minutes 63% of the time. The formula also allows for its own errors (the queue may be off by 0.3 MvB, the arrivals by 30%), which makes it a little less sure of itself.

**Better than the trained model, with no training.** Two months of history, about 7,480 blocks. Lower log loss means better chances. Within 2 and 3 blocks the formula wins at all 8 prices tested, for the next block at 7 of 8:

| Next block, price | Formula | Trained model | Knowing only how often that price is on time |
|---|---|---|---|
| 0.2 sat/vB | 0.486 | 0.541 | 0.685 |
| 0.5 | 0.486 | 0.504 | 0.680 |
| 1.0 | 0.447 | 0.444 | 0.622 |
| 1.2 | 0.327 | 0.348 | 0.512 |
| 2.0 | 0.253 | 0.262 | 0.413 |

**Their average is better than either.** Cost in sats at the same on-time rate, 60% formula and 40% model (`experiments/formula_eval.py`):

| | On time | Model alone | Averaged | Change |
|---|---|---|---|---|
| Next block | 75 / 85 / 90% | 101.5 / 193.3 / 260.5 | 96.0 / 186.0 / 248.6 | -5% / -4% / -5% |
| Within 2 | 85 / 90 / 95% | 83.8 / 140.7 / 228.3 | 77.1 / 127.9 / 216.0 | -8% / -9% / -5% |
| Within 3 | 85 / 90 / 95% | 50.9 / 88.4 / 160.6 | 47.4 / 76.5 / 150.8 | -7% / -13% / -6% |

Taken separately, the two halves of those months improve in 17 of 18 cases. The 60% was read off this same history, but any share from 50% to 85% scores about the same, so there was little to overfit. Below 0.2 sat/vB johoe's log has no detail, and the model keeps its own shape there.

**Its own stage 2.** Refitted on the averaged chances, then averaged with a second, simpler curve: how far earlier cheap blocks landed from the cheapest seat mempool.space had projected. For the next block, two in three landed within 2% of it.

**In races, about as good as `duel2/…`, and safer:**

| Test | `duel2/…` | `duel3/…` |
|---|---|---|
| Live days replayed, fitted on earlier days only (257 blocks): cost in sats against `fastestFee` / whole numbers / Core 2 / Core 3 / `halfHourFee` | 165.6 / 169.9 / 171.0 / 93.1 / 117.7, all won | 156.1 / 160.7 / 170.6 / 104.4 / 105.3, all won |
| 300 simulated races from live days: races won, over the five duels | 98-100% | 97-100% |
| Two months of 3-day races against stand-in rules, no stage 2: share that ended behind on time, next block / within 2 / within 3 | 0.3% / 4.8% / 0.8% | 0% / 0.5% / 0% |

**Against mempool.space itself, over two months.** History has no recorded quotes, but mempool.space publishes its rule: cut the queue into projected blocks, take each one's median feerate, apply a few floors. Fed with the projected blocks recorded live, that rule gives back its recorded quotes (97% exactly, all within 5%). Fed with johoe's log it gives quotes for any past block, 84% of them within 5% of the recorded ones and the same on average (`experiments/mempool_rule.py`). That is a much better sparring partner than the stand-in rules. 187 overlapping three-day races from 18 October to 13 December, live knob, no stage 2:

| Duel | Races won: model alone | Races won: with the formula | Saving: model alone | Saving: with the formula |
|---|---|---|---|---|
| `fastestFee` | 93% | 97% | 11% | 15% |
| `fastestFee` whole numbers | 86% | 95% | 9% | 12% |
| `halfHourFee` | 100% | 100% | 34% | 37% |

Every race lost was lost on cost, never on time: the knob paid too much for reliability. With the formula, 14 of the 15 lost races started between 18 and 23 November. That is the next thing to work on (section 19).

So the gain is clear on history and not proven live: 257 blocks are too few to separate the two. Both teams now bid side by side, and the live blocks until 17 December decide.

**Live since 10:07 UTC, first bids at block 980,267.** The collector was restarted between two blocks and missed none. On the latest block, the new code gave exactly the bids that `duel/…` and `duel2/…` had made live.

**Tried and not kept:**

- **More seeds:** beyond the three averaged live, under 1% is left to gain.
- **The formula's numbers as extra inputs for the trees:** cost no better than the plain average. Trees that start from the formula and learn a correction gave worse chances (next block, log loss 4.48 to 4.62, against 3.83 for the average).
- **A learned blend** of the two instead of a fixed 60/40: no better.
- **mempool.space's exact queue** instead of johoe's buckets: slightly worse for the next block.
- **Softer scales** (`opp^0.75`, `opp^0.5`): within noise of `opp` again.

**The freeze, rehearsed.** On copies of the live files, the five `final/…` contestants bid with model and stage 2, without a fallback, and matched their running twins exactly. `live/freeze.py` now copies the chosen team's running contestants (`--team duel3`, or one team per horizon), so what is frozen is what has been running.

### 19. A controller that plans for the finish (15 December, 11:00 UTC)

**The problem.** The knob only watches the on-time score. One block behind, and it pays more, whatever that does to the cost. Against the rebuilt `fastestFee` it saves 15% on average; the best fixed price, picked with hindsight, would have saved 24%.

**The new controller.** A driver with a deadline watches the clock *and* the fuel gauge: plenty of fuel, drive faster; running low, slow down. The race plan (`Race` in `model_a/duel_policy.py`) does that with on-time count and cost. At every block:

1. It looks back at the last few hundred blocks (one from 150 blocks ago counts half) and replays them at 81 different prices on lateness.
2. For each price it works out how the race would finish from here: how far ahead on time and how much cheaper, given the score so far and the blocks left. It corrects for the model's own recent mistakes.
3. It takes the price with the best chance of winning on both counts. The saving only breaks ties.

**At least as many races won against 22 of 24 opponents.** Two months of three-day races, 186 or 187 per opponent, chances with the queue formula, no stage 2. Against the other two, the plan lost one race in 186 where the knob lost none.

Read these tables with two cautions:

- **The races overlap.** Only about 19 separate three-day stretches fit in the two months, so a gap of one or two points is noise. The clear gains are the extra saving for the next block and the races won within 2 blocks.
- **I picked the plan's settings on these same races,** 8 variants in the last round alone, so its columns flatter it a little. The live race is the fair test.

| | Races won: knob | Races won: plan | Saving: knob | Saving: plan |
|---|---|---|---|---|
| `fastestFee`, rebuilt | 97% | 98% | 15% | 18% |
| `fastestFee` whole numbers, rebuilt | 95% | 99% | 12% | 16% |
| `halfHourFee`, rebuilt | 100% | 100% | 37% | 35% |
| Next block, 6 stand-in rules | 97% | 98% | 29% | 34% |
| Within 2, 3 stand-in rules | 84% | 91% | 25% | 28% |
| Within 3, 12 stand-in rules | 93% | 97% | 39% | 39% |

On the live days, with the real quotes and stage 2:

| Duel | 300 simulated races, won: knob / plan | Saving: knob / plan | Live days in order (257 blocks): knob | Same: plan |
|---|---|---|---|---|
| `fastestFee` | 100% / 100% | 16% / 19% | 1 ahead, 19% cheaper | 2 ahead, 20% |
| `fastestFee` whole numbers | 100% / 100% | 22% / 25% | 1 ahead, 20% | 2 ahead, 23% |
| Core target 2 | 99% / 100% | 19% / 22% | level, 28% | 4 ahead, 28% |
| Core target 3 | 100% / 100% | 45% / 41% | 4 ahead, 44% | 7 ahead, 36% |
| `halfHourFee` | 97% / 98% | 17% / 16% | 2 ahead, 11% | 2 ahead, 13% |

**How much luck to expect.** The plan has to guess how far the on-time score can still swing by luck before the finish (`lead_noise`). At 1, about what history shows, it won roughly one more race in 100 than at 0.5 for the next block and within 3, and no more within 2. The price is 1 to 3 points of saving. Winning comes first, so it is 1.

**Two mistakes on the way, both worth remembering:**

- **It gave up.** In the first version, once a win looked unlikely, the small taste for saving took over: it bid the minimum and fell 8 blocks behind `halfHourFee`. Now it maximises the *logarithm* of the win chance, so a losing race stays a race. A test covers it.
- **Too clever.** Working backwards from the finish, as a chess program does, is better in theory. Here it counted on catching up later, fell behind, and lost most next-block races. Dropped.

**A trick I left out.** Once ahead on both counts, copying the opponent's quote for the rest of the race would lock the win in. That would say nothing about our predictions, so the plan always bids our own price. (Copying stays the emergency fallback when the model cannot bid; the standings count every one.) The three teams without a finish line keep bidding through the frozen days and will be reported next to the verdict.

**Live since 10:57 UTC.** The live contestant and the simulator run the same planning code. A test feeds blocks through the live database one by one and gets exactly the simulator's bids. `duel4/…` races until 18 December 07:00 UTC, so the freeze starts with one complete rehearsal behind it. (Its first bids, on block 980,270, still used `lead_noise` 0.5; from block 980,271 it is 1.)

### 20. How much is left to gain from better chances? Little (15 December, 11:40 UTC)

The queue formula assumes transactions keep arriving as fast as over the last hour. Would a smarter forecast help? Before building one, I gave the formula the arrivals that *really* followed, which no live forecast can beat (`experiments/arrivals_oracle.py`, two months of blocks, same 60/40 mix).

| Cost at the same on-time rate, against the live formula | 85% on time | 90% on time | 95% on time |
|---|---|---|---|
| Next block, perfect forecast | 1-4% less | 4-6% less | |
| Within 2, perfect forecast | 1-2% less | 5-6% less | 5-8% less |
| Within 3, perfect forecast | 0-2% less | 1% less | 7-9% less |
| Other windows (last 30, 120 or 180 minutes), any horizon | within 1% | within 3% | within 2% |

Giving the perfect forecast more weight in the mix raises the gain to 11% at most. A real forecast would get only part of that, so I am not building one. What remains is mostly the luck of when the next block is found, which nobody can predict.

### 21. Safety checks, and the verdict written in advance (15 December, 13:20 UTC)

**Every retrain must now pass three checks before it goes live** (`model_a/gate.py`). The models are refitted every six hours with nobody watching. If the new data were damaged, every team would bid with the result for six hours.

1. The newest blocks' outcomes must match what the collector recorded itself. Normally none is even 1% off (341 blocks).
2. The newest blocks' inputs must not stand still, as they do when a feed comes back empty. Normally at most 8 of the 28 do.
3. On those blocks the new model must be no worse than the live one. In 160 test retrains, through both fee shifts of the autumn, it was at most 1.6% worse. The limit is 2%.

On a copy of the real data, a healthy retrain passed and all three kinds of damage I tried were refused. After a refusal the live model keeps bidding, and the loop tries again 15 minutes later. Likewise, if a model file cannot be read, the collector keeps the last good one.

My first idea was wrong: refuse a model whose chances *move* too far. In October's fee shift, healthy retrains moved as far as damaged ones. That check would have blocked fresh models exactly when they mattered most.

**The verdict is written before the race.** `experiments/verdict.py` turns the frozen race into tables for this log. The five duels by the agreed rule come first and decide. Then come the harder tests (their quote a minute later, the stricter line, day by day), the other teams and the simplest rules. It is committed before the start, so the way of judging cannot drift with the result.

**Whose chances hold in busy hours?** Bids picked for about a 90% chance, with fees above their floor (about 90 live blocks, each day judged by models fitted on earlier days):

| Claimed → came true | Next block | Within 2 | Within 3 |
|---|---|---|---|
| `duel2` | 91% → 78% | 92% → 87% | 93% → 83% |
| `duel3`, `duel4` | 91% → 89% | 91% → 89% | 92% → 91% |

In calm hours both hold. Over all live blocks the chances of `duel3` and `duel4` also score better (log loss 3.10 against 3.15, 2.21 against 2.29, 1.67 against 1.79), though only the last gap is clear of noise. That speaks for them in the final choice.

**Tried, no gain:**

- **Finer price steps.** Dropping every second price changed the cost by at most 1.6%, so adding more would not help.
- **Switching stage 2 off** for dear blocks or in busy hours: no better overall.

### 22. mempool.space's servers do not agree, so the collector now picks a good one (15 December, 20:35 UTC)

**The fault.** mempool.space has eight servers, and since the afternoon of 15 December they tell different stories. Around 14:13 UTC some of them seem to have restarted with an almost empty queue. From then until 18:20, 12 of our 29 snapshots came from such a server and held 18% to 28% of the waiting transactions. Their projected blocks were padded with transactions at 0.10 sat/vB, while blocks really took none below 0.17. Once (block 980,277) the answer was complete but out of date: it still showed the queue from before the block. At 20:18 UTC I asked each address once: two were fine, three held 39% of the queue, and three did not answer at all.

**Who it touched.** Stage 2 reads that picture, so `duel2/…`, `duel3/…` and `duel4/…` saw slightly wrong chances on those blocks. The out-of-date answer made them overpay once, by about 1.4 sat/vB. The trained model and the queue formula read johoe's log and were not affected. mempool.space's own quotes come from the same servers. On block 980,282 its `fastestFee` was 1.0, and 2.5 a minute later.

**The fix, in two steps.**

1. *Check the picture* (from block 980,311). The server must have processed the new block and hold at least 70% of the queue johoe sees. If not, the collector opened a new connection and hoped to reach another one. If none was good, stage 2 stands aside and the contestant bids with its other chances. Incomplete pictures are also left out of stage 2's training (10 of 372 blocks).
2. *Pick the server by address* (from block 980,321). Hoping was not enough: on block 980,318, six new connections in a row all reached servers with 36% of the queue, and new connections often hung or were refused. Now the collector talks to one server at a time over a connection it keeps open. It moves on to the next address only when that server fails, is behind or is missing much of the queue. If no block comes for two minutes, it asks blockstream.info whether one was missed.

**What it changes.**

- **The opponents benefit too.** Their quotes are fetched right after the check, from the same server. So from block 980,311 they come from a good one whenever there is one. That makes them a little harder to beat, which is how it should be.
- **Bids go out sooner.** In a rehearsal on a copy of the database, all 33 bids were logged 6 seconds after block 980,320 was seen. The live collector, still on the old code, took 15.

### 23. A fifth team: fewer pointless risks (15 December, 20:45 UTC)

**The worry.** The live days mixed busy stretches (the cheapest seat at 1 sat/vB or more) and calm ones. What if the frozen days are only one kind? So I ran three-day races made only of busy stretches (90 blocks to draw from) or only of calm ones (158), with the real quotes. 150 races each, share won:

| Duel | Busy: knob / plan | Calm: knob / plan |
|---|---|---|
| `fastestFee` | 33% / 89% | 100% / 100% |
| `fastestFee` whole numbers | 100% / 100% | 100% / 100% |
| Core target 2 | 98% / 100% | 74% / 95% |
| Core target 3 | 100% / 100% | 99% / 100% |
| `halfHourFee` | 60% / 99% | 100% / 100% |

(Chances as in `duel3/…` and `duel4/…`. With `duel2/…`'s chances the knob does better when busy: 86% and 79% where it has 33% and 60% here.) The knob is not safe when fees stay high. The plan mostly is, with two thin spots: `fastestFee` when busy and Core target 2 when calm.

**Two changes, in `duel5/…`:**

1. **The average of two sets of chances,** `duel2/…`'s and `duel3/…`'s. On about 370 live blocks the average predicts clearly better than `duel2/…`'s and as well as `duel3/…`'s (loss for the next block 3.197, against 3.233 and 3.206; lower is better).
2. **A dial for how far to stray from the opponent.** Where our bid and theirs are on opposite sides of the cheapest seat, the score moves by one, up or down. If we expect little from that, it is only luck. So the plan may now count a chance we give up as worth a bit more than one we gain (by 0, 10, 20 or 35%), which keeps it near the opponent's bid unless straying clearly pays. It picks the dial the way it picks the price: by replaying the recent blocks.

**What the dial does,** 200 races each, with the averaged chances:

| Duel | Busy, without: won, saving | Busy, with | Calm, without | Calm, with |
|---|---|---|---|---|
| `fastestFee` | 97.5%, 3% | 100%, 6% | 100%, 27% | 100%, 29% |
| `fastestFee` whole numbers | 100%, 15% | 100%, 16% | 100%, 29% | 100%, 30% |
| Core target 2 | 100%, 16% | 100%, 16% | 98.5%, 20% | 99.5%, 23% |
| Core target 3 | 100%, 29% | 100%, 30% | 100%, 47% | 100%, 49% |
| `halfHourFee` | 98%, 7% | 100%, 10% | 100%, 30% | 100%, 33% |

On the two months of history (no stage 2) it won 94.8% instead of 90.7% of the races within 2 blocks, and did not change the others by more than a race in 75.

These are the live blocks I have been looking at for two days, and some of the ideas came from them. The fair test is ahead: `duel5/…` bids live from 15 December 20:33 UTC, in the same rehearsal race as `duel4/…`.

**Checked and left alone.** The plan must guess how much luck is still to come. I tried seven other guesses on history and three of them on the live stretches. On history the differences were within noise. On the live stretches all won 99.5% to 100% of the races, and the more cautious ones saved up to 8 points less. The settings stay.

### 24. A bad line, and a collector that no longer waits in a queue (16 December, 00:15 UTC)

**The fault.** On the evening of 15 December the Mac's internet connection (which goes through a VPN) started losing about one packet in ten. The collector asked for one thing after the other, about fifteen per block, and every lost packet held up the rest:

| Block | Bids after | What it cost |
|---|---|---|
| 980,330 | 46 s | The next block came first, so the bids were late and do not count. |
| 980,331 | 107 s | mempool.space's exact quote could not be had, so two of the five duels have no result. |
| 980,334 | 147 s | The raw block could not be had, so every duel contestant copied its opponent: five ties. |

None of this favours either side. It only wastes blocks. But the frozen race will run for three days on the same line.

**The change.** Everything is now fetched side by side:

- **Small questions** (is there a new block, what is in the queue, what are the quotes) go to several of mempool.space's servers at once, and the first good answer counts.
- **A block's fee figures** come from any server that has them. On three of five blocks I watched, some servers had exact figures from the first second and the others only whole numbers for at least 90 seconds. Asking them all often saves downloading the block's full list of transactions, up to half a megabyte.
- **Big files** come from two servers at once, whichever is through first.
- **Connections** to all servers stay open. Opening one took 2 to 8 seconds that evening.

**The opponents are asked no earlier than before.** The new collector could bid 4 seconds after a block. But Core's public quote is cached for a minute. When the old collector asked for it, about 11 seconds after the block, it had already changed with the block in a third of the cases where the block changed it. Asking after 1 second would nearly always catch the old quote. So the quotes are still asked for 10 seconds after the block, and the bids follow about 2 seconds later, on a good line and a bad one.

**How it was tested:**

- **A made-up world** where a quarter of all requests fail and one of three servers is dead: in two runs of 150 blocks every block got its bids. mempool.space's quotes were missing on 2 of the 300, Core's on 6.
- **Beside the live collector**, on a copy of the database, for six blocks. With the final version, all 25 duel bids were the same as live on both blocks compared, and were in 12 seconds after the block.
- **Live** from block 980,341.

### 25. Blocks land exactly on 1.0, and a sixth team (16 December, 08:00 UTC)

**Why `duel5/…` slipped.** After 53 blocks it was one or two blocks behind on time in both next-block duels and in the Core target 2 one. On 980,346, 980,352 and 980,360 the same thing happened: the cheapest seat was exactly 1.000 sat/vB, we bid about 0.24 and the opponent 1.0 or more. Its other chances hold up: it claimed 41.6 on-time bids and got 44. So part of this is bad luck, and the rest is a flaw in the chances.

**The flaw.** About one block in eleven has its cheapest seat at exactly 1.000 (670 of 7,489 in two months of history, 24 of 250 live). A bid that ties with the cheapest seat is on time, so 1.000 is a good price. The chances gave those blocks 1.5% to 4% and spread the rest over prices where hardly any block lands. One cause is the queue formula. johoe's log counts the queue in buckets, such as 1.0 to 1.2, and the formula spread the seats evenly inside a bucket. Really, 52% of that bucket's blocks sit at exactly 1.000 and 76% at 1.01 or below.

**The fix.** Inside a bucket the chance now rises where blocks really landed, in the 50 days before the live board started (`bucket_shares` in `model_a/queue_formula.py`). It has its own stage 2 (`models/stage2b_h{k}.json`), refitted with the others every 6 hours.

**On about 460 live blocks,** cost against the opponent's at the same number of on-time blocks:

| Duel | `duel5/…`'s chances | With the fix |
|---|---|---|
| `fastestFee` | −18.9% | −18.7% |
| `fastestFee` whole numbers | −27.1% | −24.6% |
| Core target 2 | −33.6% | −37.2% |
| Core target 3 | −45.5% | −47.0% |
| `halfHourFee` | −31.8% | −33.8% |

**When the market turns.** The plan learns its price from the last few hundred blocks. What if those were busy and the race is calm, or the other way round? 300 three-day races each, made of live stretches, share won:

| Duel | Busy before, calm race: as is / with the fix | Calm before, busy race: as is / with the fix |
|---|---|---|
| `fastestFee` | 99.3% / 99.0% | 100% / 100% |
| `fastestFee` whole numbers | 98.7% / 99.3% | 100% / 100% |
| Core target 2 | **91.3% / 97.7%** | 100% / 100% |
| Core target 3 | 99.7% / 99.7% | 100% / 100% |
| `halfHourFee` | 100% / 100% | 100% / 100% |

There are only 7 busy and 8 calm stretches to build from, so a difference of a point or two means nothing. Core target 2 is the thinnest duel, and the only one where the fix clearly helps.

**On two months of history** the plan won all 187 next-block races against the rebuilt `fastestFee`, with and without the fix, and 185 or 186 of 186 against the rebuilt `halfHourFee`. Within 2 blocks there are only stand-ins for Core. Against the hardest of them it won 80.7% without and 84.5% with the fix.

**So `duel6/…`** is `duel5/…` with the fix. It bids live from block 980,383, in the same rehearsal race. Which of the two gets frozen is decided on 17 December.

`experiments/pick_team.py` runs all teams through such races, whatever the market does, on every live block so far. It will pick the team.

**Tried and left out:**

- correcting the finished chances price by price, or the trained model's: about the same within 2 and 3 blocks, worse for the next block;
- a larger share for the formula (0.7 instead of 0.6): the same;
- a plan that forgets the past twice as fast: a little better when the market turns, a little worse on history.

### 26. The line changed, and five of mempool.space's servers went silent (16 December, 08:15 UTC)

**The fault.** Around 07:48 UTC the Mac's internet traffic stopped going through its VPN. Since then five of mempool.space's eight servers do not answer, among them all that hold the whole queue. The other three hold about 56% of it. On blocks 980,383 to 980,385 stage 2 therefore stood aside, the opponents' quotes came from one of those three, and the bids took 24 seconds, because the collector kept looking for a better server.

**What it would cost if it lasted.** On the live blocks, bidding without stage 2 cuts the saving against `halfHourFee` from 32% to 16%, and against Core by 3 to 5 points. The next-block duels hardly change.

**The fix.** Every server also has an address of the newer kind (IPv6), and on this line all eight answer there. The collector only used the older kind. Now it knows both, and goes on with the other one when a server gives no answer. If the line changes back, it finds its way back the same way. Live from block 980,386.

**Tested** in the made-up world, with one server that answers only at its second address: 300 of 300 blocks got their bids. On the real line all eight servers answered from the second round of questions on, and a complete look at the queue took 0.4 seconds.

### 27. A retrain that failed, and a test for a fee surge (16 December, 12:45 UTC)

**The fault.** The 12:20 UTC retrain stopped at its first step, the data download. The Mac's traffic goes through its VPN again, and there one of mempool.space's servers takes the call and then says nothing. The download always asked the first address it was given, which was that one. Trying again after 15 minutes would have failed the same way.

**The fix.** The download now asks the next of mempool.space's addresses when one does not answer (`data/connect.py`, three new tests). The collector has done so since section 24.

**What if fees surge during the frozen race?** Stage 2 learns from the live board only, and since 8 December the cheapest seat of mempool.space's first projected block has never been above 3.4 sat/vB there. On 4 and 5 December, blocks went up to 17. Does stage 2 go wrong at prices it has never seen? To find out I cut projected blocks from johoe's log for the two months before the board started, and gave them to today's stage 2. Log loss for the next block (lower is better):

| First projected block's cheapest seat | Blocks | Without stage 2 | With stage 2 |
|---|---|---|---|
| 2 to 4 sat/vB | 343 | 0.508 | 0.493 |
| 4 to 8 | 90 | 0.466 | 0.430 |
| 8 and more | 13 | 0.414 | 0.378 |

Within 2 and 3 blocks it looks the same: a little better with stage 2, or level. So it needs no extra guard for a surge. (Below 2 sat/vB this test says nothing: johoe's log is too coarse there, and that is where the live board has plenty of blocks of its own.)

### 28. A first look at the final choice: `duel6/…` (16 December, 13:05 UTC)

`experiments/pick_team.py` on the 493 live tips so far. 300 simulated three-day races per duel, team and market. Share won:

| Duel | Market | `duel4/…` | `duel5/…` | `duel6/…` |
|---|---|---|---|---|
| `fastestFee` | calm / calm after busy | 100% / 96.3% | 100% / 98.7% | 100% / 99.7% |
| `fastestFee` whole numbers | calm / calm after busy | 100% / 98.0% | 100% / 98.7% | 100% / 99.3% |
| Core target 2 | calm / calm after busy | 93.3% / 88.3% | 97.3% / 92.3% | 98.7% / 95.7% |
| Core target 3 | calm / calm after busy | 99.7% / 98.3% | 99.7% / 100% | 100% / 100% |
| `halfHourFee` | calm / calm after busy | 100% / 100% | 100% / 100% | 100% / 100% |

In the other markets (as it comes, busy, busy after calm) `duel5/…` and `duel6/…` won every race, and `duel4/…` at least 98.7%. `duel6/…` is best or level in every cell, so it is the likely finalist. The last run, with one more day of blocks, is on 17 December.

A caution: these races are strung together from the few calm and busy stretches of eight days, and I have been looking at the same blocks while building the teams. The real win chance is lower than these numbers.

**Tried in the queue formula and left out.** Both changed the cost at a given on-time rate by 2% at most, in either direction:

- *The real pace of blocks* since the last difficulty change (8% faster to 9% slower than one every 10 minutes) instead of a flat 10 minutes.
- *Blocks that take nothing below 1 sat/vB.* After a cheap block, 42% of the Ocean pool's blocks and 21% of ViaBTC's had their cheapest seat at exactly 1.0, even when they came quickly. For the other big pools it is 2 to 7%. That explains part of section 25. But nobody knows which pool finds the next block, and the chances already carry the average.

### 29. A hard stretch, and what past weekends say (16 December, 18:50 UTC)

**The stretch.** From 08:00 to 18:00 UTC (59 blocks) the cheapest seat jumped between 0.19 and 5.4 sat/vB, and every team's lead on cost shrank. `duel6/…` has raced in no other blocks. It is ahead on time in all five duels, but dearer in three: 2% against `fastestFee`, 9% against Core target 2 and 2% against Core target 3.

**Were its chances wrong? No.** It claimed 48.6 on-time bids for the next block and got 46, 53.6 and got 53 within 2, 51.1 to 54.6 and got 51 to 53 within 3. With one price picked afterwards, the same chances match the opponents' on-time counts for 12 to 44% less money. The plan had spent the saving on being on time, as it does early in a race, and the saving it counted on did not come.

**Does that habit lose races?** I ran the teams through the live blocks in their real order, from six different starts (9 December 00:00 to 16 December 00:00 UTC, 94 to 462 blocks) to now. `duel4/…`, `duel5/…` and `duel6/…` won all five duels from every start. From a seventh start, 51 blocks ago, `duel6/…` lost one duel by one block.

This is a better test than the races of section 28. Those are strung together from a few stretches, so the same blocks turn up in what the plan looks back on and in the race itself. The plan knows them too well, and the win rates come out too high. In the real order no block comes twice. But it is only one history, so it cannot give a win rate.

**Weekends.** The frozen race runs from Friday 07:00 to Monday 07:00 UTC, and the live board has not seen a weekend yet. In the two months of history there are eight such weekends. They look much like weekdays: the cheapest seat was at 1 sat/vB or more on 42% of the blocks, against 44%. Seven were like the live board so far, and one (4 December) had a fee surge. The plan on those weekends, in their real order, with `duel6/…`'s chances but no stage 2 (history has no projected blocks):

| Against | Weekends won | Ahead on time by | Cheaper by |
|---|---|---|---|
| `fastestFee`, rebuilt | 8 of 8 | 2.9 blocks | 16% |
| `fastestFee` whole numbers, rebuilt | 8 of 8 | 3.0 | 15% |
| `halfHourFee`, rebuilt | 7 of 8 | 5.8 | 33% |
| Within 2 blocks: 3 stand-ins for Core | 24 of 24 | 2.8 | 27% |
| Within 3 blocks: 6 stand-ins for Core | 43 of 48 | 7.8 | 30% |

The race lost to `halfHourFee` was the one with the fee surge: two blocks behind, 13% cheaper. After a surge fees fall, the opponent is on time on nearly every block, and there is nothing left to catch up on.

**So nothing changes.** Weekends are no special risk, and the plan holds up in the real order.

### 30. The last comparison but one, and a line that drops (17 December, 01:30 UTC)

**Live, all six teams now win all five duels.** `duel6/…` has caught up: after about 100 blocks it is 6% cheaper than `fastestFee` (8% in whole numbers), 21% and 29% cheaper than Core target 2 and 3, and 10% cheaper than `halfHourFee`. On time it is 3, 0, 5, 2 and 8 blocks ahead.

**Simulated three-day races** on the 546 live tips so far, 300 per cell, share won. The plain, the busy and the "busy after calm" markets are not shown: there the three teams won 99.3 to 100%.

| Duel | Market | `duel4/…` | `duel5/…` | `duel6/…` |
|---|---|---|---|---|
| `fastestFee` | calm / calm after busy | 99.3% / 94.0% | 100% / 99.3% | 100% / 98.7% |
| `fastestFee` whole numbers | calm / calm after busy | 99.3% / 92.0% | 99.7% / 96.0% | 100% / 96.3% |
| Core target 2 | calm / calm after busy | 98.0% / 89.7% | 99.7% / 94.0% | 100% / 98.0% |
| Core target 3 | calm / calm after busy | 100% / 99.0% | 100% / 100% | 100% / 100% |
| `halfHourFee` | calm / calm after busy | 100% / 100% | 100% / 100% | 100% / 100% |

`duel6/…` is best or within a point of the best everywhere, as in section 28, and stays the likely finalist.

**The same blocks in their real order,** from seven different starts to now: `duel4/…`, `duel5/…` and `duel6/…` won all five duels from the first six (120 to 488 blocks). From the last one, 77 blocks ago, `duel5/…` won all five, and the other two lost one next-block duel by a single block.

**Are the chances honest?** On the blocks `duel6/…` has bid on, as claimed at bid time and as it came out:

| Duel | Blocks | Ours: claimed, came | Theirs: claimed, came |
|---|---|---|---|
| `fastestFee` | 107 | 87.4, 85 | 82.6, 82 |
| `fastestFee` whole numbers | 107 | 88.4, 86 | 84.9, 86 |
| Core target 2 | 106 | 99.0, 98 | 95.8, 93 |
| Core target 3 | 105 | 101.2, 97 | 98.3, 95 |
| `halfHourFee` | 105 | 95.6, 95 | 86.2, 87 |

All within what luck explains. The same holds for `duel4/…` and `duel5/…`.

**Tried: another average, and no seventh team.** `duel6/…` averages two sets of chances, so the queue formula makes up 30% of it. I tried an even average of all three sets (40%) and the two formula-based ones alone (60%):

- *The chances get a little better.* On two months of history the log loss is 1 to 3% lower, and lower on 77 to 93% of the days, mostly in calm markets. On the live blocks, with stage 2, they are about level when calm and up to 3% better when busy.
- *The races do not.* In history I ran 93 or 94 three-day races against each of nine opponents. Every average won as many as `duel6/…`'s, give or take two. In the live simulation `duel6/…` is still best where it is tightest, Core target 2 in a calm race after a busy stretch: 98.0%, against 96.3% and 92.3%.

**The Mac's line drops now and then.** On 16 December all feeds went silent from 20:12 to 20:19 UTC, and again for two minutes from 23:03. A small tester caught the second one: nothing on the Mac had a connection, so it was the line, not mempool.space. No block came in those minutes, and the collector carried on by itself. A block that falls into such a gap is lost for both sides.

### 31. A quarter of the newest training blocks were missing (17 December, 12:00 UTC)

**The flaw.** For some blocks mempool.space's list gives the fees only as whole numbers: 0 or 1 instead of 0.19 or 1.02. The retrain then asks for that block's transactions. But it always asked the same server, left the block alone if that one had no exact figures either, and stopped asking once the block was about 200 blocks old. The models read the last six blocks, so one such block costs six training rows. From 5 to 17 December there were 115 of them, and they cost 422 of 1,605 rows: 26%, in the days that count most.

**The fix.** If the exact figures cannot be had, the retrain now works them out from the raw block, as the collector has done since section 14 (`data/repair_blocks.py`, three new tests). 78 of the 115 blocks had exact figures on mempool.space by now, and 37 were rebuilt. Ten of them had come in while the collector was watching: its own figures are within 0.6% of the new ones.

**What it brings.** Models trained day by day, with and without the missing rows, on the same tips from 5 to 17 December. Log loss, lower is better:

| Horizon | Tips | Without | With | Change |
|---|---|---|---|---|
| Next block | 1,175 | 0.2227 | 0.2188 | −1.7% |
| Within 2 | 1,144 | 0.2108 | 0.2016 | −4.4% |
| Within 3 | 1,115 | 0.2017 | 0.1946 | −3.5% |

That is the trained model alone. `duel6/…` also has stage 2, which sees mempool.space's own picture of the queue, and there nothing measurable is left: −0.4% to +1.0% on 572 live tips, within luck. So this makes the base sturdier, for instance when that picture is missing. It does not make the finalist clearly better. It is in use from the 12:20 UTC retrain on.

**Third comparison of the teams,** on the 572 live tips the old table had, 300 simulated races per cell, share won. In the markets not shown the three teams won 98 to 100%.

| Duel | Market | `duel4/…` | `duel5/…` | `duel6/…` |
|---|---|---|---|---|
| `fastestFee` | calm / calm after busy | 100% / 97.0% | 100% / 99.7% | 100% / 99.7% |
| `fastestFee` whole numbers | calm / calm after busy | 100% / 97.3% | 100% / 99.0% | 100% / 98.7% |
| Core target 2 | calm / calm after busy | 93.3% / 81.0% | 97.0% / 90.0% | 98.3% / 94.0% |
| Core target 3 | calm / calm after busy | 100% / 97.7% | 100% / 99.7% | 100% / 99.7% |
| `halfHourFee` | calm / calm after busy | 100% / 100% | 100% / 100% | 100% / 100% |

In the real order, `duel5/…` and `duel6/…` won all five duels from each of seven starts (103 to 514 blocks), with the old table and with the new one. So `duel6/…` it is, for all five duels. Core target 2 in a calm race after a busy stretch stays the thinnest spot. With the new table's 40 extra tips, `duel6/…` won only 88% there, in 400 other races. Those races are built from only 10 calm stretches, so a handful of blocks decides them.

**Tried on the race plan and left out:**

- *A better guess of the luck to come.* In 10 of 18 lost races the plan ended up bidding the minimum on every block. Cause: it counts the luck in such bids as if they could also win a block, which they cannot. But it only does so in the last 10 to 40 blocks, with the win chance already at 5% or less. With the luck counted correctly it won 87.0% instead of 88.2% in the thinnest spot, and the same in calm races. No gain, so the plan stays as it is.
- *Caring less about the size of the saving.* The plan counts a saving of 100% as 15 points of win chance. With 5 or 0 points it won 1.3 points more at best in the hard markets, and saved up to 5 or 18 points less.
- *More cautious options.* In 47 to 95% of its live bids `duel6/…` picked the most cautious of its four risk weights, 35% (section 23), so perhaps it wanted more. With 50% and 70% added it won up to 2 points more of the simulated races in the hard markets. But in the real order, from 13 starts, it won the same 65 of 65 races and saved 21% instead of 26%, and on two months of history it won 827 instead of 826 of 842. No real gain.

**The final team is already in place.** This morning's alarm rang on time, but I only got to it four hours later. The freeze must not hang on that. So five contestants named `final/…`, copies of `duel6/…`'s, have been on the board since block 980,539. They bid for practice until their race starts on 18 December at 07:00 UTC; only bids from then on count. Until then I can still replace them.

**A second count for the verdict.** `experiments/audit.py` counts a race again from the raw records and shares no code with the scorer or the verdict. It takes the cheapest seats from the retrain's own later download of the blocks, reads the opponents' prices again from the answers their sites gave, and checks the time of every bid. On `duel/…`'s 370 to 382 blocks since 14 December not one outcome comes out differently. One block's times do not fit: 980,327, on the evening of the bad line, which the old collector noted a second time after its bids.

### 32. The plan is too optimistic, and it does not matter (17 December, 13:10 UTC)

**First retrain with the repaired blocks,** 12:20 UTC: 28,471 rows instead of about 28,050. Of the 1,624 tips since 5 December 1,549 now have a training row, against 1,183 of 1,605 before. The new models beat the old ones on the latest blocks, and the final team's bids come from them since block 980,542.

**The flaw.** At the start of a race the plan expects to finish 16 to 30 blocks ahead on time. In the live blocks, replayed in order, it finishes 4 to 9 ahead. The reason: at every block it picks the price that looks best on the chance curve, and what looks best is partly luck. On 7,500 tips of history the lead it claims at the prices it uses is 4 points too high against `fastestFee` (12.5 blocks per 100 claimed, 8.1 real), about 2 points against the average stand-ins for Core, 4 and more against the toughest, and right against `halfHourFee`. On the live tips it is up to 3 points too high.

**Does a correction win more races?** I told the plan to expect 2 to 8 points less than the curve claims until the recent blocks say otherwise, and to trust its measured errors more or less than now. For this I wrote a race simulator that makes the same bids as the real plan (9,196 of 9,196) about 20 to 100 times faster.

| | As it is | 2 points less | 5 points less | 8 points less |
|---|---|---|---|---|
| History, 9 opponents, 186 races each: won | 97.8% | 97.7% | 97.6% | 97.5% |
| Live blocks, Core target 2, calm after busy, 400 races: won | 88.2% | 91.2% | 91.5% | 93.8% |
| Live blocks, seven other hard spots: won | 97.5 to 99.8% | 97.8 to 100% | 98.2 to 100% | 97.8 to 100% |
| Saving, live hard spots | 26% | 24% | 22% | 20% |

Only the thinnest spot gains, and in history the races that turned clearly calmer than the blocks before them were all won anyway (10 starts, 9 opponents, the plan as it is). The plan corrects itself as it sees the real score. So it stays as it is.

**The odds for tomorrow, as far as a simulation can tell.** Races of live stretches, but starting from the real last 600 blocks, as the final team will. 600 races per cell, `duel6/…`, share won:

| Duel | Three mixed days | Three busy days | Three calm days |
|---|---|---|---|
| `fastestFee` | 100% | 100% | 99.5% |
| `fastestFee` whole numbers | 100% | 100% | 100% |
| Core target 2 | 100% | 100% | 96.5% |
| Core target 3 | 99.8% | 100% | 100% |
| `halfHourFee` | 100% | 100% | 100% |

The usual caution: the plan has seen these blocks before, and there are only ten calm stretches. The real chances are lower. On two months of history, without stage 2, it won 98 to 100% of the races against rebuilt or average stand-ins and 85 to 98% against the toughest one.

### 33. The last look before the race: expensive practice, no change (17 December, 18:50 UTC)

**The 18:20 UTC retrain passed.** 28,502 rows, and the new models beat the live ones on the latest blocks (loss 2.073 against 2.358, 1.762 against 2.113, 1.511 against 1.839). The Mac's line dropped five times between 16:10 and 18:05 UTC. No block was lost and no bid was late.

**The final team's practice bids are expensive.** On its first 34 blocks it was on time 3 to 5 blocks more often than the opponents, but it paid more in four of the five duels. Team 6, which makes the same forecasts, on the same blocks:

| Duel | `final/…`: ahead, saving | `duel6/…`: ahead, saving |
|---|---|---|
| `fastestFee` | +5, −19% | +2, +1% |
| `fastestFee` whole numbers | +5, −11% | +2, −3% |
| Core target 2 | +3, −11% | +3, −4% |
| Core target 3 | +3, −6% | +3, +9% |
| `halfHourFee` | +3, +4% | +1, +19% |

Two reasons:

- These blocks were hard: they came slowly, and fees kept jumping between 0.2 and 4 sat/vB. Nobody saved much.
- In practice the final team always stands at the start line, with no lead and 500 blocks to go. There the plan buys on-time wins first and saves later. It does not count what it has already spent, because practice does not count. In the race it does.

**So does the plan recover if the race itself looks like this?** With the new blocks there are 662 live tips to test on:

| Test for `duel6/…`, five duels each | Won |
|---|---|
| Real order, from 7 different starts up to now | 35 of 35, 2 to 9 blocks ahead, 16 to 44% cheaper |
| Three days made only of the last 9 hours' stretches, 1,000 races | all, 11 to 26% cheaper |
| An expensive start, then calm days, 4 kinds, 4,000 races | 98.5 to 100% |
| Calm days, then an expensive end, 2 kinds, 2,000 races | all |
| From today's blocks into three calm days, 2,000 races | 95.5 to 100%; Core target 2 is the 95.5% |

`duel5/…` does about the same: 93.2% in that last, thinnest spot, and 99.5% against 98.8% for `fastestFee` in calm days. The usual caution applies: the plan has seen these blocks before, so the real chances are lower.

**Nothing changes.** The final team stays `duel6/…`, and the race starts by itself on 18 December at 07:00 UTC.

### 34. The race has started (18 December, 07:00 UTC)

**The last retrain before the race** (06:20 UTC) passed: 28,562 rows, and the new models beat the live ones on the latest blocks (loss 1.898 against 2.064, 1.766 against 1.887, 1.659 against 1.823). The retraining goes on during the race, as it did all week. That is part of the frozen system, not a change to it.

**Where the six teams stood when the race began.** All blocks each team bid on, from its first block to 18 December 07:00 UTC. Each cell: blocks ahead on time, and how much cheaper. All 30 duels are won (`experiments/results/standings_before_race.json`).

| Team | Blocks | `fastestFee` | whole numbers | Core target 2 | Core target 3 | `halfHourFee` |
|---|---|---|---|---|---|---|
| `duel/…` | 506 | +7, 10% | +7, 12% | +6, 29% | +6, 41% | +8, 10% |
| `duel2/…` | 504 | +7, 13% | +7, 18% | +5, 30% | +4, 40% | +9, 19% |
| `duel3/…` | 354 | +5, 13% | +6, 15% | +5, 31% | +3, 32% | +7, 21% |
| `duel4/…` | 351 | +5, 15% | +5, 17% | +6, 31% | +7, 32% | +8, 25% |
| `duel5/…` | 301 | +4, 16% | +5, 15% | +6, 31% | +6, 37% | +6, 19% |
| `duel6/…` | 242 | +4, 17% | +6, 10% | +6, 29% | +6, 32% | +7, 20% |

`final/…` practised on 95 blocks. It was 5 to 11 blocks ahead on time, but dearer against `fastestFee` (10%) and `halfHourFee` (4%), and 17 to 18% cheaper against Core. That is how it bids at the start line (section 33).

**The start.**

- At 07:00:06 UTC a scheduled job gave `duel4/…`, `duel5/…` and `duel6/…` the race's three days. They now race beside `final/…` for comparison. 15 contestants changed, only their start and end.
- The first block of the race, 980,637, came at 07:01 UTC. `final/…` bid 11 seconds later with no fallback: no lead yet, 432 blocks to go, looking back on the logged forecasts of 500 earlier tips. `duel6/…` made exactly the same five bids, as it should.
- The first bids against the opponents' quotes:
  - `fastestFee`: 1.516 against 1.512 sat/vB;
  - whole numbers: 2.04 against 2;
  - Core target 2: 2.087 against 4.192;
  - Core target 3: 2.02 against 3.301;
  - `halfHourFee`: 1.02 against 0.957.

**The bid record at the start** is committed, compressed: `live/record/bids_2026-12-18T0700Z.sqlite.xz` (3.8 MB; the database itself is 62 MB and grows about 22 MB a day, too big for git). Unpack it with `xz -dk`.

**A Claude restart** between about 02:10 and 05:06 UTC stopped only my helper jobs, which were restarted. The collector and the retraining run as login agents and missed nothing.

### 35. The first day of the race: all five duels won, and a gap of 27 minutes (19 December, 06:20 UTC)

**After 115 scored blocks,** about a quarter of the race:

| Duel | On time, us and them | Cost against theirs | Stricter line, us and them |
|---|---|---|---|
| `fastestFee` | 85, 72 | 3.0% less | 70, 54 |
| `fastestFee` whole numbers | 87, 72 | 4.3% less | 73, 53 |
| Core target 2 | 106, 102 | 13.9% less | 100, 98 |
| Core target 3 | 107, 106 | 2.3% less | 105, 100 |
| `halfHourFee` | 79, 66 | 3.2% less | 66, 57 |

**It bought its lead first.** As in practice (section 33), the plan paid for an early lead on time. After 61 blocks it was dearer in three duels, after 85 in four. Since then it has been spending that lead on cheaper bids. On the latest block it bid 0.29 sat/vB where mempool.space asked 1.0. The teams without the plan (`duel/…` to `duel3/…`) are 8 to 30% cheaper on the same blocks, but they are behind on time in eight of their fifteen duels, by 1 to 3 blocks.

**The odds from there.** After 85 blocks I simulated the rest of the race from exactly that standing. I used the team's own bids so far, then strings of live stretches: all of them, the last day's, the busy ones or the calm ones (400 races per duel and kind). It won 99.8 to 100% in every cell, 14 to 46% cheaper at the end. The usual caution: the plan has seen those blocks before, so the real odds are lower.

**A gap of 27 minutes.** At 05:40:48 UTC the Mac's VPN reconnected to a server that could not reach any of mempool.space's eight servers, though other sites worked. mempool.space itself was up for everyone else. Nobody could bid, so the race stood still. At 06:07:58 the VPN changed servers, and the next block was recorded 46 seconds later. It cost two blocks: 980,754 got no bids, and the bids on 980,755 came too late. Both are left out for both sides.

**Blocks so far:** 124 since the race began. One got no bids (the gap above). On six the bids came too late for everyone, each time because the next block followed within 25 seconds. No fallbacks.

**Retraining** goes on as before. At 00:20 UTC all three models beat the live ones on the latest blocks (2.029 against 2.167, 1.907 against 2.077, 1.755 against 1.850). The 06:20 result follows in the next section.

### 36. Two fifths of the race: all five still won, but Core target 3 is close (19 December, 12:35 UTC)

**After 146 scored blocks:**

| Duel | On time, us and them | Cost against theirs | Stricter line, us and them |
|---|---|---|---|
| `fastestFee` | 109, 98 | 7.0% less | 94, 76 |
| `fastestFee` whole numbers | 111, 98 | 8.1% less | 97, 75 |
| Core target 2 | 135, 131 | 11.3% less | 129, 126 |
| Core target 3 | 137, 136 | 0.9% less | 135, 130 |
| `halfHourFee` | 109, 96 | 8.6% less | 96, 87 |

**Core target 3 is the close one.** Both sides are nearly always on time there, so the lead hangs on three blocks: only we made 980,663 and 980,692, and only Core made 980,678. Our saving was 16.7% after 24 blocks, then 2.3% dearer after 48, 2.4% cheaper after 96 and 0.9% cheaper now.

**The odds from here,** simulated from this exact standing as in section 35 (400 races per duel and kind of market). Every cell comes out at 100% except one. If the rest of the race looks like the last 24 hours, we win Core target 3 in 83% of the races; in the others we end behind on time, never dearer. The plan's own estimate for that duel is 93%. The usual caution applies: the plan has seen those blocks before. Nothing changes, because the team is frozen.

**One fallback.** On 980,773 all seven teams bid the opponent's own quote, because the model refused its mempool snapshot as more than 15 minutes old. The feed itself was fresh, so the model must have picked an older snapshot than it needed. I have not traced why; it happened on one other block, on 14 December. It cost nothing, since both sides made the same bid. To look at after the race.

**A correction to section 35.** Two blocks had no bids by then, not one. The other is 980,653: the collector never saw it as the latest block, because 980,654 followed before its next look. So far the race has 156 blocks: 2 without bids, 7 with late bids, 1 fallback.

**The VPN** went off at 09:51 UTC and came back at 11:28. The collector carried on over the Mac's own line within about a minute. That line dropped out four more times, and the switch back caused one more gap, each shorter than a minute. No block was lost.

**Retraining:** all three new models beat the live ones at 06:20 UTC (2.123 against 2.383, 1.937 against 2.180, 1.665 against 1.937) and at 12:20 (2.145 against 2.273, 1.786 against 1.816, 1.441 against 1.506).

### 37. Half-way: four duels won, Core target 3 ahead on time but dearer (19 December, 18:35 UTC)

**After 180 scored blocks:**

| Duel | On time, us and them | Cost against theirs | Stricter line, us and them |
|---|---|---|---|
| `fastestFee` | 134, 121 | 8.6% less | 115, 98 |
| `fastestFee` whole numbers | 136, 122 | 10.1% less | 119, 97 |
| Core target 2 | 168, 160 | 8.1% less | 161, 155 |
| Core target 3 | 171, 167 | **1.8% more** | 168, 161 |
| `halfHourFee` | 140, 126 | 12.1% less | 124, 117 |

**What happened in Core target 3.** From 980,790 to 980,802 the cheapest seats cost about 0.2 sat/vB. Core asked 0.33 to 0.51 and was on time on 12 of those 13 blocks; the plan often bid 0.7 to 1.1 and gained nothing by it. Then Core went up to 0.91, and on three blocks in a row (980,810 to 980,812) that was just too low while our 1.02 to 1.10 was on time. So the lead grew from 1 block to 4, and the saving went from 0.9% to minus 1.8%.

**The odds from here** are better than six hours ago, because a lead is what the plan needs before it can bid low. Simulated from this exact standing (400 races per duel and kind of market), it won all 8,000 races. Core target 3 ends 5 to 6 blocks ahead and 8 to 18% cheaper. At noon its weakest cell was 83%. The usual caution applies: the plan has seen those blocks before.

**One block with a hole.** On 980,821 mempool.space's fee quotes did not answer for about 40 seconds, so neither side had a bid in the three mempool.space duels. The two Core duels went on as usual.

**So far:** 192 blocks, 2 without bids, 8 with late bids, 1 fallback. The VPN went off again at 18:24 UTC. Short dropouts go on, but no block was lost to them.

**Retraining** at 18:20 UTC: all three new models beat the live ones (2.126 against 2.440, 1.628 against 1.881, 1.243 against 1.413).

### 38. Five of five again (20 December, 00:35 UTC)

**After 211 scored blocks:**

| Duel | On time, us and them | Cost against theirs | Stricter line, us and them |
|---|---|---|---|
| `fastestFee` | 158, 146 | 11.8% less | 138, 122 |
| `fastestFee` whole numbers | 160, 147 | 13.3% less | 142, 121 |
| Core target 2 | 197, 188 | 10.2% less | 189, 182 |
| Core target 3 | 201, 197 | 2.2% less | 198, 191 |
| `halfHourFee` | 170, 156 | 15.5% less | 154, 147 |

**Core target 3 turned as the simulations expected.** Over the last 31 blocks the plan kept its lead of 4 and bid lower, so the cost went from 1.8% more to 2.2% less. The saving grew in the other four duels too, and their leads on time moved by at most one block.

**So far:** 223 blocks. All 31 since the last check had bids from both sides, none late, despite ten short dropouts. The VPN came back at 19:32 UTC.

**Retraining** at 00:20 UTC: all three new models beat the live ones (2.028 against 2.288, 1.297 against 1.510, 0.909 against 1.032).

### 39. Two thirds of the race: five of five, by wider margins (20 December, 06:35 UTC)

**After 244 scored blocks:**

| Duel | On time, us and them | Cost against theirs | Stricter line, us and them |
|---|---|---|---|
| `fastestFee` | 184, 174 | 15.0% less | 159, 145 |
| `fastestFee` whole numbers | 186, 175 | 16.2% less | 163, 143 |
| Core target 2 | 227, 218 | 12.6% less | 215, 212 |
| Core target 3 | 230, 227 | 6.0% less | 226, 220 |
| `halfHourFee` | 199, 185 | 17.8% less | 181, 173 |

**The plan is spending its leads,** as designed: the savings grew in all five duels, while three leads shrank by 1 or 2 blocks. Core target 3 has the thinnest lead, 3 blocks.

**So far:** 256 blocks. All 33 since the last check had bids from both sides, none late, despite nine short dropouts.

**Retraining** at 06:20 UTC: all three new models beat the live ones (1.884 against 2.149, 1.164 against 1.394, 0.787 against 0.988).

### 40. Three quarters of the race: five of five (20 December, 12:35 UTC)

**After 274 scored blocks:**

| Duel | On time, us and them | Cost against theirs | Stricter line, us and them |
|---|---|---|---|
| `fastestFee` | 211, 202 | 17.3% less | 184, 169 |
| `fastestFee` whole numbers | 213, 203 | 18.7% less | 188, 167 |
| Core target 2 | 256, 247 | 12.7% less | 242, 239 |
| Core target 3 | 260, 257 | 5.9% less | 255, 249 |
| `halfHourFee` | 229, 215 | 20.3% less | 210, 202 |

**So far:** 288 blocks: 3 without bids, 9 with late bids, 1 fallback. New since the last check: 980,897 was never seen as the latest block, and 980,899 was followed by the next block within 22 seconds.

**Retraining** at 12:20 UTC: all three new models beat the live ones (1.777 against 1.916, 1.052 against 1.155, 0.743 against 0.766).

**Disk space to watch.** The Mac's free space fell from 31 to 20 GB in six hours. It is not this project, whose files total under 3 GB. The race needs about 0.2 GB more, but a full disk would stop the bids from being saved, so the alarm now also rings below 8 GB.

### 41. Twelve hours to go: five of five (20 December, 18:35 UTC)

**After 311 scored blocks:**

| Duel | On time, us and them | Cost against theirs | Stricter line, us and them |
|---|---|---|---|
| `fastestFee` | 242, 236 | 18.6% less | 213, 198 |
| `fastestFee` whole numbers | 243, 237 | 20.2% less | 216, 196 |
| Core target 2 | 289, 280 | 12.0% less | 271, 268 |
| Core target 3 | 297, 294 | 4.9% less | 288, 282 |
| `halfHourFee` | 266, 252 | 22.4% less | 243, 235 |

**The next-block leads shrank** from 9 and 10 blocks to 6 each. The plan took cheap chances there and missed three or four blocks that mempool.space made. On the latest block it bid 1.015 against mempool.space's 1.0, so it is guarding what is left.

**The odds from here,** simulated from this exact standing as before: all 8,000 races won, ending 2 to 11 blocks ahead on average and 6 to 31% cheaper. The plan's own estimate is lowest for Core target 3, at 94%. The usual caution applies: the plan has seen those blocks before.

**So far:** 327 blocks: 4 without bids, 9 with late bids, 1 fallback. The only one lost since the last check is 980,944, which was never seen as the latest block.

**Retraining** at 18:20 UTC: all three new models beat the live ones (1.665 against 1.854, 0.981 against 1.063, 0.656 against 0.675). **Disk space** is back at 27 GB.

### 42. Six and a half hours to go: five of five (21 December, 00:35 UTC)

**After 345 scored blocks:**

| Duel | On time, us and them | Cost against theirs | Stricter line, us and them |
|---|---|---|---|
| `fastestFee` | 272, 266 | 18.7% less | 243, 228 |
| `fastestFee` whole numbers | 273, 267 | 20.5% less | 246, 226 |
| Core target 2 | 319, 310 | 13.0% less | 301, 298 |
| Core target 3 | 329, 326 | 4.0% less | 320, 314 |
| `halfHourFee` | 298, 284 | 24.8% less | 275, 267 |

**Every lead held** since 18:35: 6, 6, 9, 3 and 14 blocks. The market is calm (thresholds near 0.22 sat/vB), so the plan bids cheap again: 0.306 for the next block against mempool.space's 1.0. Core target 3 is the narrow one. Its saving slipped from 4.9% to 4.0%, and the plan puts its own chance there at 94% (99.9% for the other four).

**The odds from here,** simulated from this exact standing: 7,997 of 8,000 races won. The three lost ones are all Core target 3 falling behind on time, never on cost. On average the races end 2.6 to 10.7 blocks ahead and 5 to 32% cheaper. The usual caution applies: the plan has seen those blocks before.

**The side view** (mempool.space asked again a minute later): the next-block duel is level on time, 249 each, and 20% cheaper, so it would still count as a win.

**So far:** 360 blocks: 4 without bids, 9 with late bids, 1 fallback, none new since the last check. Block 980,995 came first with raw fee rates only; the effective ones arrived 12 minutes later, so it is scored like the rest.

**Retraining** at 00:20 UTC: all three new models beat the live ones (1.521 against 1.813, 1.028 against 1.207, 0.656 against 0.791). **Disk space** fell to 21 GB free. This whole worktree takes 1.5 GB, so the drop comes from elsewhere. The alarm rings below 8 GB.

### 43. Last check before the finish: five of five (21 December, 06:35 UTC)

**After 380 scored blocks:**

| Duel | On time, us and them | Cost against theirs | Stricter line, us and them |
|---|---|---|---|
| `fastestFee` | 302, 298 | 21.4% less | 271, 258 |
| `fastestFee` whole numbers | 303, 299 | 22.9% less | 274, 256 |
| Core target 2 | 353, 344 | 14.9% less | 334, 331 |
| Core target 3 | 364, 361 | 4.2% less | 354, 348 |
| `halfHourFee` | 333, 319 | 26.9% less | 309, 301 |

**The next-block leads shrank** from 6 to 4. In the 35 new blocks we made 30 and mempool.space 32. Their 1.0, the usual floor, made nearly every block in this calm market. The plan bid 0.3 to 0.7 and missed three that they made (981,001, 981,004 and 981,011), while they missed one we made (980,998). The other leads held at 9, 3 and 14. About three blocks are left before 07:00. The plan's own estimate is 100% for four duels and 99.98% for Core target 3, and all 8,000 simulated races are won.

**The side view turned against us** on the next block. Against mempool.space asked again a minute later, we are on time 273 against 276 and 274 against 276, though still 22 to 24% cheaper, so under that view those two duels would lose. The race rule compares quotes taken at the same moment, where we lead by 4. The other three duels win the side view too. The verdict will say so.

**So far:** 398 blocks: 4 without bids, 11 with late bids, 1 fallback. In both new late ones (981,008 and 981,017) the next block turned up while we were still bidding, so they drop out for both sides. Block 981,034 is still waiting for its effective fee rates.

**Retraining** at 06:20 UTC, the last one of the race: all three new models beat the live ones (1.463 against 1.573, 0.870 against 0.938, 0.549 against 0.561). **The VPN** is off now. Since 00:35 there were four short dropouts between 03:38 and 04:47 UTC, the longest about 90 seconds, and none cost a block. **Disk space:** 19.9 GB free.

### 44. The verdict: five of five (21 December, 08:15 UTC)

**We won all five duels.** Over the three frozen days (18 December 07:00 to 21 December 07:00 UTC), `final/…`'s bids were on time at least as often as each opponent's and cheaper on average, on the same 383 or 384 blocks: 3 to 13 blocks ahead on time and 4 to 27% cheaper. A second, separate download of the blocks (`experiments.audit`) agrees with every bid: none wrong, no outcome turned round.

The verdict as `uv run python -m experiments.verdict` prints it (also in `experiments/results/verdict.json`):

**5 of 5 duels won.**

| Duel | Blocks | On time: us / them | Average cost: us / them | Saving | Result |
| --- | --- | --- | --- | --- | --- |
| mempool.space/fastestFee | 383 | 303 / 300 | 119.4 / 152.7 sats | 21.8% | won |
| mempool.space/fastestFee-integer | 383 | 304 / 301 | 122.0 / 159.0 sats | 23.3% | won |
| bitcoin-core/target-2 | 384 | 354 / 347 | 127.6 / 150.0 sats | 14.9% | won |
| bitcoin-core/target-3 | 384 | 369 / 366 | 115.2 / 120.2 sats | 4.1% | won |
| mempool.space/halfHourFee | 383 | 337 / 324 | 58.8 / 80.9 sats | 27.3% | won |

How solid is it?

| Duel | Caught only by us / only by them | Against the quote a minute later | Stricter line, on time: us / them | Emergency copies of their quote |
| --- | --- | --- | --- | --- |
| mempool.space/fastestFee | 19 / 16 | lost, -4 on time, 23% cheaper | 272 / 260 of 383 | 1 |
| mempool.space/fastestFee-integer | 21 / 18 | lost, -3 on time, 24% cheaper | 275 / 258 of 383 | 1 |
| bitcoin-core/target-2 | 12 / 5 | won, +5 on time, 15% cheaper | 335 / 334 of 384 | 1 |
| bitcoin-core/target-3 | 5 / 2 | won, +2 on time, 4% cheaper | 359 / 353 of 384 | 1 |
| mempool.space/halfHourFee | 15 / 2 | won, +10 on time, 29% cheaper | 313 / 306 of 383 | 1 |

Day by day:

| Duel | Day 1 | Day 2 | Day 3 |
| --- | --- | --- | --- |
| mempool.space/fastestFee | won, +13 on time, 5% cheaper | lost, -3 on time, 27% cheaper | lost, -7 on time, 35% cheaper |
| mempool.space/fastestFee-integer | won, +15 on time, 6% cheaper | lost, -4 on time, 28% cheaper | lost, -8 on time, 38% cheaper |
| bitcoin-core/target-2 | won, +4 on time, 13% cheaper | won, +5 on time, 12% cheaper | lost, -2 on time, 27% cheaper |
| bitcoin-core/target-3 | won, +1 on time, 2% cheaper | won, +2 on time, 12% cheaper | lost, +0 on time, 7% dearer |
| mempool.space/halfHourFee | won, +13 on time, 5% cheaper | won, +1 on time, 34% cheaper | lost, -1 on time, 47% cheaper |

The other teams, over the same days:

| Duel | duel | duel2 | duel3 | duel4 | duel5 | duel6 |
| --- | --- | --- | --- | --- | --- | --- |
| mempool.space/fastestFee | lost, -1 on time, 17% cheaper | lost, -1 on time, 21% cheaper | won, +1 on time, 5% cheaper | won, +2 on time, 11% cheaper | won, +3 on time, 19% cheaper | won, +3 on time, 22% cheaper |
| mempool.space/fastestFee-integer | lost, -1 on time, 18% cheaper | lost, -1 on time, 21% cheaper | won, +0 on time, 12% cheaper | won, +3 on time, 17% cheaper | won, +3 on time, 21% cheaper | won, +3 on time, 23% cheaper |
| bitcoin-core/target-2 | won, +2 on time, 24% cheaper | won, +2 on time, 17% cheaper | won, +3 on time, 16% cheaper | won, +8 on time, 8% cheaper | won, +6 on time, 13% cheaper | won, +7 on time, 15% cheaper |
| bitcoin-core/target-3 | won, +1 on time, 23% cheaper | won, +0 on time, 13% cheaper | won, +3 on time, 8% cheaper | won, +4 on time, 2% cheaper | won, +4 on time, 5% cheaper | won, +3 on time, 4% cheaper |
| mempool.space/halfHourFee | lost, -3 on time, 30% cheaper | lost, -3 on time, 38% cheaper | won, +0 on time, 27% cheaper | won, +16 on time, 18% cheaper | won, +12 on time, 24% cheaper | won, +13 on time, 27% cheaper |

The simplest rules against the same quotes:

| Duel | the last block's price | the average of the last 6 | the last block's price plus a margin |
| --- | --- | --- | --- |
| mempool.space/fastestFee | lost, -87 on time, 40% cheaper | lost, -57 on time, 38% cheaper | lost, -45 on time, 38% cheaper |
| mempool.space/fastestFee-integer | lost, -88 on time, 42% cheaper | lost, -58 on time, 41% cheaper | lost, -46 on time, 40% cheaper |

**How solid it is, in plain words:**

- **Against Bitcoin Core and `halfHourFee`, the win holds up.** It survives both checks: the opponent asked again a minute later, and the stricter line.
- **Against mempool.space's next-block estimate it is narrow.** We are about 22% cheaper, but on time only 3 blocks more often in 383. Asked a minute later, when it knew more than we did, mempool.space is on time 3 or 4 blocks more often than us, while we are still 23 to 24% cheaper.
- **The race plan won it on day 1.** It bought a lead on time first (all five duels won that day) and spent it on cheaper bids afterwards, as designed (sections 19 and 33). Taken alone, day 3 loses all five duels, and Core target 3 that day is level on time and 7% dearer. The rule judges the three days together, so the win stands, but a product would need steadier bids.
- **The other teams:** `duel3/…`, `duel4/…` and `duel5/…` also win all five, and `duel6/…` matches `final/…`, its copy. The first two teams lose three duels by 1 to 3 blocks on time, while 17 to 38% cheaper.
- **The simplest rules** (the last block's price, the average of the last 6, the last price plus a margin) lose the next-block duels by 45 to 88 blocks on time, while 38 to 42% cheaper.

**Winding down:** the login agents are removed (`live/launchd.sh uninstall`), so the collector and the retrain loop stopped at 08:15 UTC, after block 981,039. The final bid record (1,202 blocks, 44,084 bids, integrity checked) is committed compressed as `live/record/bids_2026-12-21T0815Z.sqlite.xz`.

**To bring this back to the main checkout** (after review): merge this branch into `main`. In the main checkout, unpack the record with `xz -dc live/record/bids_2026-12-21T0815Z.sqlite.xz > live/bids.sqlite`, and copy `models/` and `data/processed/` from this worktree, since git does not carry them. Then `live/launchd.sh install` there starts the collector and the retrain loop again.

### 45. Back to the main checkout (21 December, 09:00 UTC)

After the verdict, at the user's request:

- **Merged:** `main` was fast-forwarded to this branch (89 commits). Nothing is pushed.
- **Moved into the main checkout,** since git does not carry them: the full bid record (44,084 bids, blocks up to 981,039, integrity checked), `models/`, the processed tables and 98 new raw files. Main's older processed tables are kept in `data/processed/before-merge-2026-12-21/`.
- **Checked:** `uv sync` added the new packages, and all 148 tests pass in the main checkout.
- **Running again:** the login agents were installed from the main checkout and run there since 09:00 UTC. On start, the collector recorded the seven blocks it had missed (981,040 to 981,046) as a gap. The next retrain is at 12:20 UTC.
- **Not in main:** the last commit of the 14 December branch (5c8d462, its end-of-run note in `docs/training-log.md`). This branch never had it.
- **This worktree** is no longer used, and its copies of the data are now stale.

### 46. Steady bids: a race plan without an end (22 December, 05:00 UTC)

**The fault.** `final/…` plans for the race's finish line, 21 December 07:00 UTC. After it, the plan has one block left at every tip, so it stopped paying for reliability. In the first 78 to 80 blocks after the race it was level or behind on time in all five duels, worst against `halfHourFee` (47 on time against 58).

**The fix.** `Rolling` in `model_a/duel_policy.py` is the same plan with a finish line that is always 72 blocks away, and a score that covers only our bids on the last 144 blocks. The five new contestants are `steady/…`. They use the same models and steps as `final/…`, which is switched off.

**How the two numbers were chosen.** On two months of history (18 October to 13 December, 9 stand-in opponents, no stage 2) and on the live blocks before the race. 38 pairs were tried on each. Everything from 108 to 216 blocks back and 36 to 108 ahead does about the same, so the choice is not a fine one. "Restart" is a new three-day race every three days.

| History, mean over 9 opponents | One-day windows won | Three-day windows won | Saving |
|---|---|---|---|
| Steady, 144 back and 72 ahead | 86% | 93% | 22% |
| Restart | 65% | 83% | 27% |

**One look at the blocks since the race began** (18 to 22 December, 460 to 462 blocks), which played no part in the choice:

| Duel | On time: steady / them | Cost: steady / them | Saving |
|---|---|---|---|
| `fastestFee` | 79.9% / 76.6% | 146.1 / 161.8 sats | 10% |
| `fastestFee` whole numbers | 80.3% / 76.8% | 149.1 / 169.1 sats | 12% |
| Core target 2 | 90.5% / 87.7% | 138.4 / 163.3 sats | 15% |
| Core target 3 | 93.5% / 91.8% | 125.7 / 133.1 sats | 6% |
| `halfHourFee` | 86.1% / 82.8% | 75.5 / 88.8 sats | 15% |

- **All five won,** and never behind on time over any three days. The price of steadiness is a smaller saving, about 11% on average.
- **Core target 3 is the thin one:** dearer than Core in a third of the three-day windows, which overlap heavily (460 blocks hold only about one independent three-day stretch).
- **Still a replay.** The live record of `steady/…` starts empty.

**Live code against the replay.** Fed block by block through a copy of the bid log, the live code makes the same bid as the replay on 94 to 100% of the blocks since the race, with the same on-time counts. The rest differ where the log has gaps.

**The page** now scores `steady/…` from its first block and shows the race result on its own line, as an earlier bidding plan. `experiments/rolling.py` has the study.

### 47. Published, with new commit ids (22 December)

Before the repo was published, its history was rewritten to take a few planning notes out of old documents and to tidy the commit messages. No code, data or result changed, but every commit got a new id. `live/frozen.json` is left as it was written on 17 December, so the commit it names, `5f5d173`, is `9712431` in this history. The commit `5c8d462` (section 45) was never part of it.
