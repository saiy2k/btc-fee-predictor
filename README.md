# BTC Lab: learning ML by predicting Bitcoin fees

A learning project, started on 8 December 2026: predict the lowest fee that gets a Bitcoin transaction into the next block, by building and training models on real data. My first networks are written from scratch in numpy, with no ML framework, so every step of training is visible. None of them beat a one-line rule. Models trained by Claude Code, in two autonomous runs under rules I fixed up front, did.

**Headline result: in a three-day live race against mempool.space and Bitcoin Core (18 to 21 December 2026), the predictor won all five duels:** on time at least as often on the same 383 or 384 blocks, and 4 to 27% cheaper. The win over mempool.space's next-block estimate is narrow; see [the race](#the-live-race).

**Status:** the predictor still bids live on every block, now with a steadier bidding plan made for running without an end. Next is a public page that shows its bids next to the fee services' own.

## Results

### The live race

Every setting was frozen before the start. At each new block our bid was locked in next to the estimators' quotes, before the next block arrived. A duel is won if our bids are on time at least as often *and* cost less on average, on the same blocks. Costs are for a 140 vB transaction.

| Against | Blocks | On time: us / them | Average cost: us / them | Saving |
|---|---|---|---|---|
| mempool.space `fastestFee`, next block | 383 | 303 / 300 | 119.4 / 152.7 sats | 22% |
| the same in whole numbers | 383 | 304 / 301 | 122.0 / 159.0 sats | 23% |
| Bitcoin Core target 2, within 2 blocks | 384 | 354 / 347 | 127.6 / 150.0 sats | 15% |
| Bitcoin Core target 3, within 3 blocks | 384 | 369 / 366 | 115.2 / 120.2 sats | 4% |
| mempool.space `halfHourFee`, within 3 blocks | 383 | 337 / 324 | 58.8 / 80.9 sats | 27% |

How far to trust it:

- **Narrow against mempool.space's next-block estimate.** Asked again a minute later, when it knew more than we did, mempool.space was on time 3 or 4 blocks more often than us, though still dearer.
- **Won over three days, not on each of them.** The plan bought a lead on day 1 and spent it afterwards. Day 3 alone loses all five duels.
- **Our model reads mempool.space's data and quotes** as inputs, so it builds on that estimator rather than replacing it.
- **Three days is short.** Blocks come in stretches, so 384 of them are far fewer than 384 independent tests.

That plan was made for a race with an end, and fell behind once the race was over. Since 22 December a steadier plan bids instead. Replayed on the 460 blocks from 18 to 22 December, which were not used to choose its settings, it wins all five duels with a saving of 6 to 15%. Its live record has only just started. [docs/beat-mempool-core-log.md](docs/beat-mempool-core-log.md) logs the whole run; the verdict is section 44 and the steady plan section 46.

### The first model that beat the rule (Model A, 14 December)

Every contestant is compared at the same reliability: on time 76% of the time. "Cost" is what a 140 vB transaction would pay. A bid is on time if it is at or above the next block's threshold (its 10th-percentile fee rate). For "within 6 blocks", it must be at or above the lowest threshold of the next 6.

**The 14 December run: rolling weeks, then the sealed test.** Each week, and from round 6 each day, the model is trained only on what was known before it starts, then bids through it. Settings were chosen on the dev weeks, frozen, and then run once on the sealed test.

| Window | Next block: rule | Next block: Model A | Within 6: rule | Within 6: Model A |
|---|---|---|---|---|
| Dev weeks, 18 Oct to 14 Nov (used to choose everything) | 117.2 sats | 96.7 (−18%) | 40.6 sats | 18.9 (−53%) |
| **Sealed test, 15 Nov to 8 Dec (opened once)** | **165.4 sats** | **139.3 (−16%)** | **64.0 sats** | **28.5 (−55%)** |
| After the test, 8 to 14 Dec | 131.0 sats | 126.8 (−3%) | 59.0 sats | 39.1 (−34%) |

- **The rules:** "last block's price × margin" for the next block, and "lowest of the last 6 blocks × margin" for within 6 blocks. Each margin is tuned so the rule is on time 76% of the time. These were the strongest simple rules; "average of the last 6" did worse at both.
- **Uncertainty:** resampling whole days, the sealed-test win holds in 97% of resamples for the next block (90% range −27.5% to −1.8%) and 100% for within 6 blocks. With the knob set each morning from the past 3 days, as a live bidder would, the sealed-test costs at exactly 76% are 140.1 against 167.7 and 30.1 against 64.0.
- **Caveat:** after the test, the next-block result is too uncertain to call (90% range −14% to +18%). It was a short window, with an expensive stretch on 8 to 10 December.

What Model A is:

- **It prices every candidate bid.** A LightGBM classifier estimates, for any bid g, the chance that g is on time. Each block then takes the cheapest bid worth taking, with one price on lateness tuned to reach 76% overall. When the model is sure the next block will be cheap it bids low; when it's a coin flip it pays up.
- **It is retrained every day with a short memory.** A row 4 days old counts half as much as today's. The fee market shifts within days, and this was the biggest single gain.
- **Its inputs:** the 22 original inputs, plus "queue physics": how soon the queue paying at least 1 sat/vB fills a block at the current arrival rate, and so the chance the next block is cheap.

**Earlier: my numpy networks (8 to 11 December).** These were trained on 1 June to 31 October 2026 and compared on 1 to 14 November 2026 (1,674 blocks). This is a fixed split, so the numbers are not comparable with the table above.

| Bid | Cost per bid | Against the rule |
|---|---|---|
| **Last block's price × 1.11** (the rule) | **160.3 sats** | |
| Two hidden layers (16 × 16), predicts the change, pinball loss | 170.8 sats | +7% |
| Linear, predicts the change, pinball loss | 180.6 sats | +13% |
| Two hidden layers (16 × 16), predicts the price, pinball loss | 182.8 sats | +14% |
| Linear, predicts the price, squared-error loss | 234.3 sats | +46% |

Why they lost: the fee market changed under the model. From late September 2026 a cheap camp of blocks near 0.12 sat/vB appeared, and on 18 October the 0.3 to 0.9 sat/vB middle band vanished. Since then, blocks pay about 0.12 or about 1 sat/vB. A model trained on months of the old market can't follow that.

I put the 16 × 16 network on the rolling weeks too, with the same daily retraining and short memory. It stayed above the rule: +5% retrained weekly, +9% retrained daily. With Model A's job (pricing every bid) it did worse still, +15%. So the win needs both the job and the tool. My guess, not yet tested: trees can cut exactly at the prices the blocks cluster on (about 0.12 to 0.15, and whole sat/vB), while a small network smooths those jumps out.

### Live benchmark

`live/collector.py` watches mainnet. On each new block it freezes every contestant's bid before the next block arrives, then scores the bids once later blocks exist.

**8 to 9 December** (about 35 hours, 199 blocks seen live). Next-block bids, 192 scored each:

| Contestant | On time | Mean cost (140 vB) |
|---|---|---|
| Last block's price | 61% | 173.6 sats |
| Average of the last 6 blocks | 58% | 173.0 sats |
| mempool.space `fastestFee` | 73% | 210.5 sats |
| mempool.space `fastestFee`, whole numbers | 72% | 224.6 sats |

References at longer horizons (not comparable with the table above): Bitcoin Core target 2 was on time 89% of the time within 2 blocks for 265.3 sats; mempool.space `halfHourFee` was on time 81% within 3 blocks for 136.5 sats; Core target 6 was on time 79% within 6 blocks for 124.8 sats.

**Model A against mempool.space and Core.** Their past bids can't be replayed, but the blocks they bid on from 8 to 10 December fall inside the after-the-test window, where Model A was also walked forward. On those blocks everyone is scored against the same threshold. Model A and the rule have their knob set, with hindsight, to each estimator's own on-time rate:

| Estimator (8 to 10 December) | On time | Its cost | Model A at that rate | Simple rule at that rate |
|---|---|---|---|---|
| mempool.space `fastestFee`, next block (172 blocks) | 74.4% | 215.8 sats | 218.9 (+1%) | 187.7 (−13%) |
| Bitcoin Core target 6, within 6 blocks (167 blocks) | 82.6% | 140.7 sats | 118.5 (−16%) | 95.9 (−32%) |

On this expensive two-day stretch the simple rules beat everyone, Model A included. Model A matched `fastestFee` and beat Core by 16%.

**On 14 December** Model A bid live next to the rules, mempool.space and Core (`model-a/cdf-h1` and `model-a/cdf-h6`) for about 3 hours, 20 blocks. On the 11 blocks where everyone bid, it was on time as often as the rule (9 of 11) for 64 sats against 70, and `fastestFee` paid 146. That is far too few blocks to mean anything. The real finding: Model A could bid on only 11 of 19 blocks. When a new block's fee figures first arrive as whole numbers it refuses, because it was only trained on repaired figures. It got one before the race (training log, section 20).

"On time" is a proxy: a bid counts if it is at or above the lowest threshold of the next k blocks. It cannot prove that a given transaction would have confirmed.

### Save the Sats score-spread check

A check that the planned migration game separates good and bad strategies: 1,709 games of 100 blocks on March to December 2023, each with the same 100-UTXO wallet of 13.5 million sats.

| Strategy | Median sats lost | Score (0 = migrate immediately, 100 = hindsight oracle) |
|---|---|---|
| Oracle | 43,812 | 100 |
| Rule-based | 79,588 | 65 |
| Trickle (ten UTXOs every ten blocks) | 125,725 | 18 |
| Migrate immediately | 156,937 | 0 |
| Panic late | 218,542 | −83 |
| Overpay (three times the going rate) | 310,462 | −177 |

## Lessons

- **Build the simple baseline first, and score it the way you will be scored.** "Copy the last block" was hard to beat, and a 5 to 11% margin on it lifted its on-time rate from 63% to 76%.
- **Lower loss is not a cheaper bid.** The linear model's squared error on validation was 1.11 against the rule's 1.58, yet its bids cost 46% more: squared error made it hedge between the cheap and the 1 sat/vB camps, so it needed a 2.7 times margin to be on time.
- **Most of the bugs were in the data, not the model.** Whole-number fee figures turned out to be a different measure, not a rounded one. A first threshold rule handed the hindsight oracle falsely cheap blocks in 26% of games. A quarter of live blocks carried a header time later than the moment the collector first saw them, so lining history up on header times would have leaked the future into training. Dropping rows that could not be matched selected on the answer.
- **When the market shifts, retrain often and forget fast.** One fixed split trained on months of an old market could not win. Retraining every day with a 4-day memory could.
- **Model the decision, not a number.** Predicting one fee and adding a margin stayed near the rule. Estimating the on-time chance of every possible bid, then picking the cheapest worth taking, is what won.
- **A plan with a deadline needs a deadline.** The race bidder was tuned to finish ahead, and kept playing the last block for ever once the race ended.
- **Seal the test and open it once.** The 14 December run chose everything on the dev weeks, froze it, then ran the sealed weeks once. An independent review afterwards still caught two overclaims in the write-up.

[docs/blog-draft.md](docs/blog-draft.md) tells the story at more length.

## What is in the repo

| Path | What it is |
|---|---|
| `core/` | The single definition of a block's threshold (`threshold.py`), fee percentiles from a block's transactions, mempool snapshot handling and block-arrival matching, and the 22 model inputs (`features.py`) |
| `data/` | Scripts that pull block fee data from mempool.space and Jochen Hoenicke's minute-by-minute mempool log, repair whole-number blocks and build the Parquet tables |
| `model_a/` | The bidding policies (`duel_policy.py`); the queue formula and stage 2, which read the waiting transactions; the fixed-split dataset and evaluation (`dataset.py`, `evaluate.py`); the extra inputs and queue physics (`wide.py`); the rolling-week scoreboard (`walkforward.py`); the contestants (`models.py`); and the live model trainer (`live_model.py`) |
| `experiments/` | The races' simulators, standings, audit and verdict; every round of the 14 December run, the one-look sealed test (`final_verdict.py`), the after-test checks, the knob study, the comparison with mempool.space and Core, and their saved results |
| `learn/` | The training scripts in learning order: one knob, two knobs, 22 inputs, pinball loss, two hidden layers with hand-written backprop and Adam, and predicting the change instead of the price |
| `live/` | The live benchmark: collector, contestants, scorer, report and the retrain loop. `live/record/` holds the compressed bid log up to the end of the race |
| `web/` | The fee page: plain HTML, CSS and JavaScript, and the script that builds its data |
| `game/` | Save the Sats rules, fixed strategies, the hindsight oracle and the score-spread check |
| `tests/` | 173 tests, including the leakage rule (no input may be newer than the moment of prediction), a numerical check of backprop, and checks that the scoreboard only trains on known outcomes |
| `reports/`, `research_notes/` | A survey of Bitcoin post-quantum proposals, written for the migration game |
| `PLAN.md`, `TECH_DESIGN.md`, `docs/` | The original plan and design, the log of the 14 December run, the log of the race, and the plan for the web page |

`learn/pinball.py` still has its two loss functions as stubs, left as an exercise. The same loss is implemented in `learn/hidden_layers.py`.

## Running it

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
xz -dc live/record/bids_2026-12-21T0815Z.sqlite.xz > live/bids.sqlite
uv run python -m live.report
uv run python -m experiments.standings --since 2026-12-18T07:00 --until 2026-12-21T07:00 --prefix final/
```

The last command prints the race's standings again from the bid log. On a Mac, LightGBM may also need `brew install libomp`.

All of that runs without the historical data. Everything else needs about 1.3 GB of data, which is not in the repository. Pulling it makes tens of thousands of requests to mempool.space, rate-limited to 3 per second by default.

```bash
uv run python -m data.fetch_blocks --start 951975 --end 979273
uv run python -m data.fetch_mempool_log --start 2026-05-31 --end 2026-12-09
uv run python -m data.repair_blocks --start 951974 --end 979273
uv run python -m data.build_tables
uv run python -m model_a.dataset
uv run python -m model_a.evaluate
uv run python -m learn.change_target
```

Those commands cover June to December 2026, which is all the `learn/` scripts use. Stopping at the same end block and date keeps the numbers comparable with the ones above. The 14 December run also pulled blocks up to 980,072 and the mempool log up to 14 December. With that data in place:

```bash
uv run python -m model_a.wide
uv run python -m experiments.h1_round10
uv run python -m model_a.live_model --k 1
uv run python -m model_a.live_model --k 6
```

These build the wide table with the extra inputs, score a round on the rolling weeks, and train the live next-block and 6-block models that the collector loads. `experiments/final_verdict.py` re-opens the sealed test and refuses to run without a flag that says so.

The other periods, with the same three data steps for each:

| Period | Blocks | Mempool log |
|---|---|---|
| 2023 and 2024 | 769,856 to 877,335 | 2022-12-31 to 2025-01-02 |
| December 2017 to January 2018 | 496,932 to 507,015 | 2017-12-01 to 2018-02-01 |
| April to May 2021 | 677,223 to 685,718 | 2021-04-01 to 2021-06-01 |

## Data sources

The bid log and the results here contain figures from these services. Thanks to all of them; the data is theirs, and the licence below covers only this project's own code and text.

- Per-block fee statistics and block transaction summaries: the [mempool.space](https://mempool.space) API.
- Minute-by-minute mempool history since December 2016: [Jochen Hoenicke's mempool log](https://mempool.jhoenicke.de/).
- Bitcoin Core fee estimates in the live benchmark: Blockstream's Esplora API.
- Other fee services on the page: [Strike](https://bitcoinchainfees.strike.me), [Augur](https://github.com/block/bitcoin-augur) by Block, and [Bitcoiner.live](https://bitcoiner.live), whose data is under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use only.

## Licence

[MIT](LICENSE).

Built with [Claude Code](https://claude.com/claude-code).
