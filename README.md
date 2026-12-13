# BTC Lab: learning ML by predicting Bitcoin fees

A short learning project from 8 to 11 December 2026. I wanted to learn how models are trained by building one on real data: a small neural network that predicts the lowest fee that gets a Bitcoin transaction into the next block. The networks are written from scratch in numpy, with no ML framework, so every step of training is visible.

**Status: paused.** This was meant to be the first two days of a seven-day course (fee predictor, then a fine-tuned local LLM and an agent that migrates a wallet before a simulated quantum deadline). I got through Day 0 (data) and Day 1 (training) and stopped there to move on to AI agents. [PLAN.md](PLAN.md) has the full plan and a detailed log of every result.

**Headline result: none of my models beat the simple rule "bid what the last block cost, plus a small margin".** The closest one cost 7% more for the same on-time rate.

## Results

### The fee predictor (Model A)

Each bid is scaled by a margin tuned so that it would have been on time 76% of the time. "Cost" is what a 140 vB transaction would pay. The models trained on 1 June to 31 October 2026 and are compared on 1 to 14 November 2026 (1,674 blocks).

| Bid | Cost per bid | Against the rule |
|---|---|---|
| **Last block's price × 1.11** (the rule) | **160.3 sats** | |
| Two hidden layers (16 × 16), predicts the change, pinball loss | 170.8 sats | +7% |
| Linear, predicts the change, pinball loss | 180.6 sats | +13% |
| Two hidden layers (16 × 16), predicts the price, pinball loss | 182.8 sats | +14% |
| Linear, predicts the price, squared-error loss | 234.3 sats | +46% |

The test split (15 November to 8 December 2026) was never used to pick or tune a model. Since nothing beat the rule on validation, no model was run on it.

Why the rule wins: the fee market changed under the model. From late September 2026 a cheap camp of blocks near 0.12 sat/vB appeared, and on 18 October the 0.3 to 0.9 sat/vB middle band vanished, so blocks now pay about 0.12 or about 1 sat/vB. On the first validation window, jumps of more than 4.5 times from one block to the next made up 2.3% of training rows and 25.7% of validation rows. Moving the validation window later did not change the outcome.

### Live benchmark

`live/collector.py` watched mainnet from 8 December 2026 11:47 UTC to 9 December 23:18 UTC (about 35 hours, 199 blocks seen live). On each new block it froze every contestant's bid before the next block arrived, then scored the bids once later blocks existed. Next-block bids, 192 scored each:

| Contestant | On time | Mean cost (140 vB) |
|---|---|---|
| Last block's price | 61% | 173.6 sats |
| Average of the last 6 blocks | 58% | 173.0 sats |
| mempool.space `fastestFee` | 73% | 210.5 sats |
| mempool.space `fastestFee`, whole numbers | 72% | 224.6 sats |

References at longer horizons (not comparable with the table above): Bitcoin Core target 2 was on time 89% of the time within 2 blocks for 265.3 sats; mempool.space `halfHourFee` was on time 81% within 3 blocks for 136.5 sats; Core target 6 was on time 79% within 6 blocks for 124.8 sats.

"On time" is a proxy: a bid counts if it is at or above the lowest threshold of the next k blocks. It cannot prove that a given transaction would have confirmed. Model A never joined the live board.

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
- **Regimes shift.** Validate on the most recent weeks, and expect a model trained on last month to be wrong about this one.

[docs/blog-draft.md](docs/blog-draft.md) tells the story at more length.

## What is in the repo

| Path | What it is |
|---|---|
| `core/` | The single definition of a block's threshold (`threshold.py`), fee percentiles from a block's transactions, mempool snapshot handling and block-arrival matching, and the 22 model inputs (`features.py`) |
| `data/` | Scripts that pull block fee data from mempool.space and Jochen Hoenicke's minute-by-minute mempool log, repair whole-number blocks and build the Parquet tables |
| `model_a/` | The training dataset (two eras, split by time with gaps) and the evaluation that scores bids like the live benchmark |
| `learn/` | The training scripts in learning order: one knob, two knobs, 22 inputs, pinball loss, two hidden layers with hand-written backprop and Adam, and predicting the change instead of the price |
| `live/` | The live benchmark: collector, contestants, scorer, report, and `bids.sqlite`, the full bid log |
| `game/` | Save the Sats rules, fixed strategies, the hindsight oracle and the score-spread check |
| `tests/` | 47 tests, including the leakage rule (no input may be newer than the moment of prediction) and a numerical check of backprop |
| `reports/`, `research_notes/` | A survey of Bitcoin post-quantum proposals, written for the migration game |
| `PLAN.md`, `TECH_DESIGN.md` | The plan, the design and the day-by-day results |

`learn/pinball.py` still has its two loss functions as stubs, left as an exercise. The same loss is implemented in `learn/hidden_layers.py`.

## Running it

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run python -m live.report
```

The tests and the live report run without the historical data. Everything else needs about 1.3 GB of data, which is not in the repository. Pulling it makes tens of thousands of requests to mempool.space, rate-limited to 3 per second by default.

```bash
uv run python -m data.fetch_blocks --start 951975 --end 979273
uv run python -m data.fetch_mempool_log --start 2026-05-31 --end 2026-12-09
uv run python -m data.repair_blocks --start 951974 --end 979273
uv run python -m data.build_tables
uv run python -m model_a.dataset
uv run python -m model_a.evaluate
uv run python -m learn.change_target
```

Those commands cover June to December 2026, which is all the `learn/` scripts use. Stopping at the same end block and date keeps the numbers comparable with the ones above. The other periods, with the same three steps for each:

| Period | Blocks | Mempool log |
|---|---|---|
| 2023 and 2024 | 769,856 to 877,335 | 2022-12-31 to 2025-01-02 |
| December 2017 to January 2018 | 496,932 to 507,015 | 2017-12-01 to 2018-02-01 |
| April to May 2021 | 677,223 to 685,718 | 2021-04-01 to 2021-06-01 |

## Data sources

- Per-block fee statistics and block transaction summaries: the [mempool.space](https://mempool.space) API.
- Minute-by-minute mempool history since December 2016: [Jochen Hoenicke's mempool log](https://johoe.jochen-hoenicke.de/queue/).
- Bitcoin Core fee estimates in the live benchmark: Blockstream's Esplora API.

Built with [Claude Code](https://claude.com/claude-code).
