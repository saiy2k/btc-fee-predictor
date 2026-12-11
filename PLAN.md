# BTC Lab — 7-day AI crash course

Revised 8 December 2026. This is the original plan with changes from several rounds of review. The changes are listed at the end.

**Goal** — Learn to train models and build agents through two public challenges.

1. **Live Bitcoin fees.** Can our small neural network beat established estimators and frontier models on mainnet by recommending lower fees at equal or better estimated confirmation reliability?
2. **Save the Sats.** Can our local Bitcoin agent preserve more sats than Claude, OpenAI models, simple strategies and humans during a simulated quantum migration?

One project hosts two independent leaderboards. The live benchmark continues after launch. Week one delivers a working comparison, even if it is too early to declare a winner.

**Time:** 3–4 hours/day, approximately 25 hours. This is tight; see the cut order under "Public showcase".
**Hardware:** M2 Pro Mac, 16 GB RAM.
**Public project:** Save the Sats.

## 1. The game

Q-Day arrives in 100 blocks. Every contestant starts with the same simulated wallet containing 100 UTXOs.

They must decide:

- Which UTXOs to migrate.
- When to migrate.
- How to batch transactions.
- How much to pay in fees.
- When to increase fees.

Rules:

- **Wallet:** 100 UTXOs with small, uneven values (roughly 5k–500k sats), so some are not worth migrating when fees are high. Each UTXO carries an exposure tag (key already public, or hashed and never spent) for later use.
- **Deadline:** anything not confirmed by Q-Day is lost.
- **Destination:** each migration output costs 43 vbytes, the size every current post-quantum output design shares.
- **Settings, not constants:** the deadline (default 100 blocks) and an optional cost cap are parameters of the game.
- **Scenarios:** windows of real history, chosen to include fee-spike periods. No synthetic demand is added.

**Primary score:** bitcoin preserved after fees at Q-Day. The leaderboard shows it as sats lost, so small differences stay visible.
**Secondary score:** position relative to two reference points, the "migrate immediately" baseline (0) and the hindsight-best oracle (100). A contestant that does worse than the baseline scores below zero.
**Winner:** whoever preserves the most bitcoin across the unseen scenarios.

## 2. Bitcoin simulator

Replay real historical Bitcoin network activity. The design is committed only after Day 0 has checked which historical data can actually be obtained.

**Day 0 decision:**

| Data found on Day 0 | Simulator design |
|---|---|
| Blocks and mempool snapshots | Expected design: block-based confirmation; contestants see past blocks and mempool snapshots |
| Blocks only | Fallback: block-based confirmation; contestants see past blocks only |
| A ready-to-use archive of transaction arrival times | Stretch: full transaction-level replay with simulated mining, only if it still fits Day 2 |

Full replay is the stretch option because it needs an archive that records when each transaction first appeared, and simulated mining is days of plumbing.

**Decided on Day 0 (8 December 2026): the expected design.** Per-block fee figures and 1-minute mempool snapshots are both obtainable for the whole period. No public archive of transaction arrival times was found, so full replay is out for the PoC. Details are in "Day 0 results" below.

The expected design:

| Component | Source |
|---|---|
| Block arrival times | Historical blockchain |
| Fee levels per block | Historical block data |
| Mempool view shown to contestants | Historical mempool snapshots (pending transactions by fee level) |
| Confirmation rule | A transaction confirms in block N if it was broadcast before N and its feerate is at or above that block's marginal feerate |
| Quantum migration | Hypothetical transaction rules |
| Q-Day | Fixed deadline of 100 blocks |

**Marginal feerate of a block:** the 10th-percentile feerate of the transactions in that block, in sat/vB, never below the relay floor. Two exceptions, added on Day 0 after checking the rule against the data:

- A block holding only the coinbase confirms nothing.
- A block well short of full (under 3,900,000 weight units) takes its 10th percentile capped at 1 sat/vB.

The first version read "if the block is not full, it is the minimum relay feerate". That priced empty blocks and blocks from pools with smaller templates at the floor in the middle of a fee spike, and the oracle picks exactly those blocks. The feerates are effective ones (a low-fee parent is rated with the child that pays for it), which is why the 10th percentile is safe from that distortion.

- Each contestant gets a separate copy of the same scenario. Future blocks and future snapshots stay hidden.
- Dates and block heights are stripped from what contestants see, so a model cannot recall what fees did in a famous week.
- Train and test scenarios are split by time, with a gap between them.
- A scenario is one JSON file, so the same rule runs in the browser for human play.

**Approximations to disclose:**

- Contestants are price-takers. Their transactions do not displace anyone else's, and mining is not simulated.
- The feerate needed to enter a block is approximated by that block's 10th-percentile feerate.
- History contains nobody else rushing to migrate, so the game understates a real Q-Day.

## 3. What we build

### Model A — Fee predictor

A small neural network trained **from scratch** on historical Bitcoin data.

- **What it predicts:** the lowest feerate, in sat/vB, that would confirm within the next k blocks under the simulator's rule. That is the minimum of the marginal feerates of blocks N+1 to N+k, predicted at the moment block N arrives.
- **Horizons:** start with k = 1 (the next block). k = 6 and k = 24 are optional extra outputs.
- **Preferred input:** historical mempool snapshots alongside recent blocks. Block-only features are the fallback. The inputs follow the Day 0 decision.
- **Leakage rule:** every input must already exist at the moment the prediction is made, which is when block N arrives. A snapshot taken after that moment is not allowed, even if it predates the block being predicted.
- **Baseline:** "the next value equals the last one", meaning the marginal feerate of block N is used as the prediction. It is hard to beat because fees are strongly autocorrelated.

**Learn:** Weights, loss, gradient descent, neural networks and forecasting.

### Live mainnet fee benchmark

Start with the next block. Extend to 6 and 24 blocks later. Read public mainnet data without broadcasting transactions or requiring a local full node.

- **Contestants.** Model A, last-block and recent-average baselines, mempool.space recommendations, Bitcoin Core estimates where accessible, Claude and an OpenAI model. Record exact versions, settings, units and each source’s intended horizon. Show recommendations with different or unspecified deadlines separately as references. Check the horizon Core actually returns.
- **Before each outcome.** On observing block N, freeze the inputs available then. Give competing predictive models the same snapshot. Record external quotes as received. Save the tip, timestamps, model version, target and bid in sat/vB before the next block arrives. Mark late or missing entries. Never backfill predictions.
- **After k blocks.** Automatically score each frozen bid against the minimum threshold from section 2 over those blocks. Show estimated on-time rate and mean quoted cost in sats for the same fixed transaction size, including bids that missed. Label this a proxy based on observed blocks. It cannot establish whether a particular transaction would have confirmed or what a user actually paid.
- **Fair comparisons.** Compare each pair on the same blocks and horizon. Publish sample counts, missing forecasts and results across quiet and congested periods, classified from information available at prediction time. Keep historical training results separate.
- **Winning.** Aim for lower average quoted cost with at least the competitor’s estimated on-time rate. Report trade-offs and uncertainty. Keep collecting if results are sparse or inconsistent. Tune on earlier data and test each new version on future blocks only.

### Model B — Bitcoin migration LLM

A small open-weight language model running locally, fine-tuned with LoRA. Start with a 0.5–1.5B model for fast experiments on the Mac.

- **Training labels:** the hindsight-best action at each step, computed by the oracle.
- **Training inputs:** past information only.
- **Action format:** kept very simple, because a model this small will often produce invalid output before fine-tuning.
- **Objective:** measure the fine-tuned model against the base model on the same scenarios and explain the result. Fine-tuning is allowed to fail; measuring the change is the lesson.
- **Sanity check:** first overfit on a handful of examples, so an honest failure can be told apart from a bug.

**Learn:** Transformers, tokenisation, model weights, training datasets, LoRA and evaluation.

### Agent — Autonomous wallet manager

An agent loop built from scratch with interchangeable language models.

Tools:

- Inspect the wallet.
- Read recent blocks and the mempool snapshot.
- Forecast fees using Model A.
- Submit migration transactions.
- Increase fees.
- Wait and reassess.

**Learn:** Tool calling, memory, planning, autonomous execution and agent evaluation.

## 4. Schedule

| Day | Topic | What gets built | Done when |
|---|---|---|---|
| 0 (prep) | None; plumbing | Data availability checked first; simulator design chosen from what exists; data pulled; game checked for score spread | The design is decided, data is on disk and the gap between strategies is large enough for a leaderboard |
| 1 | Neural networks and training | Train Model A and start logging live bids | Compare against the last-value baseline and verify the first timestamped forecasts |
| 2 | Historical replay and simulation | Simulator, the two baselines and the oracle | A full game runs and is scored |
| 3 | Transformers and open weights | A small local LLM inspected and running; tokenisation explored | The model answers prompts on the Mac |
| 4 | Agents | Agent loop with tools; Claude and the local LLM play | Both finish games with valid actions |
| 5 | Fine-tuning | LoRA on the local LLM | Both models are measured on the same scenarios and the result is explained |
| 6 | Evaluation | Score matured live bids and run agents on 20+ unseen migration scenarios with and without Model A | Two separate leaderboards with sample counts |
| 7 | Visualisation and storytelling | Publish both boards, replay, human challenge, writeup and X post | Live scoring continues after launch |

**Day 0 order:**

1. Check which historical data exists and can be downloaded: blocks, mempool snapshots, transaction arrival times.
2. Choose the simulator design from the table in section 2, and confirm the marginal-feerate definition against the data.
3. Pull the data.
4. Run the score-spread check on development scenarios. Keep final test windows untouched.
5. Check live feeds, available estimator horizons and model access. Set up logging and automatic scoring for Day 1.

**Who writes what:**

- **You:** the training loop (Day 1), the agent loop (Day 4) and the LoRA training script (Day 5).
- **AI:** the data pipeline, live benchmark plumbing, the simulator and the website.

## 5. Migration contestants

- Migrate immediately — the simple baseline. Agents can do worse than this.
- Rule-based fee-aware strategy.
- Hindsight-best oracle — the upper bound, not a real contestant.
- Claude.
- OpenAI model.
- Astra, if distinct and available.
- Original open-weight LLM.
- Your fine-tuned LLM.
- Human players.

Compare performance with and without the fee predictor. Run LLM contestants at a fixed temperature.

## 6. Public showcase

A simple interactive website featuring:

- Animated block and mempool replay.
- Migration progress for each contestant.
- Live mainnet fee leaderboard with timestamped predictions, estimated reliability and quoted costs.
- Migration leaderboard ranked by sats preserved.
- Human-playable challenge.
- Shareable result cards.
- Open-source code and learning notes.

Use prerecorded migration runs for visitors. The live fee collector runs independently. If API costs limit participation, sample LLM forecasts on a predefined schedule and compare on matched blocks.

**Cut order if time runs short:** share cards first, then the animated mempool, then Astra, then the with/without-predictor comparison for every contestant. Keep the human-playable challenge; it is the hook.

## 7. Learning ground rules

- Train a model on Day 1.
- Understand concepts through small numerical examples.
- Write the important code yourself.
- Let AI handle repetitive plumbing.
- Experiment, break things and explain the results.
- Keep training and evaluation scenarios separate.
- Prioritise understanding over production polish.

## 8. Explicitly out of scope

- Building a complete GPT from scratch.
- Reinforcement learning.
- Complex multi-agent systems.
- Random quantum events.
- Simulated rush demand.
- Broadcasting real bitcoin transactions. The live benchmark is read-only.
- Price prediction.
- Additional public projects.

## 9. X launch

> I spent 7 days learning AI from scratch.
>
> I trained a neural network on Bitcoin blockchain data, fine-tuned an open-weight LLM and built an autonomous agent on my Mac.
>
> My fee predictor is competing against established estimators on live Bitcoin blocks. You can follow the results.
>
> Then I challenged my agent to save its bitcoin before Q-Day, replaying actual Bitcoin network history.
>
> Can you beat my AI?

**Target:** One week, two trained models, one autonomous agent framework and one shareable Bitcoin experiment.

The rule-based strategy with Model A may beat every LLM, and the fine-tuned model may not beat the base model. Both are honest results, so the launch post should not depend on the opposite.

## 10. Open questions

- Which Claude and OpenAI versions to use, and whether Astra is a separate contestant. No API key for either is set up on the Mac yet; they are needed by Day 4, and earlier if the language models join the live benchmark.
- Where the live collector runs. It works on the Mac, but every hour the Mac sleeps is a gap in the record. A small always-on server is still to be chosen.
- How often the language models bid in the live benchmark, and the on-time rate Model A's bid should aim for.
- Whether one block ahead is the right first horizon for Model A. Since June 2026 nearly half the blocks (46%) have a threshold of 1 sat/vB or more and the rest sit well under it, and the next block lands on the same side as the last one only 72% of the time. See "Day 0 results".

Answered on Day 0:

- Which historical data is available: blocks and 1-minute mempool snapshots, no transaction arrival times.
- Whether the game separates contestants: yes, in fee-spike periods by 2–7% of the wallet between the immediate baseline and the oracle.

Settled on 8 December 2026:

- The day order (simulator on Day 2, transformers on Day 3) is approved.
- The 10th-percentile threshold is accepted as a simulation approximation.
- Model A starts with a one-block horizon; 6 and 24 blocks are optional.
- Full mining simulation stays a stretch goal.

## 11. After the PoC

Out of scope here. The survey of post-quantum proposals is in [reports/Bitcoin post quantum proposals survey.md](reports/Bitcoin%20post%20quantum%20proposals%20survey.md).

## 12. Day 0 results

Done on 8 December 2026. Commands are at the end of this section.

### What data exists

| Wanted | Found | Source |
|---|---|---|
| Fee levels per block | Yes, for any block | mempool.space API, 15 blocks per call |
| Mempool snapshots | Yes, every minute since December 2016 | Jochen Hoenicke's mempool log |
| Transaction arrival times | No usable archive | One four-day academic capture from 2021; other collections are shared on request only |

So the simulator uses the expected design: block-based confirmation, with past blocks and mempool snapshots visible to contestants.

### What is on disk

| Table | Rows | Covers |
|---|---|---|
| `data/processed/blocks.parquet` | 153,380, one per block | December 2017–January 2018, April–May 2021, 2023, 2024 and June 2026 to now, with no missing heights in any of them |
| `data/processed/mempool_snapshots.parquet` | 1,505,484, one per minute | the same periods |

Some blocks only came with Bitcoin Core's whole-number fee figures, which are a different measure and read lower (see "What Day 0 changed"). `data/repair_blocks.py` recomputes such a block's figures from its transaction list, one call per block. It was run on 8–9 December 2026 on every period in use. Empty blocks have no fee figures and are not counted.

| Period | Blocks | Whole-number before repair | Left after |
|---|---|---|---|
| Other-era test, December 2017–January 2018 | 10,084 | 3,697 | 1 |
| Other-era test, April–May 2021 | 8,496 | 3,159 | 14 |
| January–February 2023, unused | 8,837 | 5,473 | 5,473, not repaired |
| Development, March–December 2023 | 45,065 | 1,801 | 10 |
| Gap, first two weeks of 2024, unused | 2,016 | 11 | 11, not repaired |
| Test, rest of 2024 | 51,562 | 1,088 | 0 |
| June 2026 to 8 December 2026 | 27,300 | 8,766 | 87 (140 until a second run on 9 December) |

What is left:

- **Ten development blocks.** mempool.space has no effective feerates for them: its transaction list and its block endpoint were each asked six times. They stay marked `fee_precision = 'int'`, and no game may touch them.
- **87 recent blocks**, all from the last two and a half days before the pull (heights 978,917–979,239). mempool.space only had raw feerates for them. Of the 140 left on 8 December, a second run on 9 December repaired 53; the rest still came back raw. Model A's dataset skips any row that touches them.
- **Fifteen other-era blocks**: 502,888, and 677,916, 678,842, 678,907, 679,321, 679,879, 679,949, 680,761, 681,366, 682,105, 682,538, 683,496, 684,257, 684,511 and 685,024. Each was asked for six times and only ever came back with raw feerates. Unlike the recent ones they are unlikely to improve with time. They stay marked `fee_precision = 'int'`, and no game may touch them.

The test periods were repaired without looking at their fee levels or outcomes.

Proposed use of the periods:

| Period | Heights | Role |
|---|---|---|
| December 2017–January 2018 | 496,932–507,015 | Other-era test scenarios. Downloaded, not analysed. |
| April–May 2021 | 677,223–685,718 | Other-era test scenarios. Downloaded, not analysed. |
| March–December 2023 | 778,693–823,757 | Development and training scenarios; also Model A training, validation and test (section 13) |
| First two weeks of 2024 | 823,758–825,773 | Gap, unused |
| Rest of 2024 | 825,774–877,335 | Test scenarios. Downloaded, not analysed. |
| June 2026 to now | from 951,975 | Model A, which has to compete at today's fee levels. Model A also trains on March–December 2023 for its spikes (section 13). |

January and February 2023 are left out: most of those blocks only have whole-number fee figures, and the mempool was often empty.

**Why two other-era windows, added on 9 December 2026.** Every development and test scenario would otherwise come from the 2023–24 inscription era, whose spikes came from a small group minting in bursts. A migration rush would look more like many ordinary holders moving coins at once, closer to the retail rush of December 2017 and the bull market of spring 2021. The two windows are a test set only: never trained or tuned on, and kept separate on the leaderboard, so it can show whether a strategy still holds up outside the era it was built in. The first 144 blocks of each window serve only as history for the first game.

**Why not the whole chain.** Mempool snapshots start in December 2016, so earlier blocks could only support the blocks-only fallback design. Before about 2015, blocks were rarely full, so fees stayed near the minimum and strategies could not differ. The rest of 2017–2022 would mean around 300,000 more blocks, about a third of them needing a repair call each, for little gain in a seven-day PoC. Old fee patterns would also mislead Model A, which has to bid at today's fee levels. The full range may be worth pulling for the product's simulator.

### Score spread

1,709 games on the development period, one starting every 25 blocks, all with the same 100-UTXO wallet of 13.5 million sats. Run on 9 December 2026, after the repair. A further 84 games were skipped because their history or play touches one of the ten blocks that still have whole-number figures.

| Strategy | Median sats lost | Mean loss, share of wallet | Score (0 = immediate, 100 = oracle) |
|---|---|---|---|
| Oracle | 43,812 | 0.80% | 100 |
| Rule-based | 79,588 | 1.74% | 65 |
| Trickle (ten UTXOs every ten blocks) | 125,725 | 2.76% | 18 |
| Migrate immediately | 156,937 | 2.46% | 0 |
| Panic late (wait until five blocks remain) | 218,542 | 3.70% | −83 |
| Overpay (three times the going rate) | 310,462 | 4.92% | −177 |

The last three are deliberately naive, to stand in for agent mistakes.

The gap between the immediate baseline and the oracle depends on the fee level before the game starts, taken as the median threshold of the previous 144 blocks:

| Fee level before the game | Games | Median gap in sats | Share of wallet |
|---|---|---|---|
| Under 10 sat/vB | 680 | 47,469 | 0.35% |
| 10–30 | 562 | 94,326 | 0.70% |
| 30–100 | 337 | 291,350 | 2.16% |
| 100 and over | 130 | 962,521 | 7.12% |

**Verdict: the game separates contestants.** Calm periods still put tens of thousands of sats between strategies; spikes put hundreds of thousands to millions. The rule-based strategy reaches 65, which leaves room above it for an agent.

**What the repair changed.** The first run, on 8 December, still used whole-number figures for 1,801 blocks. On the 1,709 games common to both runs, the oracle's loss rose in 316 (18%) and fell in none. Where it changed, it rose by a median 6%, and four-fold or more in the worst tenth. Its mean loss rose 4%. The other strategies moved by 0.2% or less, except trickle at −2%. The verdict is unchanged, but the oracle had been handed falsely cheap blocks in nearly a fifth of games.

Consequences for the plan:

- **Scenarios come from 2023–2024**, plus the two other-era test windows. At today's fees of 3 sat/vB or less, the whole wallet moves for about 20,000 sats, 0.15% of its value, so strategies can barely differ.
- **Pick scenarios by the fee level before the game**, which uses no hindsight and can be applied to the test period without looking at outcomes. For example, most games from levels above 30 sat/vB, and a few calm ones for contrast.
- **The secondary score needs a floor when displayed.** Never migrating scores about −12,500.
- **Each scenario needs the 144 blocks before it**, or a contestant at block 0 cannot tell whether fees are high.
- **No scenario may touch a block with whole-number figures**, in its 144-block history or its 100 game blocks. `game/spread_check.py` already skips such games; the scenario builder on Day 2 must do the same.

### What Day 0 changed

- **The marginal feerate rule** (section 2). The first version priced three kinds of block at the floor by mistake: empty blocks, full blocks from pools with smaller templates, and not-full blocks from miners that refuse fees under 1 sat/vB. On the development period that handed the oracle a falsely cheap block in 26% of games and understated its loss by 38%.
- **Whole-number fee data is a different measure, not a rounded one.** mempool.space answers from several backends. Some return its own figures: percentiles of effective feerates, counted by transaction. Others return Bitcoin Core's block statistics: percentiles of each transaction's own feerate, counted by block weight, in whole sat/vB. The second reads lower, and by more than rounding:
  - Of the 8,620 recent blocks repaired in the main pass, 22% were low by a whole sat/vB or more. Half the blocks whose true 10th percentile was between 1 and 2 had read 0.
  - Of 30 sampled blocks from the 2023 development period, 12 were low by more than rounding, two of them by a factor of 4 to 5 (20 against 101, and 5 against 18).

  The fetcher asks again and keeps the fractional answer; blocks where none could be had are marked, and `data/repair_blocks.py` recomputes them. The three periods in use are now repaired, apart from the 97 blocks listed under "What is on disk".
- **Raw feerates cannot stand in for effective ones.** A block's transaction list sometimes arrives with each transaction's own feerate instead of the effective one, mostly in the first hours after the block. In a sample of recent blocks, the 10th percentile of raw feerates was a median 0.43 times the effective figure. The live collector marks such a block, scores nothing against it, and asks again with each new block until the effective figures arrive.
- **Fees today sit mostly below 1 sat/vB.** Nodes relay down to 0.1 sat/vB since mid-2025. Since June 2026, 46% of blocks have a threshold of 1 sat/vB or more (median 1.2, and 3.1 at the 90th percentile) and 54% sit under 1. The lower group has drifted down month by month:

  | Month of 2026 | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
  |---|---|---|---|---|---|---|---|
  | Median threshold of blocks under 1 sat/vB | 0.68 | 0.50 | 0.51 | 0.37 | 0.28 | 0.12 | 0.13 |
  | Share of blocks at 1 sat/vB or more | 61% | 47% | 47% | 42% | 35% | 41% | 62% |

  The next block lands on the same side of 1 sat/vB as the last one 72% of the time: 70% after a block at 1 or more, 75% after a block under 1. These figures are from the repaired table.
- **Thresholds jump from block to block.** In 2023 the typical move was 10%, and 1.8 times in the worst tenth of cases. Since June 2026 it is 1.30 times typically and 3.8 times in the worst tenth, because blocks hop between the two groups. A block found quickly digs deeper into the mempool; one found after a long wait is dearer.
- **The last-block baseline is weaker today.** "Same as the last block" beat rolling averages on the 2023 data. On blocks since June 2026 its bid would have been on time 62% of the time. That is the number Model A has to beat.

### Live benchmark

`live/collector.py` watches for each new block, freezes a mempool snapshot and the outside quotes, writes every contestant's bid with its own timestamp, and scores bids once enough later blocks exist. Contestants logging now:

| Contestant | Horizon | Note |
|---|---|---|
| Last-block baseline | 1 block | |
| Average of last 6 blocks | 1 block | |
| mempool.space `fastestFee` | 1 block | from `/api/v1/fees/precise` |
| mempool.space `fastestFee`, whole numbers | 1 block | the older endpoint; floor of 1 sat/vB |
| mempool.space `halfHourFee`, `hourFee` | 3 and 6 blocks | references |
| Bitcoin Core target 2 and target 6 | 2 and 6 blocks | references, via Blockstream's Esplora. Core has no 1-block estimate. |

Model A joins on Day 1. Claude and the OpenAI model join once keys exist.

### Commands

```
uv run pytest                                   # 39 tests: threshold, block statistics, simulator, scorer, mempool, features and leakage
uv run python -m data.build_tables              # rebuild both Parquet tables from the raw pulls
uv run python -m data.repair_blocks --start 951974 --end 979273   # recompute whole-number blocks; can be stopped and restarted
uv run python -m game.spread_check --start 778693 --end 823757 --out game/results/spread_check_dev.csv
uv run python -m live.collector                 # run the live benchmark; leave it running
uv run python -m live.report                    # current standings
```

## 13. Day 1 results

The plumbing was done on 9 December 2026. Next is the training loop, which is yours to write.

### What was built

| File | What it does |
|---|---|
| `core/mempool.py` | Feerate at a given depth of a mempool snapshot, and when each historical block arrived |
| `core/features.py` | `build_features(history, tip_height)`: 22 inputs, the same code for training and live |
| `model_a/dataset.py` | Builds `data/processed/model_a_dataset.parquet`; `load(split, horizon)` returns `X, y, meta` |
| `model_a/evaluate.py` | `score`, `tune_margin`, `log_mse`, and the baseline report |
| `tests/test_mempool.py`, `tests/test_features.py` | Arrival matching, and the leakage rule: no later block and no post-arrival snapshot reaches a row |

### Finding the minute a block arrived

The leakage rule needs the mempool as it was when block N arrived, and history only has header times. Of the first 160 blocks the live collector saw, a quarter had header times *after* the collector had seen them, by up to almost eight minutes. "The last snapshot before the header time" would have handed the model post-arrival mempools a quarter of the time. Training now finds each arrival in johoe's series itself, where the mempool falls by most of a block within a minute. Where that is unclear it falls back to an older snapshot rather than a guess. TECH_DESIGN section 2.3 has the rules and checks. The short version: on the 156 live blocks it never chose a snapshot from after the collector saw the block; on deliberately hard synthetic chains 1% of rows slip, never past the next block's arrival.

A first version dropped rows whose arrival could not be found. That turned out to select on the answer: unmatched blocks are mostly cheap ones, and the next block after a dropped row had a median threshold of 0.39 sat/vB against 0.91 for kept rows. Those rows are now kept with the older snapshot.

### The dataset

One row per block, from two eras. Labels are the log of the lowest threshold over the next 1, 6 and 24 blocks. Each era is split by time, and the first 144 blocks after each boundary are dropped. `load(split)` returns both eras; `load(split, era="2026")` one of them.

June–December 2026 is the fee level Model A bids at live, but it has no fee spikes. March–December 2023, added on 10 December 2026, brings them: BRC-20 in May and inscriptions in November and December. Its split puts a spike in each part. The rest of 2024 and the 2017–18 and 2021 windows stay out: they are the game's test scenarios, and a test checks that Model A's eras never reach them.

| Era | Split | Dates | Rows | Older stand-in snapshot | Next block empty |
|---|---|---|---|---|---|
| 2023 | Train | 1 March–31 October | 35,550 | 5.2% | 82 |
| 2023 | Validation | November (median threshold 53 sat/vB) | 4,293 | 1.0% | 16 |
| 2023 | Test | December (median 113) | 4,421 | 1.6% | 23 |
| 2026 | Train | 1 June–31 October | 22,050 | 8.0% | 52 |
| 2026 | Validation | 1–14 November | 1,674 | 5.2% | 3 |
| 2026 | Test | 15 November–8 December | 2,937 | 7.6% | 9 |

On 11 December 2026 the 2026 validation split moved from 15 October to 1 November. From late September a cheap camp near 0.12 sat/vB appeared, and on 18 October the 0.3–0.9 sat/vB middle band vanished: blocks since pay about 0.12 or about 1. Training ended on 14 October, so it held none of that regime, and no model beat the last block on validation. The test split did not change.

Skipped in 2026: 327 rows touching a block with untrusted fee figures (most of them near the 87 unrepaired recent blocks), 287 in the boundary gaps, 10 with an incomplete window, 10 where johoe's feed had a gap, and 4 with an untrusted next block. In 2023: 360 where johoe's feed had a gap, 288 in the boundary gaps, 114 touching one of the ten untrusted blocks, 29 with a header time before 1 March and 10 with an untrusted next block. Arrival matching found 95% of 2023 blocks, against 92% in 2026.

In 2023 every block paid 1 sat/vB or more, so `share_last6_at_1plus` is always 1 there. It stays as an input: it tells the network which fee regime it is in.

### Baselines to beat

These tables use the first 2026 split (validation 15 October–14 November). On the current validation split (1–14 November) the last block's log error is 1.58, and it is on time 62.8% of the time for 145 sats, or 160 sats times a margin of 1.11 tuned for 76%.

The loss Model A trains on, mean squared error of the log threshold of the next block:

| | Last block | Average of last 6 | Training mean |
|---|---|---|---|
| Validation | 1.44 | 1.38 | 2.17 |
| Test | 1.57 | 1.51 | 2.42 |

Bids for the next block, scored like the live benchmark (140 vB transaction):

| Bid | Validation on time | Validation cost | Test on time | Test cost |
|---|---|---|---|---|
| Last block | 63.2% | 109 sats | 62.9% | 157 sats |
| Average of last 6 | 64.7% | 109 sats | 66.0% | 157 sats |
| Last block × 1.053, tuned on validation for 76% | | | 75.5% | 165 sats |
| Last block × 7.9, tuned on validation for 90% | | | 87.5% | 1,239 sats |

The 2023 era, on the same terms (cost for a 140 vB transaction):

| | Validation | Test |
|---|---|---|
| Log error, last block | 0.052 | 0.078 |
| Log error, average of last 6 | 0.053 | 0.067 |
| Last block, on time and cost | 65.6%, 9,768 sats | 66.7%, 20,065 sats |
| Last block × 1.045, tuned on 2023 validation for 76% | | 73.6%, 20,965 sats |
| Last block × 1.196, tuned for 90% | | 86.9%, 24,003 sats |

- **Compare Model A against the tuned last-block bid, not the raw one.** A 5% margin alone lifts the last-block bid from 63% to 75.5% on time, because many next blocks land at or just above the last one.
- **90% is very expensive.** It costs 7.5 times as much as 76%: covering the jumps from the sub-1 group to the 1-plus group means bidding high all the time. This supports aiming the margin at mempool.space `fastestFee`'s rate (76% live so far) rather than 90%. The test period and the live record cover different weeks, so they can't be compared directly; the live board will settle it.
- **Spikes are smooth block to block; 2026 is not.** The last-block log error is 0.05–0.08 in 2023 and 1.4–1.6 in 2026, so the 2026 rows will dominate a squared-error loss. In 2023 the hard part is the money: a miss or a margin costs thousands of sats, not tens.
- **One margin does not fit both eras at 90%.** At 76%, one margin tuned on both validation sets (1.047) suits both. At 90% the eras need 1.2 and 7.9; one margin of 1.71 overpays in 2023 (96.9% on time) and falls short in 2026 (82.5%). A model that tells the regimes apart can carry its own headroom; a fixed margin cannot.

### Commands

```
uv run python -m model_a.dataset      # rebuild the dataset (about 10 seconds)
uv run python -m model_a.evaluate     # baseline report
```

## Changes from the original plan

- **Model A sees fee spikes.** Its dataset adds March–December 2023, split into its own train, validation and test, so the model has seen a fee spike before it meets a migration rush. See section 13. Added 10 December 2026.
- **Day 1: block arrival in history.** Model A's mempool input is the snapshot before each block's arrival, found in the mempool series, not the last one before the header time. See section 13.

- **Other-era test windows.** December 2017–January 2018 and April–May 2021 were added on 9 December 2026 as a separate test set, to check strategies outside the 2023–24 inscription era. See section 12.
- **Day 0 outcome.** The marginal feerate rule was corrected for empty blocks, pools with smaller templates and miners that refuse sub-1 sat/vB fees. Scenarios carry 144 blocks of history. See section 12.
- **Two challenges.** Live mainnet fee estimation is a primary goal alongside historical migration. Each has its own leaderboard.

- **Day 0 added:** a data availability check, the simulator design decision, the data pull and the score-spread check, in that order, before the seven days start.
- **Day order:** the simulator moved from Day 3 to Day 2, and transformers from Day 2 to Day 3, because Days 4–6 depend on the simulator.
- **Simulator:** the design is chosen on Day 0 from the data that exists. The expected design decides confirmation by a block-based rule in place of simulated mining, and still shows contestants real mempool snapshots. Full transaction-level replay is a stretch option.
- **Marginal feerate:** defined as the 10th-percentile feerate of a block, or the minimum relay feerate when the block is not full.
- **Wallet:** small, uneven UTXO values with exposure tags, so that which UTXOs to migrate is a real choice.
- **Scoring:** bitcoin preserved stays the primary score, shown as sats lost. A secondary score places each contestant relative to the baseline and the oracle, and can go below zero.
- **Immediate migration:** called a baseline, not a lower bound, because agents can do worse.
- **Game settings:** deadline and cost cap are parameters.
- **Destination output:** fixed at 43 vbytes, from the proposals survey.
- **Model A:** its target is defined as the lowest feerate that confirms within the next k blocks, and it must be compared against the last-value baseline. Mempool snapshots stay the preferred input.
- **Model B:** labels come from the oracle (imitation, not reinforcement learning). It starts with a 0.5–1.5B model, and the objective is to measure and explain the change, not to win.
- **Evaluation:** 20+ test scenarios, split from training by time, with dates hidden from contestants.
- **Showcase:** a cut order was added.

Considered and dropped: a synthetic ramp of rush demand near Q-Day, removed to keep the replay purely historical.
