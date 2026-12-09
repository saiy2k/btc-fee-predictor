# BTC Lab — technical design

Written 8 December 2026 against the current [PLAN.md](PLAN.md). It covers what exists at the end of the seven days: the shared core, Model A, the live fee benchmark, the Save the Sats game and the website. Items marked "verify on Day 0" depend on what data and APIs turn out to be available.

## 1. Overview

```mermaid
flowchart TD
    D[Bitcoin data: blocks and mempool] --> C[Shared core: threshold and features]
    C --> A[Model A: fee predictor]
    C --> L[Live fee benchmark]
    C --> G[Save the Sats game]
    A --> L
    A --> G
    L --> W[Website: two leaderboards, human play]
    G --> W
```

Design principles:

- **One definition of each quantity.** The threshold and the features are computed by one module, used everywhere.
- **Time is explicit.** Every record carries the time it became available, and nothing may use data from after its own decision time.
- **Append-only records.** Bids and game steps are logged as they happen and never rewritten.
- **Everything plugs in through small interfaces.** A predictor is "snapshot in, feerate out". A contestant is "observation in, action out".

## 2. Shared core

### 2.1 Data tables

Stored as Parquet files and queried with DuckDB.

**`blocks`** — one row per block.

| Field | Meaning |
|---|---|
| `height`, `hash` | Block identity |
| `timestamp` | Block header time |
| `first_seen` | When the collector first saw it (live data only) |
| `tx_count`, `weight`, `is_full` | Size of the block |
| `fee_min`, `fee_p10`, `fee_p25`, `fee_p50`, `fee_p75`, `fee_p90`, `fee_max` | Effective feerates in sat/vB, percentiles by transaction count |
| `threshold` | Marginal feerate, computed by the function in 2.2; infinite for an empty block |
| `fee_precision` | `float`, or `int` when only whole-number figures could be obtained |
| `pool` | Mining pool |

**`mempool_snapshots`** — one row per minute.

| Field | Meaning |
|---|---|
| `taken_at` | When the snapshot was taken |
| `count_by_bucket`, `vsize_by_bucket`, `fee_by_bucket` | Pending transactions, virtual size and fees in each of 58 feerate buckets (edges in `data/build_tables.py`, from 0 to 10,000 sat/vB, with eight buckets below 1) |
| `tx_count`, `total_vsize`, `total_fee` | Totals |

The chain tip at each snapshot is not stored; it comes from joining on time.

**Sources, checked on Day 0.**

- **Blocks:** mempool.space `/api/v1/blocks/<height>`, 15 blocks per call. `extras.feeRange` is [min, p10, p25, p50, p75, p90, max] of effective feerates. Some of its backends return Bitcoin Core's whole-number figures for a block; `data/fetch_blocks.py` fetches such pages again and keeps the fractional version.
- **Whole-number blocks:** the whole-number figures are Bitcoin Core's block statistics, which are percentiles of each transaction's own feerate counted by block weight. They are a different measure from the effective, by-count figures above and read lower by more than rounding: by a whole sat/vB or more in 22% of the 8,620 recent blocks repaired, and in 12 of 30 sampled blocks from 2023. A block with `fee_precision = 'int'` therefore has an unreliable threshold at any fee level. Where every fetch of a block returned whole numbers, `data/repair_blocks.py` recomputes the figures from `/api/v1/block/<hash>/summary` with `core/blockstats.py`, one call per block. The formula was matched to the API's exactly: on the blocks sampled on Day 0 the recomputed 10th percentile was between 0.994 and 1.000 times the API's.
- **Live blocks:** the collector takes the fractional `feeRange` from the block endpoint when it has one (`fee_source = 'api'`). Otherwise it computes the figures from the summary (`'summary-effective'`). A fresh block's summary sometimes carries raw feerates only (`'summary-raw'`), whose 10th percentile was a median 0.43 times the effective one in the Day 0 sample. Such a block is stored but never scored against, and it is fetched again with each new block for the next 144 blocks.
- **Mempool:** Jochen Hoenicke's log at `johoe.jochen-hoenicke.de/queue/2/mempool.log`, one line per minute since December 2016. It accepts byte-range requests, so `data/fetch_mempool_log.py` downloads only the wanted period. The same site serves the last two hours live, which keeps training and live features on one source.
- **Arrival times:** no public archive of when each transaction first appeared was found. Historical blocks carry no `first_seen` either, so history is aligned on header timestamps, which can be off by minutes.

### 2.2 Threshold function

```
threshold(block) =
    infinity                         if the block holds only the coinbase
    min(fee_p10, 1 sat/vB)           if weight < 3,900,000
    fee_p10                          otherwise
and never below the relay floor (1 sat/vB before mid-2025, 0.1 after)
```

- It is the single source of truth for Model A's labels, the simulator's confirmation rule and the live scorer. The code is `core/threshold.py`.
- **Changed on Day 0.** The first version was "minimum relay feerate if the block is not full, with full meaning close to 4,000,000". The data showed three cases it priced at the floor by mistake: empty blocks, which confirm nothing; blocks from pools that stop at 3.94–3.99 million weight units and are full by their own limit; and, since mid-2025, not-full blocks from miners that refuse anything under 1 sat/vB. A hindsight oracle picks exactly these blocks, so the error mattered: on March–December 2023 it handed the oracle a falsely cheap block in 26% of games and understated its average loss by 38%.
- Anything that reads fee levels (features, baselines, strategies) skips infinite thresholds.

### 2.3 Feature builder

`build_features(tip_height, as_of_time) -> vector`

It may read only blocks at or below `tip_height` and snapshots with `taken_at <= as_of_time`. A starting feature set:

- **Recent thresholds:** the last 6 blocks' thresholds, in log scale.
- **Recent block shape:** the last block's `fee_p50`, `fee_p90` and fullness.
- **Timing:** minutes since the last block, and the average gap over the last 6.
- **Mempool:** pending vsize above several feerate levels, expressed in blocks' worth of space.
- **Calendar:** hour of day and day of week, encoded as sine and cosine.

The same function runs in training, in the live collector and in the agent's forecast tool.

## 3. Model A

| Aspect | Design |
|---|---|
| Target | Minimum threshold over blocks N+1 to N+k, predicted when block N arrives. Start with k = 1. |
| Scale | Train on the logarithm of the feerate, because fees span orders of magnitude. |
| Network | A small fully connected network: inputs, two hidden layers of about 32–64 units, one output per horizon. |
| First loss | Mean squared error on the log target. This is the Day 1 lesson. |
| Split | By time: train on the earliest period, validate on the next, test on the latest, with gaps between. |
| Baseline | The last block's threshold used as the prediction. |
| Output files | Weights, the feature scaling values and a version label. |
| Interface | `predict(features) -> feerate in sat/vB` |

**A bid is not a forecast.** A model trained with mean squared error aims at the middle of the distribution, so bidding its raw output would miss about half the time. The live benchmark rewards low cost at an equal or better on-time rate, so the bid needs headroom. Two ways to add it:

1. **Calibrated margin (start here).** Bid `prediction × m`, with `m` chosen on validation data to reach a target on-time rate, for example 90%.
2. **Quantile loss (extension).** Train the network to predict the 90th percentile directly.

The margin must be tuned on earlier data only and tested on later blocks, as the plan requires.

## 4. Live fee benchmark

### 4.1 Components

| Component | Responsibility |
|---|---|
| Collector | Detects each new block, records `first_seen`, takes a mempool snapshot and freezes the inputs. |
| Predictor adapters | One per contestant. Each receives the same frozen inputs and returns a bid. |
| Bid log | Append-only SQLite table. |
| Scorer | Once k more blocks exist, scores each bid. |
| Exporter | Writes the leaderboard JSON for the website. |

### 4.2 Sequence for one block

1. Block N is observed. The collector stores it and takes a snapshot.
2. The feature builder runs with `tip_height = N` and `as_of_time = first_seen(N)`.
3. Every adapter is called with the same inputs. External quotes are fetched and stored as received.
4. Each bid is written to the log with its own timestamp.
5. When block N+1 is observed, any bid for N not yet written is marked late and excluded from the main board.
6. When block N+k exists, the scorer computes the outcome for the bids made at N.

### 4.3 Bid record

| Field | Meaning |
|---|---|
| `tip_height`, `tip_hash` | The block the bid was made on |
| `contestant`, `version` | Who bid, and with which model or settings |
| `horizon_k` | Intended horizon in blocks |
| `bid_feerate` | The bid in sat/vB |
| `bid_at` | When the bid was written |
| `status` | On time, late, missing or error |
| `raw_response` | The untouched external quote or model output |

### 4.4 Scoring

- **On time:** `bid_feerate >= min(threshold of blocks N+1 .. N+k)`.
- **Quoted cost:** `bid_feerate × V`, where `V` is one fixed transaction size for everyone (a parameter; 140 vB is a reasonable default). Missed bids still count in the cost average.
- **Comparison:** each pair of contestants is compared on the blocks where both bid, at the same horizon.
- **Regime:** each block is tagged quiet or congested using only information available at prediction time.
- **Published with every result:** sample counts, missing bids and the statement that this is a proxy based on observed blocks.

### 4.5 Adapters

| Contestant | How it bids |
|---|---|
| Model A | `predict(features)` times the calibrated margin |
| Last-block baseline | The threshold of block N |
| Recent-average baseline | The mean threshold of the last 6 blocks |
| mempool.space | `fastestFee` from `/api/v1/fees/precise`, its next-block figure with sub-1 sat/vB precision, stored as received. The older `/api/v1/fees/recommended` returns whole numbers with a floor of 1 and is logged as a second contestant, since many wallets still use it. `halfHourFee` and `hourFee` are logged as references at k = 3 and k = 6. |
| Bitcoin Core | `estimatesmartfee` as served by Blockstream's Esplora at `/api/fee-estimates`. Core has no 1-block estimate: the entries for targets 1 and 2 are equal. Its shortest horizon is k = 2, logged as a reference, with target 6 at k = 6. |
| Claude, OpenAI model | A prompt containing the frozen inputs as text; the reply must be a single number in a fixed JSON shape; invalid replies are logged as errors |

LLM bids run on a fixed, pre-announced schedule to limit cost, and are compared on matched blocks.

### 4.6 Failures

- **Collector restart:** on start it reads the last logged tip and resumes; the gap is recorded as missing, never filled in.
- **API error or timeout:** logged as an error bid for that contestant.
- **Two blocks in quick succession:** bids for the first are likely late; the late rule handles it.
- **Chain reorganisation:** scoring uses the chain as it stands at scoring time, and the affected bids are flagged.

### 4.7 Proof of timing

The board is only credible if bids provably precede outcomes. The bid log is exported and published as it grows, for example by committing it to the public repository at short intervals, so the commit history shows when each bid existed.

### 4.8 Deployment

- A small always-on server runs the collector, adapters, scorer and exporter as one long-running service.
- State is one SQLite file plus the Parquet block history.
- API keys live in environment variables on the server, never in the repository.

## 5. Save the Sats game

### 5.1 Scenario file

```json
{
  "id": "test-014",
  "split": "test",
  "blocks": [
    {"i": 0, "gap_minutes": 9.4, "threshold": 12.0,
     "fee_p50": 18.5, "fee_p90": 41.0, "full": true,
     "mempool": {"vsize_above": {"5": 3.1, "10": 1.8, "20": 0.7}}}
  ],
  "wallet": [
    {"utxo": 0, "value_sats": 84000, "exposure": "hashed"}
  ],
  "deadline_blocks": 100,
  "cost_cap_sats": null
}
```

Dates, heights and hashes are removed. Block index 0 is the start of the game.

Two additions from Day 0. The file also carries a `history` list, the 144 blocks before block 0 in the same shape, because a contestant at block 0 otherwise has no idea whether fees are high or low. And an empty block has `"threshold": null`: nothing confirms in it. A scenario may not contain a non-empty block with `fee_precision = 'int'`, in its history or its game blocks, because that block's threshold reads too low and the oracle would pick it.

### 5.2 Game rules

- **Tick:** one block per step.
- **Transaction size:** `overhead + 68 × inputs + 43` vbytes, with one destination output and an overhead of about 11 vbytes.
- **Submit:** a contestant chooses UTXOs and a feerate. The transaction is pending from the next block.
- **Confirm:** a pending transaction confirms in the first later block whose threshold is at or below its feerate.
- **Bump:** a replacement spends the same UTXOs and must pay a higher feerate and a higher total fee.
- **Q-Day:** at the deadline, confirmed value counts and everything else is lost.
- **Score:** sats preserved, which is confirmed value minus fees paid. Sats lost is the starting value minus that.

### 5.3 Interfaces

```python
class Policy(Protocol):
    def act(self, observation: Observation) -> Action: ...
```

**Observation:** current block index, blocks left, the wallet, pending transactions, the visible history of blocks and mempool snapshots, and optionally Model A's forecast.

**Action:** one of three, in a deliberately small JSON shape.

```json
{"type": "wait", "blocks": 5}
{"type": "submit", "utxos": [0, 3, 7], "feerate": 14.5}
{"type": "bump", "tx": 1, "feerate": 22.0}
```

### 5.4 Fixed strategies

- **Migrate immediately:** at block 0, one transaction with every UTXO whose value exceeds its own fee, at a feerate set from the visible mempool, bumped if still pending near the deadline.
- **Rule-based:** waits while fees are above a recent low, tightens as the deadline nears, and skips UTXOs that cost more to move than they hold.
- **Oracle:** sees the whole scenario. Under the price-taker rule the best play is a single transaction just before the cheapest remaining block, at exactly that block's threshold, containing every UTXO worth more than its 68-vbyte cost at that feerate.

### 5.5 Agent loop

1. Build the observation as text.
2. Send it to the model with the tool list.
3. Run the tool the model asks for and return the result.
4. Repeat until the model issues a game action, or a per-step limit on tool calls is reached.
5. Apply the action, advance the simulator and log the step.

- **Tools:** inspect wallet, read recent blocks and mempool, forecast fees, submit, bump, wait.
- **Model adapters:** Claude, an OpenAI model, the local base model and the local fine-tuned model sit behind one `generate(messages, tools)` interface.
- **Memory:** a short running summary of what has been done, carried from step to step.
- **Guards:** invalid actions are logged and replaced with "wait 1"; the count of invalid actions is a reported metric.

### 5.6 Model B training

| Step | Design |
|---|---|
| Examples | For each training scenario and step: the observation text as input, the oracle's action as the answer |
| Balance | Most oracle steps are "wait", so waits are downsampled |
| Format | Chat-style JSONL for the MLX LoRA trainer, with separate training and validation files |
| Starting settings | A 0.5–1.5B model, low rank (around 8), a few hundred steps; these are starting points to experiment with |
| Sanity check | Overfit on about 20 examples first and confirm the loss falls |
| Measured | Valid-action rate and sats lost, base versus fine-tuned, on the same test scenarios |

A caveat for interpreting results: the oracle's timing cannot be known from the past, so the model can only learn the oracle's typical behaviour, not its hindsight.

### 5.7 Runner and recorder

- Runs every contestant on every test scenario, at fixed temperature, with and without the forecast tool.
- Writes one JSONL line per step: observation summary, tool calls, action and resulting state.
- Writes one result row per run: contestant, scenario, sats preserved, sats lost, secondary score and invalid-action count.

## 6. Website

A static site that reads JSON files.

| File | Content |
|---|---|
| `live_leaderboard.json` | Per contestant and horizon: on-time rate, mean quoted cost, sample counts, by regime |
| `game_leaderboard.json` | Per contestant: sats lost, secondary score, runs |
| `replays/*.json` | Step-by-step recorded runs for the animation |
| `scenarios/*.json` | Scenarios for human play |

The human game runs on a JavaScript copy of the simulator rules. A parity test feeds the same scenario and actions to the Python and JavaScript versions and requires identical scores.

## 7. Repository layout

```
core/        threshold.py, features.py, schemas.py
data/        fetch scripts; raw/ and processed/ Parquet files
model_a/     train.py, predict.py, calibrate.py, weights/
live/        collector.py, adapters/, scorer.py, export.py, bids.sqlite
game/        simulator.py, scenarios/, policies/, oracle.py
agent/       loop.py, tools.py, models/ (claude, openai, local)
model_b/     make_dataset.py, lora_train.py, adapters/
eval/        run_matrix.py, results/
site/        static pages, simulator.js, data/
tests/       threshold, leakage, simulator, scorer, parity
```

## 8. Tests that protect the results

- **Leakage test:** for every training row and every live bid, assert that no input is newer than the decision time.
- **Threshold test:** fixed sample blocks with known answers.
- **Simulator invariants:** sats are conserved; no UTXO is spent twice; nothing confirms after the deadline.
- **Oracle check:** no fixed strategy ever beats the oracle on any scenario.
- **Scorer test:** a hand-built sequence of blocks and bids with known outcomes.
- **Parity test:** Python and JavaScript simulators agree.

## 9. Where each part runs

| Place | Runs |
|---|---|
| Mac | Data preparation, Model A training, simulator, local LLM, LoRA, evaluation |
| Small always-on server | Live collector, adapters, scorer, exporter |
| Static web host | Website and its JSON data |

## 10. Risks and open decisions

- **Data availability:** settled on Day 0. Blocks and 1-minute mempool snapshots are both on disk. What remains is quality: blocks with whole-number fee figures (`fee_precision = 'int'`), whose thresholds read too low. The three periods in use were repaired on 8–9 December 2026. Left over: 140 recent blocks from the last two and a half days before the pull, which need a second run of `data/repair_blocks.py` once mempool.space has effective feerates for them, and 10 development blocks for which it has none. The test period has none left. Before the repair the oracle landed on a whole-number block in a fifth of development games, and its mean loss was 4% too low. Model A's training set and the scenario builder must both skip blocks with `fee_precision = 'int'`.
- **Fee regime drift:** the lower group of thresholds fell from a median of 0.68 sat/vB in June 2026 to 0.13 in December. A model trained on the whole period should be validated on the most recent weeks, and its features should be relative to recent blocks, not absolute levels.
- **History and live are aligned differently.** Live blocks have an exact `first_seen`; history only has header timestamps. Features that depend on the minute a block arrived (mempool depth, time since the last block) are noisier in training than live.
- **Bid headroom:** the target on-time rate for Model A's margin is not chosen yet.
- **Score spread in the game:** measured on Day 0, see PLAN.md. It is large in fee-spike periods and negligible at today's fee levels, so scenarios must come from 2023–2024, plus the two other-era test windows (December 2017–January 2018 and April–May 2021), which are used for testing only.
- **Server:** not chosen yet. The collector runs on the Mac for now, and every hour the Mac sleeps is a recorded gap.
- **LLM bidding schedule and cost:** must be fixed before the collector starts.
- **Model versions:** which Claude and OpenAI versions to use, and whether Astra is a separate contestant.
- **Oracle labels:** may teach Model B little beyond output format; that is an acceptable result under the plan.
