# I trained a neural network to predict Bitcoin fees. A one-line rule beat it. Then an AI agent beat the rule.

*Draft. Every number here comes from the repo: [link to repo]. The figure notes in brackets are suggestions.*

In December 2026 I gave myself a week to learn how AI models are actually trained, by building one on real data instead of reading about it. The project was a small neural network that predicts what fee gets a Bitcoin transaction into the next block, compared head to head with the estimators wallets use today.

I got through two of the seven planned days in four days, then decided to move on to AI agents, which is what I want to learn next. Before I do, here is what happened. The short version: nothing I trained beat "pay what the last block cost, plus a little".

Then, as a first taste of agents, I handed the same problem to Claude Code for eight hours. I fixed the rules up front and said I wouldn't answer questions once it started. Its model did beat the rule, on a test set opened once at the very end: 16% cheaper for the next block, and 55% cheaper for "within six blocks". The postscript covers how.

## The question, as a bus

Think of each Bitcoin block as a bus that leaves about every ten minutes. It has a fixed number of seats, and seats go to whoever offers the most per seat (the fee rate, in sats per virtual byte, sat/vB). When a bus leaves, what is the lowest offer that gets me on the next one?

To make that measurable I gave every bus a price: the fee rate of its cheapest 10% of passengers (the block's 10th-percentile fee rate, which I call its threshold). A bid at or above the next bus's price counts as on time. Every bidder gets two numbers: how often they were on time, and how much they paid.

The lazy strategy is to bid whatever the last bus cost. That was the baseline to beat.

## Day 0: the data was the hard part

The data came from two public sources: mempool.space for each block's fee statistics, and Jochen Hoenicke's minute-by-minute log of the mempool (the queue of waiting transactions) going back to December 2016. In all, about 153,000 blocks and 1.5 million mempool snapshots from 2017–18, 2021, 2023–24 and June to December 2026.

I expected the model to be the hard part. Most of the bugs were in the data, and none of them raised an error. Each one quietly made results look better or worse than they were.

1. **Whole numbers that weren't rounded.** Some blocks came back with whole-number fee figures, and I assumed they were rounded. They were a different measure: Bitcoin Core's percentiles of each transaction's own fee rate, weighted by size, instead of mempool.space's effective fee rates counted per transaction. They read lower. Of the 8,620 recent blocks repaired in the main pass, 22% had read at least 1 sat/vB too low, and half the blocks whose real price was between 1 and 2 had read 0. About 18,400 blocks had to be recomputed from their transaction lists, one API call each.

2. **A price rule that let the cheater win.** My first rule said a bus that isn't full costs the minimum fee. That priced empty blocks, and full blocks from pools with slightly smaller templates, as nearly free in the middle of fee spikes. The game I was building has a hindsight "oracle" that picks the cheapest block, and it picked exactly those. It got a falsely cheap block in 26% of games, and its losses were understated by 38%.

3. **Block timestamps lie.** The model may only see the mempool as it was when the last block arrived; anything later leaks the future. History only has the time written in each block's header. My live collector showed that a quarter of blocks carried a header time *after* I had already seen them, by up to almost eight minutes. "The last snapshot before the header time" would have handed the model a mempool from after the block a quarter of the time. The fix was to find the minute the mempool drops by about a block's worth, which is when the block really landed.

4. **Dropping the hard rows picked the answer.** A first version dropped blocks whose arrival couldn't be found. Those turned out to be mostly cheap blocks: after a dropped row, the next block's median price was 0.39 sat/vB, against 0.91 after a kept one. They are now kept, with an older snapshot that is certainly from before the block.

## The fee market in late 2026 is strange

Since mid-2025, nodes pass on transactions paying as little as 0.1 sat/vB. Since June 2026, about half of all blocks have cost less than 1 sat/vB, and the cheap half kept getting cheaper:

| Month of 2026 | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|
| Median price of blocks under 1 sat/vB | 0.68 | 0.50 | 0.51 | 0.37 | 0.28 | 0.12 | 0.13 |

[Figure: this table as a line chart.]

From late September a cheap camp near 0.12 sat/vB appeared, and on 18 October the 0.3–0.9 band vanished. Buses now cost about 0.12 or about 1, with little in between. Prices jump: a typical move from one block to the next is 1.3 times, and the worst tenth are 3.8 times or more.

That makes the lazy rule weak. It is on time only about 62% of the time. Multiplying it by a margin of 5–11% gets it to 76%. Getting to 90% costs about 7.5 times as much, because the bid has to assume a jump to the 1 sat/vB camp every single time.

So I fixed the target at 76% (close to what mempool.space's next-block estimate reached live) and scored every model the same way: tune a margin on the bids so they are on time 76% of the time, then report what a 140-byte transaction would pay.

## Day 1: training, one knob at a time

I built up in small steps, all in numpy with no ML framework, so I could see every number move. The training weeks were the "practice", the validation weeks the "mock exam", and the test weeks the "final exam", which stays sealed until a model has earned it.

1. **One knob.** Guess = w × last bus's price. Each round has four steps: guess, measure how wrong (the loss), find the slope, nudge w the other way. It settled on the exact best answer in about 15 rounds.
2. **Two knobs.** Add a bias, so guess = w × x + b. It needed about 200 rounds instead of 15, because the two knobs form a long, narrow valley in the loss.
3. **22 inputs, still a straight line.** Recent prices, how full the last block was, minutes since the last block, how much is waiting in the mempool at a few depths, hour of day and day of week.
4. **Two hidden layers.** 22 → 16 → 16 → 1 (also 32 and 64), with ReLU and backpropagation written out by hand, plus a test that checks every slope against a numerical nudge. Plain gradient descent barely moved the inner layers (10–26% from where they started), so I switched to Adam, which moved every layer 60–170%.
5. **Pinball loss.** Squared error aims at the middle of the outcomes. Pinball loss aims straight at "on time 76% of the time": a bid that misses the bus costs 0.76 per unit short, and one that overpays costs 0.24 per unit over.
6. **Predict the change, not the price.** The output layer starts at zero, so before any training the model *is* the lazy rule. Training has to earn every sat it saves from there.

## Results

Validation on 1–14 November 2026 (1,674 blocks), every bid tuned to 76% on time, cost per bid for a 140 vB transaction:

| Bid | Cost | Against the rule |
|---|---|---|
| **Last block's price × 1.11** | **160.3 sats** | |
| Two hidden layers, predicts the change, pinball loss | 170.8 sats | +7% |
| Straight line, predicts the change, pinball loss | 180.6 sats | +13% |
| Two hidden layers, predicts the price, pinball loss | 182.8 sats | +14% |
| Straight line, predicts the price, squared error | 234.3 sats | +46% |

[Figure: these five as a bar chart, with the rule as a line.]

Nothing beat the rule, so nothing was allowed to sit the final exam. (Not yet, anyway: see the postscript.)

## Lower loss, more expensive bids

The result that taught me the most came early. On the mock exam, the 22-input straight line had a squared error of 1.11, against 1.58 for the lazy rule. By the loss, it was much better. As a bid, it was worse: to be on time 76% of the time it needed a margin of 2.7 times, and it cost 234 sats where the rule cost 160.

Squared error rewards hedging. When a bus costs either about 0.12 or about 1, a guess in between is never very far off, which keeps the loss low, but it is useless as a bid: too high for the cheap buses and too low for the dear ones. The loss you train on is not the score you care about.

## Why nothing won

The weeks changed under the model. On the first validation window, jumps of more than 4.5 times from one block to the next made up 2.3% of training rows and 25.7% of validation rows. A model can't learn a pattern it has never seen. One network scored its best on validation before any training at all, which says the problem wasn't a lack of capacity; the practice weeks just didn't look like the exam.

So I moved validation later, to 1–14 November, so that training included the new two-camp weeks. The gap closed (the price-predicting network went from 85% more expensive than the rule to 14%), and the change-predicting network got within 7%. The rule still won.

## The live benchmark

Separately, a collector watched Bitcoin mainnet for about 35 hours on 8–9 December 2026. On every new block it froze each contestant's bid before the next block arrived, then scored the bids once the later blocks existed. Next-block bids, 192 scored each:

| Contestant | On time | Mean cost |
|---|---|---|
| Last block's price | 61% | 173.6 sats |
| Average of last 6 blocks | 58% | 173.0 sats |
| mempool.space `fastestFee` | 73% | 210.5 sats |
| mempool.space `fastestFee`, whole numbers | 72% | 224.6 sats |

mempool.space bids higher and lands more often; the lazy rule is cheaper and misses more. They sit at different points on the same trade-off. "On time" here is a proxy from observed blocks, not proof that a real transaction would have confirmed. My own network never made it onto the live board. The agent's model did, on 14 December.

## What I'd tell myself at the start

- **Build the dumb baseline first, and score it exactly the way you'll be scored.** It may be the thing to beat for a long time.
- **Expect most of the work, and most of the bugs, to be in the data.** Check every figure against a second source.
- **Treat time as the enemy.** Every input must exist at the moment of prediction, and "the time" in your data may not mean what you think.
- **A lower loss is not a better decision.** Score the decision itself.
- **Validate on the most recent data.** A market can change shape in a month.
- **A negative result is still a result.** The test set stayed sealed until something earned a look at it.

## Postscript: eight hours with an agent

On 14 December I gave the fee predictor to Claude Code for one autonomous run. Before it started I answered a list of questions, and those answers were its rules:

- **Scoring:** rolling weeks. Train on everything before a week, bid through it, move on. Choose everything on the October and November weeks (the "dev weeks").
- **The test:** keep 15 November to 8 December sealed, and open it once, at the end.
- **Goal:** next block first, then "within 6 blocks".
- **Tools:** libraries allowed. My numpy network stays as one contestant.
- **Limits:** eight hours, and no questions once it starts. Commits go to a branch I'd review.

It kept a log of every step ([link to docs/training-log.md]). Three changes did the work:

1. **Retrain every day, and forget fast.** A row four days old counts half as much as today's. My models trained once on months of an old market. This was the biggest single gain.
2. **Price every possible bid instead of predicting one number.** A LightGBM model estimates, for any bid, the chance it gets on the next bus. Each block then takes the cheapest bid worth taking, with one "price of being late" tuned so 76% are on time overall. When the model is sure the next bus will be cheap it bids low; when it's a coin flip it pays up.
3. **Queue physics.** How soon the queue paying at least 1 sat/vB fills a whole block at the current arrival rate, which tells you whether the next bus can be cheap at all.

| Window | Next block: rule | Next block: model | Within 6: rule | Within 6: model |
|---|---|---|---|---|
| Dev weeks, 18 Oct to 14 Nov | 117.2 sats | 96.7 (−18%) | 40.6 sats | 18.9 (−53%) |
| **Sealed test, 15 Nov to 8 Dec** | **165.4 sats** | **139.3 (−16%)** | **64.0 sats** | **28.5 (−55%)** |
| After the test, 8 to 14 Dec | 131.0 sats | 126.8 (−3%) | 59.0 sats | 39.1 (−34%) |

[Figure: the sealed test, rule against model, week by week.]

Some of it humbled me:

- **My network still loses.** It put my 16 × 16 network on the same rolling weeks, with the same daily retraining. It stayed 5 to 9% above the rule. Given the model's job (pricing every bid), it did worse still. The win needs both the job and the tool. The agent's guess, not yet tested, is that trees can cut exactly at the prices the buses cluster on (0.12 to 0.15, and whole sat/vB), while a small network smooths those jumps over.
- **The edge isn't permanent.** After the test, the next-block result is too close to call. On an expensive stretch from 8 to 10 December, the plain rule beat everyone: the model, mempool.space's `fastestFee` (which the model only matched), and Bitcoin Core's 6-block estimate (which the model beat by 16%).
- **The agent checked itself.** Partway through it found a bug in its own after-test script, where some blocks were counted twice. It also sent a second agent to review its write-up. That review found no leakage, but it did catch two overclaims: a "fading edge" story built on a week that turned out to be 28 blocks long, and a "nothing is cheaper" claim its own table contradicted. Both were corrected in the log.

What I take from it: the rules I wrote before the run mattered more than any model. A sealed test, one fixed scoring method, a stop time and a log made eight unsupervised hours something I can check afterwards.

## What's next

The plan was for this predictor to become a tool that an AI agent calls while moving a wallet's coins before a simulated quantum deadline. After watching an agent work on the predictor for eight hours, I'm starting on the agent side now. The code, the data pipeline and a day-by-day log of every result are at [link to repo].
