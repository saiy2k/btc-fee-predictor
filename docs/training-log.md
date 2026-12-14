# Fee predictor training log (14 December 2026 run)

An autonomous run to make Model A, the fee predictor, beat the simple baselines. It started on 14 December 2026 at 02:52 UTC with an 8-hour cap. Every major change is logged here, newest last.

## Results at a glance

Cost in sats for one ordinary transaction (140 vB), with every contestant on time 76% of the time. Lower is better.

| Window | Next block: best rule | Next block: Model A | Within 6 blocks: best rule | Within 6 blocks: Model A |
|---|---|---|---|---|
| Dev weeks, 18 Oct to 14 Nov (used to choose everything) | 117.2 | 96.7 (−18%) | 40.6 | 18.9 (−53%) |
| **Sealed test, 15 Nov to 8 Dec (opened once, at the end)** | **165.4** | **139.3 (−16%)** | **64.0** | **28.5 (−55%)** |
| After the test, 8 to 14 Dec (never used to choose; part of it seen once, section 17) | 131.0 | 126.8 (−3%, too uncertain to call) | 59.0 | 39.1 (−34%) |

The best rule is "last bus × margin" for the next block and "lowest of the last 6 buses × margin" for within 6 blocks. The figures use the knob set inside each window. The honest figures (knob set each morning from the past 3 days, read off at exactly 76%) tell the same story on the sealed test: 140.1 against 167.7, and 30.1 against 64.0.

What made the difference, with the rough saving each step gave on the dev weeks (next block, sats). The steps were added one after another, so the savings are not independent:

1. **Retraining every day with a short memory** (sections 3, 8 and 11), about 18 sats in three steps (115.2 → 107.8 → 101.2 → 96.7). The model weighs the last 4 days most. Fee camps shift within days, so a model that remembers weeks back keeps bidding for a world that has gone.
2. **A model that prices every possible bid** (section 3), about 9 sats (123.9 → 115.2). For each candidate bid it estimates the chance of being on time, then picks the cheapest bid worth taking. It doesn't predict one number. Without this, the short memory doesn't help: the numpy network got the same recipe and stayed above the rule (section 18).
3. **Queue physics** (section 4), about 3 sats (108.2 → 105.6). How full the waiting room is, turned into the chance the next bus is cheap.

Caveats: after the sealed test (8 to 14 December) the next-block result is too uncertain to call: −3% on average, with a 90% range from −14% to +18% (section 17). The live knob drifts from 76% when the mix of buses changes. The live board ran for about 3 hours (20 blocks). Model A could bid on only 11 of 19: it refuses when a new block's fee figures first arrive as whole numbers, and needs a fallback (section 20). Against mempool.space and Bitcoin Core, see section 19. The hand-written numpy network does not beat the rule in any form (section 18).

## The rules of this run (agreed before it started)

| Question | Decision |
|---|---|
| How to judge | Rolling weeks: train on everything before a week, bid through that week, move on a week. The sealed test (15 November to 8 December) is opened once, at the end. |
| Which bid | The next block first (beat the "last block × margin" rule, 160.3 sats on 1 to 14 November). Then "confirm within 6 blocks". |
| Tools | Standard libraries allowed (scikit-learn, LightGBM). The hand-written numpy network stays as one contestant. |
| Network | Pull blocks and the mempool log since 8 December, and restart the live collector so the model can race mempool.space's `fastestFee`. |
| Where | This branch, in a git worktree. Raw data is linked read-only from the main checkout. The processed tables are a copy, so main's files and numbers stay untouched. |
| When to stop | After about 8 hours. |

## A reminder of the game

A block is a bus that leaves about every 10 minutes. Each bus has a cheapest ticket that still got a seat: the block's *threshold*, in sat/vB. When a bus leaves, we have to say what to bid so that our transaction rides the **next** bus. A bid is **on time** if it is at or above the next bus's threshold. The **cost** is the bid times 140 vB (one ordinary transaction), in sats.

Everybody is compared at the same reliability: 76% on time. The lazy rule "bid what the last bus cost, times a margin" sets its margin so 76% of its bids are on time, and we look at what it pays. A model wins if it pays less at the same 76%.

## Log

### 1. Setup and new data (03:00 UTC)

- Pulled blocks 979,274 to 980,072 (8 to 14 December) and johoe's mempool log since 9 December. 314 of 369 whole-number blocks were repaired; 55 still come back raw-only and are skipped.
- Restarted the live collector at 08:26 IST (02:56 UTC). It logged a gap for blocks 979,480 to 980,072 and bids again from block 980,073.
- **Transparency note:** an early exploration printout listed the weekly share of cheap blocks and the median threshold for every week up to 12 December, so it showed those two aggregate figures for the sealed test weeks. No model was scored there. All later exploration filters to before 15 November.

### 2. The rolling-week scoreboard (`model_a/walkforward.py`)

Instead of one practice/exam split, the scoreboard walks forward a week at a time. For each week (Sunday to Saturday, UTC) a contestant trains on every row whose answer was known before the week began, then bids through the week. The weeks that count are **W4 to W7 (18 October to 14 November)**, the two-camp regime the sealed test and the live board are in. W1 to W3 (27 September to 17 October), the switch into it, are shown alongside.

Two scores per contestant:

- **matched**: the contestant's one knob is set inside the week so exactly 76% of its bids are on time; the score is what those bids cost. It compares everyone at equal reliability.
- **honest**: the knob is re-set every morning from the previous 3 days whose outcomes are known by then, as a live bidder would. The score is the on-time rate and cost it actually gets.

`model_a/wide.py` builds a wider table: one row per block (no split gaps), the 22 original inputs plus 36 new ones. The sealed test rows are dropped on load unless `unseal=True`, and so is December 2023, the 2023 era's own test.

Baselines, next block, dev weeks (W4 to W7, 3,939 bids):

| Rule × margin | Matched cost | Honest on time | Honest cost |
|---|---|---|---|
| **Last block** | **117.2 sats** | 76.3% | 116.7 sats |
| Average of last 6 | 142.8 | 75.8% | 141.8 |
| Median of last 6 | 140.6 | 75.6% | 139.4 |
| Lowest of last 6 | 318.6 | 74.8% | 295.4 |

The last-block rule is the one to beat. Its matched cost on W6 and W7 (135 and 174 sats) sits close to the 160.3 sats of the old 1 to 14 November validation; it is a little cheaper because its margin can differ week to week.

### 3. A model that prices every possible bid (rounds 1 and 2)

The old models predicted one number per bus and then everyone got the same margin. The new contestant (`lgb_cdf_curve` in `model_a/models.py`) answers a different question: **"if I bid g sat/vB, what is the chance I ride the next bus?"**, for 121 values of g from 0.1 to 60. It is a LightGBM classifier with g as one more input, forced to give higher chances to higher bids.

With those chances, every bus gets its own bid. The scoreboard sets one price on "being on time", λ, and each row picks the bid that is the best deal: the cheapest g where paying more would buy too little extra chance. A row where the next bus is very likely cheap bids 0.13; a row that is a coin flip pays for the 1 sat/vB seat. One λ for all rows reaches 76% at the lowest total cost.

Results on the dev weeks (matched cost, next block):

| Contestant | Matched cost | vs last block |
|---|---|---|
| Last block × margin | 117.2 | |
| LightGBM 0.76 quantile × margin (one number per bus) | 123.9 | +5.7% |
| LightGBM quantile curve (17 quantiles) | 115.0 | −2.0% |
| CDF curve, all rows weighted equally | 115.2 | −1.7% |
| **CDF curve, a row two weeks older counts half** | **107.8** | **−8.0%** |
| CDF curve, plus 2023 rows at a tenth of the weight | 113.3 | −3.3% |

Two lessons: one number per bus plus a margin cannot beat the rule, while a full price list per bus can. And recent weeks matter more than old ones (a two-week "half-life"); adding the 2023 fee spikes hurts.

Where the savings come from (dev weeks):

| Last bus was | Bids | Next bus cheap | Model on time, cost | Rule on time, cost |
|---|---|---|---|---|
| cheap (< 0.3) | 2,329 | 76% | 77.5%, 55.6 sats | 70.3%, 19.5 sats |
| 0.3 to 1.5 | 927 | 52% | 79.4%, 125.3 sats | 83.6%, 150.6 sats |
| 1.5 or more | 683 | 11% | 66.3%, 264.3 sats | 85.4%, 405.2 sats |

After an expensive bus the rule bids "last price × 1.11", but the next bus is usually cheaper than that, so the model saves a lot there. It spends some of that saving after cheap buses, where it pays for the 1 sat/vB seat more often than the rule does.

### 4. Queue physics (round 3)

What makes a bus cheap? In the dev weeks, a block came out cheap 88 to 95% of the time when less than 0.75 MvB of transactions paying 1 sat/vB or more were queued as it was mined, and almost never above 0.9 MvB:

| 1+ sat/vB queued when the block was mined | Blocks | Came out cheap |
|---|---|---|
| under 0.25 MvB | 855 | 95% |
| 0.5 to 0.75 | 564 | 88% |
| 0.75 to 0.9 | 278 | 67% |
| 0.9 to 1.0 | 147 | 14% |
| 1.25 to 1.5 | 225 | 10% |
| over 2 | 474 | 0% |

Almost every pool takes part: Foundry, AntPool, F2Pool, ViaBTC and others all mined about 60% cheap blocks. Only Ocean, Cloverpool and Binance Pool were mostly 1 sat/vB or more (20 to 25% cheap). So the next bus is cheap if the 1+ queue left after the tip, plus whatever arrives before the bus comes, stays under about 0.85 MvB.

New inputs (`add_physics` in `model_a/wide.py`), built only from what the row already knows: minutes until the 1+ queue fills 0.85 MvB at the recent arrival rate, the chance the bus comes first (buses come after a random wait averaging 10 minutes), and a small simulation of the next 6 and 24 buses. On their own they rank "next bus cheap after an expensive one" with an AUC of 0.83. After a cheap bus they barely help (0.57): the queue is empty then, and it comes down to how fast new traffic arrives and how long the bus takes.

| Inputs (CDF curve, two-week half-life) | Matched cost | vs last block |
|---|---|---|
| 22 original | 108.2 | −7.7% |
| **22 original + physics** | **105.6** | **−9.9%** (cheaper in 100% of day-resamples) |
| all 58 + physics | 106.8 | −8.9% |

### 5. Honest knob, seeds and tuning (round 4)

- **Seed noise is about ±2%.** The same model with four random seeds scored 105.6 to 109.8. Averaging three seeds gives 107.2 (−8.5%).
- **Tuning barely matters.** Leaves 7 or 31, minimum leaf 400, 600 rounds, half-life 10 or 21 days: every variant lands between −7.7% and −9.5%. More gain has to come from information, not knobs.
- **The model is overconfident in November.** When its λ was set to hit exactly 76%, its own predicted chance for the chosen bids was 77 to 79% in W4 and W5, but 85 to 87% in W6 and W7. Cheap buses were getting rarer (67% of buses in late October, 46% in 8 to 14 November) and a model trained mostly on earlier weeks lags. So with the honest daily knob it lands at **74.3% on time for 97.4 sats**, against the rule's 76.3% for 116.7 sats. Cheaper, but 2 points short of the target; to be fixed.

### 6. Model A joins the live board (03:28 UTC)

- **Live inputs.** johoe's live feed only covers the last 2 hours, so the live model drops the three 180-minute inputs. On the scoreboard that costs nothing: 106.9 sats (−8.8%) with the inputs a live bidder can compute, against 107.2 with all of them.
- **One code path.** The queue inputs moved into `snapshot_inputs` in `model_a/wide.py`, which both the training table and the live adapter call. The rebuilt table came out identical to the last decimal.
- **Parity check** (`experiments/live_parity.py`): for 129 blocks the collector saw live on 8 and 9 December, the inputs rebuilt from the collector's own block rows and johoe's rows up to the moment it first saw each block match the training table. The median difference is 0 for every input; a few blocks differ slightly because the snapshot was picked a minute apart.
- **The live bidder** (`model_a/live_model.py`, `live/model_a_adapter.py`) trains on everything up to 11 December 03:00 UTC, three seeds averaged. Its price of being on time (λ = 2.69) was set on the next 3 days, which it never trained on. The same 3 days set the margin of its direct rival on the board, `baseline/last-block-x-margin` (1.031). On those days, both at 76.3% on time, the model cost **67.0 sats** and the rule **90.9 sats**. That is only 224 bids: 45 recent blocks still have raw-only fee figures, and each one knocks out the 12 rows whose window it sits in.
- The collector was restarted with both new contestants at 03:28 UTC. Its window of recent blocks grew from 8 to 20 so the model has its 12 blocks.

### 7. Independent review for leakage and scoring bugs

A separate reviewer (a fresh agent that saw only the code) checked the scoreboard, the wide table and the models. Its verdict: no input reads anything from after the decision, the folds and seals hold, and the model's rows line up with the rule's row for row. It found five things worth fixing, all now fixed (commit `2158a94`):

1. **Block header times are not in order.** 1,450 of 154,179 blocks carry a header time earlier than the block below them. Block 974,042 is stamped 1 November 00:00:01 and block 974,043 is stamped 31 October 23:59:27, so one row sat in both W6's training and W6's test. A label now counts as known at the *latest* header time from the tip to the label's last block. It affected one or two rows, but the rule was wrong.
2. **`snapshot_lag_min` sneaked in a hint from the future.** Whether a block's arrival was found in the feed depends on the mempool falling *after* it arrived. It was only in the "all inputs" sets, never in the live model, and removing it changed nothing (105.60 to 105.65). It is no longer an input.
3. **Windows longer than the feed silently shrank.** The 180-minute arrival rate from a 2-hour feed was computed over 2 hours instead. It now comes out as missing. The live model never used it.
4. **The bid grid had no point at exactly 1.0.** The most common next threshold in the dev weeks is exactly 1.0 sat/vB (9% of rows), and the model's cheapest bid at or above it was 1.044. The grid now includes 0.1, every whole sat/vB from 1 to 10, and a few larger round numbers. This removes a handicap; it does not favour the model.
5. **Rounding.** `base × margin` could land one floating-point step under the threshold the margin was set from. The margin now steps up by one unit.

Two notes it raised that need no fix: `CHEAP_ROOM` (0.85 MvB) was chosen from dev-week tables and then scored on the same weeks, so dev scores are slightly optimistic, and the sealed test is the guard against that. And the long block windows do not check the "clean" flag, but no dev row is affected and the live model does not use them.

On the reviewer's last point: `live_model.py` trains on rows from 15 November to 11 December, which include the sealed test period, and prints model-versus-rule results for **11 to 14 December**. Those days are after the sealed test (which ends on 8 December). They are the new data pulled this morning for the live model, so the sealed test is still unread. Rows from the sealed period are used there only as training data for the live bidder, never scored.

### 8. Retrain every day (round 6)

A live bidder does not have to wait a week to retrain; a model takes seconds to fit. With the scoreboard retraining every morning on everything known by then (`step_days=1`), the same model got much better:

| Retrained | Half-life | Matched cost | vs last block | Cheaper in |
|---|---|---|---|---|
| every week | 14 days | 106.9 | −8.8% | 99% of resamples |
| **every day** | 14 days | **101.2** | **−13.7%** | 100% |
| every day | 7 days | 100.1 | −14.6% | 100% |

Most of the gain is in W4 and W5 (66 against 83 and 89 sats for the rule). Those are the weeks right after the middle band vanished on 18 October, and a daily model picks that up within a day or two instead of a week. (Run before the review fixes, so the exact figures moved slightly afterwards.)

### 9. Honest cost at exactly 76%

The honest score now runs each contestant's daily knob at five targets (70% to 82%) and reads its cost at exactly 76% on time off that curve (`honest_at_76`). The model's daily knob lands about 2 points short of 76% and the rule's about 0.3 points over, so the old honest columns compared different reliabilities. The rule's honest cost at exactly 76%: **116.2 sats**.

### 10. Two ideas that did not work (rounds 7 and 8)

- **Projected-queue inputs** (where the 1 MvB cutoff would sit 5, 10 and 20 minutes ahead, plus the arrival rate of 2+ and 5+ sat/vB traffic). They correlate better with an expensive next bus's price than the last price does (0.43 to 0.50 against 0.31), but the model scored −8.6% with them against −7.7% without, which is inside the seed noise. Left out.
- **Regime inputs.** W7 (8 to 14 November) is the one dev week the model does not win: 175 against 174 sats. After a cheap bus the model there mostly bid about 0.36 sat/vB, inside the middle band that vanished on 18 October, while the rule bid about 0.16. In W7 only 1.8% of next blocks after a cheap bus fell between 0.15 and 0.5 sat/vB, so 0.36 was a bad deal; the model was still half-remembering early October. Giving it the share of cheap and middle-band blocks over the last 1 and 3 days did not fix W7 (−8.5% overall, noise again). It also broke the switch week W2 (204 against 110 sats), because during the switch those inputs took values the model had never seen. Left out. Forgetting faster works better than describing the past.

### 11. How long should the model remember? (rounds 9 and 10)

"Half-life" is how fast old rows fade: with a 4-day half-life, a row from 4 days ago counts half as much as today's, and one from 8 days ago a quarter. With daily retraining (after the review fixes):

| Half-life | Matched cost | vs last block | Honest cost at exactly 76% | vs rule (116.2) |
|---|---|---|---|---|
| 14 days (round 6, before the fixes) | 101.2 | −13.7% | | |
| 7 days | 100.4 | −14.4% | 102.1 | −12.1% |
| **4 days** | **96.7** | **−17.6%** | **100.2** | **−13.8%** |
| 3 days | 98.0 | −16.5% | 101.9 | −12.3% |
| 2 days | 99.2 | −15.4% | 104.0 | −10.5% |

The curve is flat between 3 and 7 days and turns up at 2, so **4 days** is frozen as the setting. With so little memory the model is really learning "how did buses behave over the last few days, given what the queue looks like now". That makes sense in a market that changed character twice in a month. Every row in that table is cheaper than the rule in 100% of the day-resamples.

The live bidder was retrained this way and restarted at 04:08 UTC as `cdf-h1-2026121402-hl4-daily`. Its knob now comes from the last 3 days with each day bid by a model trained only on the days before it, exactly the scoreboard's honest protocol. On those days, both at 76.3% on time: model **64.6 sats**, rule 90.9.

### 12. Within 6 blocks (h6 rounds 1 and 2)

For "confirm within 6 blocks" the bid only has to beat the *cheapest* of the next 6 buses. In the two-camp weeks at least one of 6 buses is cheap 88% of the time, so the cheap camp's exact level (0.12 to 0.15 sat/vB) is what matters. The 6-block grid adds 101 points between 0.10 and 0.20.

| Contestant (dev weeks, 76% on time) | Matched cost | vs lowest of 6 |
|---|---|---|
| Last block × margin | 108.9 | |
| Average of last 6 × margin | 73.7 | |
| **Lowest of last 6 × margin** (the rule to beat) | **40.6** | |
| CDF model, weekly retraining, 14-day half-life | 24.9 | −38.7% |
| CDF model, weekly, 4-day half-life, fine grid | 24.3 | −40.1% |
| **CDF model, daily, 4-day half-life, fine grid** | **18.9** | **−53.5%** (cheaper in 100% of resamples) |

With weekly retraining the model lost W4, the week of the switch (36.0 against 25.6 sats); retraining daily fixed that (19.2). Its daily knob lands above target: 81% on time, for 20.8 sats against the rule's 40.8 at 76%. The range of honest targets was widened (60% to 82%) so its cost at exactly 76% can be read off in the final run.

A 6-block live model (`cdf-h6-2026121402-hl4-daily`, λ set on the last 3 days: 20.5 against 36.1 sats for the rule, both at 76.5% on time) joined the live board at 04:19 UTC. It races mempool.space `hourFee`, Bitcoin Core's 6-block target and its own rival, `baseline/lowest-6-x-margin` (margin 1.018).

### 13. Two last ideas, no gain (round 11)

With daily retraining and a 4-day half-life (96.7 sats matched, 100.2 honest at 76%):

| Variant | Matched | Honest at 76% |
|---|---|---|
| 24 random bids per training row instead of 12 | 101.1 | 102.9 |
| Average of a fast (4-day) and a slow (14-day) memory | 99.7 | 102.1 |

Neither helps, so the setting stays frozen: **CDF curve, 22 core inputs + queue physics (2-hour feed), 4-day half-life, retrained daily, 3 seeds** (`experiments/final_contestants.py`).

### 14. How far back should the daily knob look?

The frozen model, re-scored with its daily knob set from the last 1 to 7 days (no retraining needed):

| Look back | Model honest at 76% | Rule honest at 76% |
|---|---|---|
| 1 day | 105.0 | 120.8 |
| 2 days | 101.9 | 116.2 |
| **3 days (the default)** | **100.2** | **116.2** |
| 5 days | 99.1 | 116.6 |
| 7 days | 99.3 | 116.2 |

3 to 7 days are all about the same, so the default of 3 stays. Whatever the look-back, the model's daily knob lands about 1.7 points short of 76% (74.2 to 74.4%) while the rule's lands on or just over it. The price of being on time the model needs moves around from day to day more than the rule's margin does, and a knob set on past days misses a little on a new one. That is why the fair honest number is the cost read off at exactly 76%.

### 15. Frozen for the sealed test (04:45 UTC)

`experiments/final_contestants.py`, unchanged from here on:

- Next block: CDF curve, 22 core inputs + queue physics from a 2-hour feed, 4-day half-life, retrained every day, 3 seeds, bid grid with exact 0.1 and whole sat/vB points.
- Within 6 blocks: the same, with the finer grid between 0.10 and 0.20.

`experiments/final_verdict.py` walks both forward through 15 November to 8 December exactly as on the dev weeks. Each day it trains only on what was known before that day, and the honest knob is re-set every day from the previous 3. The rules get the same treatment.

### 16. The sealed test: Model A wins both (04:51 UTC)

Opened once, with the frozen contestants, over 15 November to 8 December 2026. Before each day, every contestant was trained only on what was known by then, exactly as on the dev weeks. The script is `experiments/final_verdict.py`. The full printout is in `logs/final_verdict.txt` and the numbers are in `experiments/results/final_verdict.json`. (The printout's columns say `dev_` because the report function keeps that name. Here they are the test weeks.)

**Next block** (cost in sats at 76% on time; lower is better):

| | Knob set inside the window | Honest (knob from the past 3 days) | Honest, read off at 76% |
|---|---|---|---|
| Last block × margin (the rule to beat) | 165.4 | 168.3 at 76.2% | 167.7 |
| Average of 6 × margin | 210.1 | 213.1 at 75.9% | 214.6 |
| **Model A** | **139.3 (−15.8%)** | 113.1 at 73.3% | **140.1 (−16.4%)** |

Week by week, the rule against Model A:

| Week | Rule | Model A |
|---|---|---|
| 15 Nov | 106.8 | 91.7 |
| 22 Nov | 100.2 | 81.5 |
| 29 Nov | 311.6 | 263.0 |
| 6 Dec (only 28 blocks) | 96.1 | 99.1 |

Model A is cheaper in each of the three full weeks. The last "week" holds only 28 blocks, about 5 hours, because the data has a gap from 6 to 8 December, so its +3% means nothing. Resampling whole days, it comes out cheaper in 97% of resamples: −14.8% on average, and the 90% range is −27.5% to −1.8%. Unlike the dev weeks, this is a real win, though the size is uncertain.

**Within 6 blocks:**

| | Knob set inside the window | Honest, read off at 76% |
|---|---|---|
| Lowest of 6 × margin (the rule to beat) | 64.0 | 64.0 |
| Average of 6 × margin | 89.4 | 96.4 |
| Last block × margin | 150.0 | 149.7 |
| **Model A** | **28.5 (−55.4%)** | **30.1 (−52.9%)** |

It is cheaper in every week and in 100% of day resamples. The average saving is −53.9%, and the 90% range is −63.4% to −40.2%.

**How it compares with the dev weeks.** On the dev weeks the next-block model saved 17.5% (knob inside the window) and 13.8% (honest at 76%). Here the savings are 15.8% and 16.4%. The 6-block model saved 53.5% on dev and 55.4% here. So the dev numbers were not luck from tuning on those weeks.

**Caveats, stated plainly:**

- The model's honest knob still lands short of 76%. It reached 73.3% here, against 74.2% on the dev weeks. If you run it with yesterday's knob, you get slightly fewer on-time bids than you asked for. The "read off at 76%" column fixes this for the comparison, but a live user would need a small safety margin on the knob.
- 29 November to 5 December was an expensive week for everyone (the rule paid 312 sats). The model's biggest saving in sats came there, so the average leans on one week. The day resampling accounts for that, and the win holds in 97% of resamples.
- The transparency note in section 1 still applies. Before the freeze, two weekly aggregate figures for these weeks were seen once. No choice in sections 2 to 15 used them.

### 17. After the sealed test: a third window and a look at the knob (05:15 UTC)

Two questions, answered without touching the sealed test again. Both use only the dev weeks and the days after the sealed test (8 December 10:50 UTC to 14 December). No choice used those days. But 11 to 14 December was not unseen: the live models' knob days printed costs for it once, in sections 6 and 11 (model 64.6 against the rule's 90.9).

**A third window: 8 to 14 December** (`experiments/post_test.py`, the frozen contestants unchanged; 494 next-block rows, 430 for 6 blocks):

| | Rule (knob inside the window) | Model A (knob inside the window) |
|---|---|---|
| Next block | 131.0 | 126.8 (−3%) |
| Within 6 blocks | 59.0 | 39.1 (−34%) |

Resampling whole days:

- **Within 6 blocks:** Model A is cheaper in 97% of resamples (−27% on average, 90% range −45% to −1%). The lead holds.
- **Next block:** Model A is cheaper in only 59% of resamples (−0.6% on average, 90% range −14% to +18%). That range covers both a tie and the 14 to 19% lead of the sealed weeks. The window also splits in two. On 8 to 10 December (270 rows) it is a tie (185.0 against 183.3). On 11 to 14 December (224 rows) the model is 27% cheaper (66.6 against 90.9). **Too little data to tell whether the next-block edge has shrunk.** Worth watching on the live board. (The sealed test's last "week" has only 28 blocks, so it adds no evidence.)

With the live-style knob (set each morning from the past 3 days), only 362 and 298 of these rows can be scored. 9 December is left out: after the data gap on 6 to 7 December, its 3-day look-back has only 81 known rows (66 for 6 blocks), under the 100 needed. On those rows (8 and 10 to 14 December):

- Next block: both overshoot 76%. The rule lands at 78.5% for 109.1 sats and Model A at 83.7% for 145.8. Read off at exactly 76%, Model A costs 93.9 against the rule's 99.7 (−6%).
- Within 6 blocks: Model A overshoots badly (93.3% on time for 44.7 sats, against the rule's 78.9% for 35.9). Even asked for 60%, it lands at 85.6% for 38.1 sats. The rule costs about 36.7 at that reliability. **On these rows, the 6-block model with its live knob was safer but no cheaper.**

**Why: the knob, not the model.** The knob λ is the price on lateness that turns the model's chances into one bid. Its on-time rate depends on the mix of easy blocks (the model is sure the cheap camp will come) and hard ones. When the mix changes from the days the knob was set on, the knob misses: next block 74.2% on dev, 73.3% on the sealed test, 83.7% here; within 6 blocks 81.0%, 72.1% and 93.3%. The rule's margin misses too, but by less.

**Can the knob be set better?** (`experiments/knob_study.py`). The same frozen bids, with the knob set seven ways, scored on the dev weeks (3,939 blocks). Two are left out of the table: own-chance knobs over the last 36 blocks, which cost about 4% more.

| Knob | Next block: on time when asked 76% | Worst day | Cost at exactly 76% | 6 blocks: on time when asked 76% | Cost at exactly 76% |
|---|---|---|---|---|---|
| Daily, from the past 3 days (current) | 74.2% | 55% | 100.2 | 81.0% | **19.1** |
| Hourly, from the past 24 hours | **75.7%** | **62%** | 101.8 | 78.4% | 23.3 |
| Hourly, from the past 72 hours | 74.8% | 62% | 101.4 | 80.8% | **19.1** |
| Every block, from the model's own chances over the last 144 blocks | 72.6% | 57% | **99.9** | 79.5% | 20.0 |
| The same, with a daily correction for overconfidence | 75.4% | 61% | 101.1 | 78.9% | 20.1 |

- No knob is meaningfully cheaper than the current one at a true 76%. The cheapest, the model's own chances over 144 blocks, beats it by 0.3% for the next block and is 5% dearer for 6 blocks. The five in the table are within 2% of each other for the next block. **The current daily knob stays.**
- For the next block, the hourly 24-hour knob gives the steadiest service: it lands at 75.7% when asked for 76%, its worst day is 62% instead of 55%, and the day-to-day spread is 4.6 points instead of 7.1. It costs about 1.6% more. This is the one to use if a user cares more about getting the reliability they asked for than about the last sat. It is not on the live board, because it needs 24 hours of stored model curves, which the live board doesn't keep yet.
- The model's own chances are overconfident at the bid it picks: on dev it expects 78.4% on time and gets 74.2%. Picking the cheapest bid tends to land where the estimated chance happens to be too high (the "optimizer's curse"). A knob that trusts the chances therefore needs a correction, and the correction drifts too.
- Asking for 77.5% to get a real 76% (the dev-week shortfall) is rejected. The shortfall isn't stable: −1.8 points on dev, −2.7 on the sealed test, +7.7 after it.
- A first version of the after-test script let its warm-up week overlap the scored days, so some blocks counted twice in the knob's history. It was found and fixed before any of these numbers were written down. The sealed-test verdict was not affected: its weeks don't overlap.

**Where the next-block model saves, and what changed in December** (`experiments/h1_fade.py`, analysis only). Split each bid by whether the last bus was cheap (under 0.3 sat/vB):

| | Dev weeks | 8 to 14 Dec |
|---|---|---|
| After a dear bus, the next one was cheap | 35% | 24% |
| Model minus rule, after a cheap bus (sats per bid, over the whole window) | +15.9 | +18.4 |
| Model minus rule, after a dear bus | −36.5 | −22.5 |

The model saves money after a *dear* bus. It knows the cheap camp often comes back next time, so on average it bids lower than "last bus × margin". (The typical bid isn't lower: in December the model's median bid after a dear bus was 1.44 against the rule's 1.28. The saving comes from the rows where it bets on the cheap camp.) After a *cheap* bus it pays more than the rule, as insurance against a jump to the dear camp. On 8 to 14 December, dear buses came in longer runs: after a dear bus, the next one was cheap only 24% of the time instead of 35%. The bet on the cheap camp paid off less, and the insurance cost a bit more (+18.4 against +15.9). If the next-block edge has shrunk (the data can't tell yet), this is the likely reason. Daily retraining follows such a shift if it lasts.

### 18. The hand-written numpy network on the scoreboard (05:35 UTC)

The rules of this run kept the numpy network (`learn/`, 22 inputs → 16 → 16 → 1, written by hand with backprop and Adam) as one contestant. Until now it had only been scored on the old fixed split, so here it is on the rolling weeks (`experiments/numpy_net.py`, dev weeks only, matched cost at 76%):

| Contestant | Dev weeks | vs last block × margin (117.2) |
|---|---|---|
| Numpy net as it was: predicts the change from the last bus, pinball loss at 76%, × margin, retrained weekly | 123.3 | +5.2% |
| The same with Model A's recipe: 4-day half-life, retrained daily | 127.5 | +8.8% |
| The numpy net doing Model A's job: the on-time chance of every candidate bid (weekly, 4-day half-life) | 135.1 | +15.3% |
| LightGBM doing the same job on the same 22 inputs, weekly (section 4, two-week half-life) | 108.2 | −7.7% |
| Model A: LightGBM, daily, 4-day half-life, queue physics, 3 seeds | 96.7 | −17.5% |

The fair row to compare the curve network with is the weekly LightGBM one on the same 22 inputs (108.2). Model A has more going for it: daily retraining, queue physics and three seeds. The networks are also handicapped in one way: they hold out their newest 2 days to decide when to stop training and never train on them. With a 4-day half-life those are the days that count most. Even against the fair row, the gap is large (135.1 against 108.2).

None of the network versions beat the rule. So two things together make Model A work, and neither works alone:

- **The job**: pricing every candidate bid instead of guessing one number. The single-number network is stuck near the rule, whatever recipe it gets.
- **The tool**: gradient-boosted trees (LightGBM). The same job in the small network does worse than the rule. My best guess at why, which I haven't tested: bus prices sit in tight camps (about 0.12 to 0.15, and exactly 1, 2, 3 ... sat/vB), and the on-time chance jumps at those exact prices. A tree can cut at "bid ≥ 0.146" exactly. A 16-unit ReLU network has to bend straight-line pieces to fit the jumps, so it smooths them out, and the cheapest on-time bid then lands a little too high. That costs most on cheap buses, where 0.146 against 0.18 is already 23% more.

This is a common pattern with tables of numbers that have sharp steps: trees usually beat small networks. It doesn't mean networks can't learn this. They would need many more units and rounds, or hand-made inputs that mark the jumps.

### 19. Against mempool.space and Bitcoin Core (06:05 UTC)

mempool.space's `fastestFee` and `hourFee` and Bitcoin Core's estimate have no history to replay, so they never ran on the rolling weeks. The live board has logged them since block 979,275 (8 December), though. Those blocks fall inside the after-the-test window, where Model A and the rules were already walked forward (section 17). So on the blocks both have (8 December 11:47 to 10 December 00:22 UTC), everyone can be scored against the same threshold (`experiments/external_replay.py`). That threshold is the repaired one the models are scored on. The live board's own thresholds match it on 92% of these blocks.

mempool.space and Core have no knob: each is on time however often it happens to be. So Model A and the rule are shown at the same on-time rate as each estimator. Their knob is set with hindsight over these same blocks, which flatters them a little.

**Next block** (172 blocks):

| Contestant | On time | Cost (sats) | Model A at that rate | Last bus × margin at that rate |
|---|---|---|---|---|
| mempool.space `fastestFee` | 74.4% | 215.8 | 218.9 (+1%) | 187.7 (−13%) |
| mempool.space `fastestFee`, whole sat/vB | 73.3% | 230.3 | 207.7 (−10%) | 185.6 (−19%) |
| At 76% | | | 232.7 | 215.9 |

**Within 6 blocks** (167 blocks):

| Contestant | On time | Cost (sats) | Model A at that rate | Lowest of 6 × margin at that rate |
|---|---|---|---|---|
| mempool.space `hourFee` | 41.3% | 86.1 | 29.8 (−65%) | 89.6 (+4%) |
| Bitcoin Core, 6-block target | 82.6% | 140.7 | 118.5 (−16%) | 95.9 (−32%) |
| At 76% | | | 102.1 | 92.3 |

What this says, plainly:

- On these two days, **the simple rules beat everyone**, Model A included. This is the 8 to 10 December stretch where Model A tied the rule in section 17. It was an expensive spell (over 200 sats a transaction for the next block), with long runs of dear buses.
- Model A matches `fastestFee` at the same reliability and beats the whole-number version by 10%. For 6 blocks it beats Core's estimate by 16% at Core's reliability.
- `hourFee` is a poor guide to "within 6 blocks": it was on time only 41% of the time. (It aims at about an hour, which is 6 blocks on average, but its price is a mid-queue guess rather than a guarantee.)
- 172 blocks over two days is a small sample, and it is one regime. The sealed test's three full weeks remain the main evidence. There, Model A beat the rule by 16% and 55%.

The live-board summary (`experiments/live_board.py`) now lists all of them: `fastestFee` and its whole-number version next to Model A for the next block, `hourFee` and Core's 6-block target next to it for 6 blocks, and Core's 2-block target and `halfHourFee` on their own. Model A has no 2- or 3-block model.

### 20. The live board (04:17 to 07:22 UTC)

Model A's two live models (`cdf-h1-2026121402-hl4-daily` and `cdf-h6-2026121402-hl4-daily`) bid on blocks 980,081 to 980,100. Blocks were slow: 20 arrived in about 3 hours. At about 07:22 UTC another Claude session stopped this collector, copied its database and log, and carried on the board from its own worktree (branch `claude/fee-predictor-training-09c4f0`). This branch's `live/bids.sqlite` holds everything up to block 980,100 (1,884 bids). The summary below comes from `experiments/live_board.py` and is saved in `logs/live_board_final.txt`.

**Model A bid on only 11 of 19 blocks at each horizon.** Seven times it refused with "untrusted fee figures in window" and once with "snapshot too old". When a new block first appears, mempool.space sometimes only has whole-number fee figures for it ("summary-raw"). That was true for blocks 980,089, 980,094, 980,098 and 980,099 when first seen. Model A was trained only on repaired figures, and its 12-block window refuses unrepaired ones. So it skipped every block whose window still held one. The rules bid on whatever figures they get. In the database those blocks were later upgraded to proper figures, but the bid had already been missed. **For live use, Model A needs a fallback:** re-fetch the newest block's figures, read the repaired ones from the database, or bid the rule when its inputs aren't trusted. Not done here, because the board had moved to the other session.

On the blocks where every contestant bid (cost in sats for 140 vB):

| Next block (11 blocks, 980,081 to 980,093) | On time | Cost |
|---|---|---|
| **Model A** | 9/11 | 64.1 |
| Last bus × margin | 9/11 | 69.6 |
| Last bus, no margin | 6/11 | 67.6 |
| Average of 6 × margin | 8/11 | 63.9 |
| mempool.space `fastestFee` | 10/11 | 146.4 |
| mempool.space `fastestFee`, whole sat/vB | 10/11 | 152.7 |

| Within 6 blocks (10 blocks, 980,081 to 980,092) | On time | Cost |
|---|---|---|
| **Model A** | 8/10 | 21.0 |
| Lowest of 6 × margin | 6/10 | 20.4 |
| mempool.space `hourFee` | 2/10 | 23.1 |
| Bitcoin Core, 6-block target | 0/10 | 19.9 |

Other horizons over the same stretch (no Model A there): Core's 2-block target was on time 15 of 15 times for 130.2 sats, and `halfHourFee` 14 of 14 within 3 blocks for 73.2.

Ten or eleven blocks prove nothing. Model A was on time as often as the rule and a little cheaper for the next block, and more often on time for 6 blocks at about the same cost. `fastestFee` paid more than twice as much. A gap of one or two on-time bids out of ten is noise. The sealed test (section 16) remains the evidence. The live board's real finding is the 42% of blocks Model A couldn't bid on.

### End of the run (07:30 UTC)

The run stopped here, before the 8-hour cap: the plan was finished and the live board had moved to another session. Nothing was pushed. Everything is in local commits on `claude/fee-predictor-training-7c0f88`.
