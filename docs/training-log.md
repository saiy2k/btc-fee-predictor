# Fee predictor training log (14 December 2026 run)

An autonomous run to make Model A, the fee predictor, beat the simple baselines. It started on 14 December 2026 at 02:52 UTC with an 8-hour cap. Every major change is logged here, newest last.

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
