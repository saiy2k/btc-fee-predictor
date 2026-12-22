# Fee comparison web app: the plan

Written 20 December 2026. A public page that shows what each live fee service asks right now, how often each has been on time, what it costs, and where our model stands. Firebase serves the page, Cloud Run runs the model.

## 1. What the page shows

One page, two tabs: **Next block** and **Within 3 blocks**. Each tab has:

- our current bid and every service's current quote;
- on-time rate and average cost for a 140 vB transaction, all on the same blocks;
- a chart of recent blocks: the entry price each time, our bid, and one service to compare with.

| Service | Next block | Within 3 blocks | Scores |
|---|---|---|---|
| Our model | `steady/h1-vs-fastestFee` | `steady/h3-vs-core3` | from when the steady bids start; the race of 18 to 21 December is shown apart |
| mempool.space | `fastestFee` | `halfHourFee` | on the same blocks as ours |
| Bitcoin Core (via Blockstream) | target 1, the same number as target 2 | target 3 | on the same blocks as ours |
| BitGo | target 1 | target 3 | from when the recorder starts |
| Strike | target 1 | none | from when the recorder starts |
| BlockCypher | "high", target not stated | none | from when the recorder starts |
| Augur (Block) | none | 3 blocks, 80% confidence | from when the recorder starts |
| Bitcoiner.live | none | 30 minutes | from when the recorder starts |
| WhatTheFee | none | 3 blocks, 80% confidence | once its units are confirmed |

Left out: emzy and bitview (near-identical copies of mempool.space), Blockchain.com (returns zeros), Newhedge (paid), Blockchair (one fee, no target).

**The page has to say:**

- "on time" is estimated from each block's fees, not from real transactions;
- our model uses mempool.space's data and quotes as inputs;
- a service with no scores yet shows "not scored yet", never a guess.

## 2. How it fits together

```
Cloud Scheduler, every minute ──> Cloud Run: predict ──> Firestore ──> page on Firebase Hosting
Cloud Scheduler, every 6 hours ─> Cloud Run: retrain ──> Cloud Storage (models, training data)
```

| Part | Job |
|---|---|
| **Firebase Hosting** | Serves `web/public`: plain HTML, CSS and JavaScript, no build step |
| **Firestore** | `board/latest`: everything the page needs in one document, about 12 KB. Also the blocks, bids and scores that `live/bids.sqlite` holds today |
| **Predict** (Cloud Run) | Checks for a new block. If there is one: collects all quotes at the same moment, makes our bid, scores earlier bids, rewrites `board/latest` |
| **Retrain** (Cloud Run job) | Refreshes the data, retrains, and replaces the live model only if the new one is better |
| **Cloud Storage** | Model files and training tables (about 320 MB processed today, plus raw data) |

Cloud Run rather than Cloud Functions, because LightGBM needs a system library (OpenMP) that Functions may not include. One container image can serve both jobs.

`web/tools/board.py --watch` (a login agent, `live/launchd.sh`) writes `web/public/data/board.json` from `live/bids.sqlite` at every block, in the shape of `board/latest`. The page reads it every 30 seconds, and falls back to `sample.json` when it is missing. Moving to Firestore means changing one function, `load()` in `web/public/app.js`.

## 3. Steps

| # | Step | Done when |
|---|---|---|
| 1 | **Page template** with sample data, no backend | You're happy with how it looks |
| 2 | **Recorder** for the services not logged yet. A separate process that only reads the race's data | Their quotes are saved at every block |
| 3 | **Verdict** of the race (ends 21 December, 07:00 UTC), then merge the model's branch | The result is in the run log |
| 4 | **Rolling bids.** The bidding plan steers towards the race's end time. It needs a rolling window instead, tested on the recorded blocks. Built and tested on 22 December (run log, section 46) | It does as well as the race version on past blocks |
| 5 | **Go live from the Mac.** The collector writes `board/latest` to Firestore and the page reads it | The public page updates within a minute or so of each block |
| 6 | **Move to Cloud Run.** Bid log to Firestore, container image, two schedules. Run it beside the Mac for a few days | Both make the same bids from the same inputs, and few blocks are missed |
| 7 | **Switch over** and stop the Mac processes | A week without gaps |

Step 2 is worth doing early: past quotes can't be recovered, so those scores only start when it does.

**Only you can do:** create the Firebase project, sign in on the command line, and turn on the Blaze plan with a budget alert (needed at step 6, not before).

## 4. Cost

Estimates from the published prices, not measured.

| Part | Per month |
|---|---|
| Hosting (360 MB a day free) | $0 |
| Firestore (50,000 reads and 20,000 writes a day free) | $0 at low traffic |
| Predict and retrain on Cloud Run | $0 to $6 |
| Cloud Storage, Scheduler (3 free schedules), image storage | probably under $1 |

An open page reads Firestore about 144 times a day, once per block.

## 5. Risks and open questions

- **Missed blocks.** Checking once a minute may miss an estimated 5 to 10% of blocks, when the next one arrives before our bid is in. If that is too many, a small always-on VM (about $3.65 a month) checks every 10 seconds instead.
- **Blocked or limited requests.** The fee services may treat a data centre's address differently from a home one. BlockCypher's limit is already tight. Test at the start of step 6.
- **Overlapping runs.** Two predict runs must never bid on the same block: one instance at most, and bids written once per block.
- **Retraining memory** has not been measured. It takes about 4 minutes on the Mac.
- **WhatTheFee's units** are undocumented. Ask its author before showing it.
- **Old quotes.** If updates stop, the page must say how old its data is instead of looking live.
