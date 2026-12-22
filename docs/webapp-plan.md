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
| Strike | target 1 | none | from block 981,144 on 22 December, shown once there are 100 blocks |
| Augur (Block) | none | 3 blocks, 80% confidence | from block 981,144 on 22 December, shown once there are 100 blocks |
| Bitcoiner.live | none | 30 minutes | from block 981,144 on 22 December, shown once there are 100 blocks |
| WhatTheFee | none | 3 blocks, 80% confidence | once its units are confirmed |

Left out for their terms, read on 22 December: BitGo (no automated data collection without written permission) and BlockCypher (internal use only, and its "high" fee has no stated target). Bitcoiner.live allows non-commercial use only, with credit.

Also left out: emzy and bitview (near-identical copies of mempool.space), Blockchain.com (returns zeros), Newhedge (paid), Blockchair (one fee, no target).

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
| **Firestore** | `Fee_board/latest`: everything the page needs in one document, about 12 KB. Also the blocks, bids and scores that `live/bids.sqlite` holds today |
| **Predict** (Cloud Run) | Checks for a new block. If there is one: collects all quotes at the same moment, makes our bid, scores earlier bids, rewrites `Fee_board/latest` |
| **Retrain** (Cloud Run job) | Refreshes the data, retrains, and replaces the live model only if the new one is better |
| **Cloud Storage** | Model files and training tables (about 320 MB processed today, plus raw data) |

Cloud Run rather than Cloud Functions, because LightGBM needs a system library (OpenMP) that Functions may not include. One container image can serve both jobs.

`web/tools/board.py --watch` (a login agent, `live/launchd.sh`) builds the board from `live/bids.sqlite` at every block. With `--publish` it also sends it to Firestore, as one document, using the Mac's `gcloud` sign-in. The public page reads that document every minute while someone is looking at it. A page opened from localhost reads `web/public/data/board.json` instead, or `sample.json` when that is missing.

**Out of date.** A block can take over an hour, so an old block alone doesn't mean something broke. Every 5 minutes the board checks that its newest block is still the chain's newest, and records when it last was (`checked_at`). After 15 minutes without that, the page shows an "Out of date" warning, whatever stopped: the collector, the board, the network or the Mac.

**Where it lives.** Site `btc-fee-predictor` in the Firebase project `sat-the-standard`, which other sites share. The hosting part of `firebase.json` covers this site only. `firestore.rules` covers the whole shared database: browsers can read only the collections listed there, and can write nothing. A new site that reads the database needs a line in it. Deploy it with `firebase deploy --only firestore:rules`. A preview link: `firebase hosting:channel:deploy review`. The public address: `firebase deploy --only hosting`.

## 3. Steps

| # | Step | Done when |
|---|---|---|
| 1 | **Page template** with sample data, no backend | You're happy with how it looks |
| 2 | **Recorder** for the services not logged yet. A separate process that only reads the bid log (`live/quotes.py`). Running since 22 December | Their quotes are saved at every block |
| 3 | **Verdict** of the race (ends 21 December, 07:00 UTC), then merge the model's branch | The result is in the run log |
| 4 | **Rolling bids.** The bidding plan steers towards the race's end time. It needs a rolling window instead, tested on the recorded blocks. Built and tested on 22 December (run log, section 46) | It does as well as the race version on past blocks |
| 5 | **Go live from the Mac.** The board builder writes `Fee_board/latest` to Firestore and the page reads it. Public since 22 December at btc-fee-predictor.web.app | The public page updates within a minute or so of each block |
| 6 | **Move to Cloud Run.** Bid log to Firestore, container image, two schedules. Run it beside the Mac for a few days | Both make the same bids from the same inputs, and few blocks are missed |
| 7 | **Switch over** and stop the Mac processes | A week without gaps |

Past quotes can't be recovered, so a service's scores only start when its recording does.

**Only you can do:** set a budget alert on the Firebase project. It is on the paid plan already, so use above the free limits is billed.

## 4. Cost

Estimates from the published prices, not measured.

| Part | Per month |
|---|---|
| Hosting (360 MB a day free) | $0 |
| Firestore (50,000 reads and 20,000 writes a day free) | $0 at low traffic |
| Predict and retrain on Cloud Run | $0 to $6 |
| Cloud Storage, Scheduler (3 free schedules), image storage | probably under $1 |

A page kept in view all day reads Firestore 1,440 times, once a minute, so about 35 such pages fit in the free reads. The project's other sites share that limit.

## 5. Risks and open questions

- **Missed blocks.** Checking once a minute may miss an estimated 5 to 10% of blocks, when the next one arrives before our bid is in. If that is too many, a small always-on VM (about $3.65 a month) checks every 10 seconds instead.
- **Blocked or limited requests.** The fee services may treat a data centre's address differently from a home one. Test at the start of step 6.
- **Overlapping runs.** Two predict runs must never bid on the same block: one instance at most, and bids written once per block.
- **Retraining memory** has not been measured. It takes about 4 minutes on the Mac.
- **WhatTheFee's units** are undocumented. Ask its author before showing it.
- **Old quotes.** If updates stop, the page must say how old its data is instead of looking live.
