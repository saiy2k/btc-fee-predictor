# References

Related projects for Model A and the live fee benchmark. Noted 12 December 2026.

## CUBOPLUS bitcoin-mempool-fee-predictor

https://github.com/CUBOPLUS-BTC/bitcoin-mempool-fee-predictor

The closest open ML project to Model A.

- **What it does:** XGBoost and LightGBM, averaged, predict the fee for the block at N+1, N+3 and N+6. The inputs are mempool.space snapshots taken every 2 minutes. It also has a FastAPI service, a React frontend and hourly automatic retraining.
- **Label:** the minimum fee of the block at that height, falling back to the median or "fastest" fee. A single odd low-fee transaction can set the minimum, which our 10th-percentile threshold avoids.
- **Bid headroom:** adds a 5–15% safety margin to the averaged prediction, larger when the two models disagree.
- **Scoring:** how often its fee gets in, overpaying, stuck rate, and savings against always paying the "fastest" fee. It is not compared with Bitcoin Core or mempool.space.
- **Gaps:** the config sets a 0.7 asymmetric loss, but it is only used in reporting; both models train on plain squared error. The retrain log of 2 December 2026 shows R² = 0 and identical 3- and 6-block errors of about 195 sat/vB, which suggests too little data or the fallback labels.
- **Worth borrowing:** predicting several horizons at once, a margin that grows with model disagreement, and the API structure.

## btc-fee-oracle

https://github.com/jaredjester/btc-fee-oracle

A small, self-hosted ML fee estimator. Only the README has been read.

- **What it does:** Ridge regression on mempool.space data and recent blocks predicts sat/vB for 1, 3, 6 and 144-block targets. It runs on a Raspberry Pi, stores history in SQLite, and serves `GET /estimate?target=N`.
- **Unknown:** what it uses as the label and how it is evaluated. It publishes no comparison with Core or mempool.space.

## FENN: "Transaction Fee Estimation in the Bitcoin System" (Zhang et al., 2024)

https://arxiv.org/abs/2405.15293

The closest work in intent: an ML fee estimator compared directly with Bitcoin Core. **Its code is not public.** The paper has no code link, and a GitHub search found nothing.

- **What it does:** a neural network combining transaction features, the mempool's fee distribution, and features of recently mined blocks. Sequence models (LSTM and attention) forecast the future mempool and network state.
- **Baselines:** Bitcoin Core, MSLP, BtcFlow and a plain LSTM. In its results table Core scores about 433 against roughly 80–82 for FENN. The metric has not been checked yet.
- **Next step:** read the paper in full for its label, metric and data split. Reproducing its comparison would mean rebuilding it from the paper or asking the authors for the code.

## Bitcoin Core mempool-based fee estimator (PR #34075)

https://github.com/bitcoin/bitcoin/pull/34075 · discussion: https://delvingbitcoin.org/t/mempool-based-fee-estimation-on-bitcoin-core/703

Not ML, but the same question, and part of the "Core" the live benchmark competes against.

- **What it does:** takes a percentile of the top projected mempool block (75th for economical, 50th for conservative) and uses it only to *lower* the estimate from Core's history-based estimator (`CBlockPolicyEstimator`).
- **Option:** `estimatesmartfee` gains a `fee_rate_estimator` choice: `block_policy`, `mempool_policy`, or the default combined behaviour.
- **Reported results:** about 29% less overestimation, according to a newsletter covering the merge. The early Delving Bitcoin backtest covered about 120 blocks: 0.03% of estimates overpaid and 26% underpaid. None of these figures has been checked.
- **Why it matters:** its backtests score overpaying and underpaying against real blocks, close to our cost versus on-time rate. Check which estimator mode the live adapters query, because the Core baseline changes with it.
