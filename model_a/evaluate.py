"""Score bids on historical rows the way the live benchmark scores them, and the baselines to beat.

    uv run python -m model_a.evaluate     # last-block and average-6 baselines on val and test, per era

From your own code, with `pred` your model's feerate in sat/vB for each row:

    from model_a.evaluate import score, tune_margin
    m = tune_margin(pred_val, meta_val["thr_next"], target=0.76)   # on validation only
    print(score(pred_test * m, meta_test["thr_next"]))

A bid is on time if it is at or above the lowest threshold of the next k
blocks (live/scorer.py). Its quoted cost is the bid times one fixed
transaction size. Rows whose next blocks were all empty are misses for
everyone, so load the rows with keep_empty=True when scoring bids.
"""

from __future__ import annotations

import numpy as np

from live.scorer import TX_VSIZE
from model_a.dataset import ERAS, load


def score(bid: np.ndarray, thr_next: np.ndarray) -> dict[str, float]:
    on_time = bid >= thr_next
    return {"n": int(len(bid)), "on_time": float(on_time.mean()), "cost_sats": float((bid * TX_VSIZE).mean()),
            "mean_bid": float(bid.mean())}


def log_mse(pred_log: np.ndarray, y: np.ndarray) -> float:
    """Mean squared error on the log scale, over rows with a finite target: the training loss."""
    ok = np.isfinite(y)
    return float(np.mean((pred_log[ok] - y[ok]) ** 2))


def tune_margin(pred: np.ndarray, thr_next: np.ndarray, target: float) -> float:
    """Smallest m such that bidding pred * m is on time for at least `target` of the rows."""
    need = np.sort(thr_next / pred)          # the margin each row needs; infinite when nothing confirmed
    k = int(np.ceil(target * len(need))) - 1
    if not np.isfinite(need[k]):
        raise ValueError(f"no margin reaches {target:.0%}: too many rows had only empty blocks after them")
    return float(need[k])


def _row(name: str, s: dict[str, float], extra: str = "") -> str:
    return f"  {name:34s} {s['n']:6d}  {s['on_time']:7.1%}  {s['cost_sats']:9.1f}  {s['mean_bid']:8.3f}  {extra}"


def main() -> None:
    train_mean = load("train")[1].mean()     # what a model with no inputs learns from both eras
    print("Log-scale error of each prediction (the loss a model has to beat):")
    for era in ERAS:
        for split in ("val", "test"):
            _, y, m = load(split, era=era)
            print(f"  {era} {split:5s} last-block {log_mse(np.log(m['thr_last']), y):.4f}   "
                  f"average-6 {log_mse(np.log(m['avg6']), y):.4f}   "
                  f"predict the training mean {log_mse(np.full(len(y), train_mean), y):.4f}")

    print("\nBids for the next block, scored like the live benchmark (cost for a 140 vB transaction):")
    print(f"  {'':34s} {'rows':>6s}  {'on time':>7s}  {'cost':>9s}  {'mean bid':>8s}")
    val = {era: load("val", keep_empty=True, era=era)[2] for era in ERAS}
    test = {era: load("test", keep_empty=True, era=era)[2] for era in ERAS}
    both_val = load("val", keep_empty=True)[2]
    for era in ERAS:
        for split, d in (("val", val[era]), ("test", test[era])):
            print(f" {era} {split}")
            print(_row("last block", score(d["thr_last"], d["thr_next"])))
            print(_row("average of last 6", score(d["avg6"], d["thr_next"])))
        print(f" {era} test, last block times a margin tuned on {era} val")
        for target in (0.76, 0.90):
            m = tune_margin(val[era]["thr_last"], val[era]["thr_next"], target)
            print(_row(f"target {target:.0%}", score(test[era]["thr_last"] * m, test[era]["thr_next"]), f"m = {m:.3f}"))
    print(" test, last block times one margin tuned on both eras' val")
    for target in (0.76, 0.90):
        m = tune_margin(both_val["thr_last"], both_val["thr_next"], target)
        for era in ERAS:
            print(_row(f"{era}, target {target:.0%}", score(test[era]["thr_last"] * m, test[era]["thr_next"]),
                       f"m = {m:.3f}"))


if __name__ == "__main__":
    main()
