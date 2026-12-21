"""Keep the duel models fresh: refresh the data and retrain them every few hours, forever.

    nohup uv run python -m live.retrain_loop --hours 6 >> logs/retrain.log 2>&1 &

Runs at fixed UTC times (00:20, 06:20, 12:20 and 18:20 with --hours 6). Each run is a fresh process
(data.refresh, model_a.duel_live, then model_a.stage2_live), so code changes are picked up at the next run. The collector
reloads a model as soon as its meta.json changes. A failed run is logged and tried again every 15 minutes, while there is
room before the next slot: on 15 Dec 2026 the 00:20 run failed in a two-hour network outage, and the models would
otherwise have waited until 06:20. On start, if the live models are older than one slot (the Mac was off or asleep
through a slot), it retrains at once instead of waiting for the next slot.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

OFFSET = 20 * 60   # minutes past the slot, so the newest blocks have their effective feerates
RETRY = 15 * 60    # after a failed run (usually the network), try again this much later
MODELS = Path(__file__).resolve().parent.parent / "models"


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), msg, flush=True)


def next_slot(hours: float, now: float) -> float:
    step = hours * 3600
    t = (now - OFFSET) // step * step + OFFSET
    while t <= now:
        t += step
    return t


def last_trained(models: Path = MODELS) -> float:
    """When the oldest live model was trained (model_a/duel_live.py's meta.json); 0 if there is none or one cannot be read."""
    metas = sorted(models.glob("cdf_h*/meta.json"))
    try:
        return min(json.loads(m.read_text())["trained_at"] for m in metas) if metas else 0.0
    except (OSError, ValueError, KeyError):
        return 0.0


def stale(hours: float, now: float, trained: float) -> bool:
    return now - trained > hours * 3600


def run_once() -> bool:
    """Refresh, then the two fits. False as soon as a step fails."""
    for step in (["data.refresh"], ["model_a.duel_live"], ["model_a.stage2_live"]):
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", *step], capture_output=True, text=True)
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-8:])
        log(f"{' '.join(step)}: exit {r.returncode} in {time.time() - t0:.0f}s\n{tail}")
        if r.returncode != 0:
            return False
    return True


def run_slot(hours: float, run: Callable[[], bool] = run_once,
             clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep) -> int:
    """One slot's run, tried again every RETRY seconds after a failure while a retry still ends a RETRY
    before the next slot. Returns the number of tries."""
    following = next_slot(hours, clock())
    tries = 1
    while not run():
        if clock() + 2 * RETRY > following:
            log("run failed; next try at the next slot")
            break
        log(f"run failed; trying again in {RETRY // 60} min")
        sleep(RETRY)
        tries += 1
    return tries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=6)
    ap.add_argument("--now", action="store_true", help="also run once right away")
    a = ap.parse_args()
    trained = last_trained()
    run_now = a.now or stale(a.hours, time.time(), trained)
    if run_now and not a.now:
        log(f"models last trained {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(trained))}, over {a.hours:g} h ago: retraining now")
    while True:
        if not run_now:
            t = next_slot(a.hours, time.time())
            log(f"next retrain at {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(t))}")
            time.sleep(max(0.0, t - time.time()))
        run_now = False
        run_slot(a.hours)


if __name__ == "__main__":
    main()
