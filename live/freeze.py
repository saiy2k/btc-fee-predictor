"""Freeze the duel contestants for the verdict race (docs/beat-mempool-core-log.md).

Adds one `final/...` contestant per duel to live/contestants.json, with the knob chosen before the race
and `start` at the race's first moment: its controller counts only blocks bid from then on, and so does
the verdict (experiments/standings.py --since). Writes live/frozen.json: the git commit everything runs
from, the race window, the live recipes and the final contestants, so the verdict can be checked
against what was frozen. Run it shortly before the start; nothing under live/ or model_a/ changes after.

    uv run python -m live.freeze --stage2 1,2,3 [--start 2026-12-18T07:00] [--end 2026-12-21T07:00]
                                  [--knobs '{"1": [4, 0.4, 0.01], "2": [8, 0.4, 0.01], "3": [8, 0.4, 0.01]}']
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path

LIVE = Path(__file__).resolve().parent
SPECS = LIVE / "contestants.json"
FROZEN = LIVE / "frozen.json"

DUELS = [  # (name, horizon, opponent)
    ("final/h1-vs-fastestFee", 1, "mempool.space/fastestFee"),
    ("final/h1-vs-fastestFee-integer", 1, "mempool.space/fastestFee-integer"),
    ("final/h2-vs-core2", 2, "bitcoin-core/target-2"),
    ("final/h3-vs-core3", 3, "bitcoin-core/target-3"),
    ("final/h3-vs-halfHourFee", 3, "mempool.space/halfHourFee"),
]


def epoch(s: str) -> int:
    return int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.UTC).timestamp())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-12-18T07:00")
    ap.add_argument("--end", default="2026-12-21T07:00")
    ap.add_argument("--stage2", default="1,2,3", help="horizons whose final contestants use stage 2")
    ap.add_argument("--knobs", default='{"1": [4, 0.4, 0.01], "2": [8, 0.4, 0.01], "3": [8, 0.4, 0.01]}',
                    help="per horizon: [kappa0, eta, eps]; scale is the opponent's quote")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    knobs = {int(k): v for k, v in json.loads(a.knobs).items()}
    with_s2 = {int(k) for k in a.stage2.split(",") if k}
    start, end = epoch(a.start), epoch(a.end)

    dirty = subprocess.run(["git", "status", "--porcelain", "--", "live", "model_a", "core", "data"],
                           capture_output=True, text=True, cwd=LIVE.parent).stdout.strip()
    dirty = [ln for ln in dirty.splitlines() if not ln.endswith(("contestants.json", "frozen.json", "bids.sqlite"))]
    if dirty:
        raise SystemExit("uncommitted changes in the code that runs live; commit first:\n" + "\n".join(dirty))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=LIVE.parent).stdout.strip()

    from model_a.duel_live import LIVE_RECIPES
    finals = []
    for name, k, opponent in DUELS:
        k0, eta, eps = knobs[k]
        spec = {"name": name, "model": f"cdf_h{k}", "tag": "final"}
        if k in with_s2:
            spec["stage2"] = True
        spec["policy"] = {"type": "duel", "opponent": opponent, "kappa0": float(k0), "eta": float(eta), "eps": float(eps),
                          "clip": 3.0, "scale": "opp", "start": start}
        finals.append(spec)

    d = json.loads(SPECS.read_text())
    d["contestants"] = [c for c in d["contestants"] if not c["name"].startswith("final/")] + finals
    record = {"frozen_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "commit": commit,
              "race": {"start": a.start, "end": a.end, "start_epoch": start, "end_epoch": end},
              "live_recipes": LIVE_RECIPES, "contestants": finals,
              "verdict": f"uv run python -m experiments.standings --since {start} --until {end} --prefix final/"}
    print(json.dumps(record, indent=1))
    if a.dry_run:
        return
    for path, obj in ((SPECS, d), (FROZEN, record)):
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(obj, indent=1) + "\n")
        tmp.replace(path)


if __name__ == "__main__":
    main()
