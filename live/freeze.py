"""Freeze the duel contestants for the verdict race (docs/beat-mempool-core-log.md).

Adds one `final/...` contestant per duel to live/contestants.json: a copy of the chosen team's running
contestant (same model, same steps, same knob), with `start` at the race's first moment, so its controller
counts only blocks bid from then on, and so does the verdict (experiments/standings.py --since). Writes
live/frozen.json: the git commit everything runs from, the race window, the live recipes and the final
contestants, so the verdict can be checked against what was frozen. Run it shortly before the start;
nothing under live/ or model_a/ changes after.

    uv run python -m live.freeze --team duel4                      # or one team per horizon: 1=duel4,2=duel4,3=duel3
        [--start 2026-12-18T07:00] [--end 2026-12-21T07:00]
        [--knobs '{"1": [4, 0.4, 0.01], "2": [8, 0.4, 0.01], "3": [8, 0.4, 0.01]}']      # instead of the team's own
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import subprocess
from pathlib import Path

LIVE = Path(__file__).resolve().parent
SPECS = LIVE / "contestants.json"
FROZEN = LIVE / "frozen.json"

DUELS = [("h1-vs-fastestFee", 1), ("h1-vs-fastestFee-integer", 1), ("h2-vs-core2", 2), ("h3-vs-core3", 3),
         ("h3-vs-halfHourFee", 3)]      # (name after the team's prefix, horizon)


def epoch(s: str) -> int:
    return int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.UTC).timestamp())


def teams_of(arg: str) -> dict[int, str]:
    """"duel3", or one team per horizon as "1=duel3,2=duel3,3=duel2"."""
    if "=" not in arg:
        return {k: arg for k in (1, 2, 3)}
    return {int(k): team for k, team in (part.split("=") for part in arg.split(","))}


def finals_from(running: list[dict], teams: dict[int, str], start: int, end: int,
                knobs: dict[int, list] | None = None) -> list[dict]:
    """The verdict's five contestants: copies of the chosen teams' running ones, racing from `start` (to `end`, for a
    policy that plans for it)."""
    by_name = {c["name"]: c for c in running}
    out = []
    for duel, k in DUELS:
        spec = copy.deepcopy(by_name[f"{teams[k]}/{duel}"])
        spec["name"], spec["tag"], spec["policy"]["start"] = f"final/{duel}", "final", start
        if "end" in spec["policy"]:
            spec["policy"]["end"] = end
        if knobs:
            spec["policy"].update(zip(("kappa0", "eta", "eps"), map(float, knobs[k])))
        out.append(spec)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-12-18T07:00")
    ap.add_argument("--end", default="2026-12-21T07:00")
    ap.add_argument("--team", required=True, help="duel, duel2, duel3 or duel4, or one per horizon: 1=duel4,2=duel4,3=duel3")
    ap.add_argument("--knobs", help="JSON, per horizon [kappa0, eta, eps], instead of the running team's (duel policies only)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    knobs = {int(k): v for k, v in json.loads(a.knobs).items()} if a.knobs else None
    start, end = epoch(a.start), epoch(a.end)

    dirty = subprocess.run(["git", "status", "--porcelain", "--", "live", "model_a", "core", "data"],
                           capture_output=True, text=True, cwd=LIVE.parent).stdout.strip()
    dirty = [ln for ln in dirty.splitlines() if not ln.endswith(("contestants.json", "frozen.json", "bids.sqlite"))]
    if dirty:
        raise SystemExit("uncommitted changes in the code that runs live; commit first:\n" + "\n".join(dirty))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=LIVE.parent).stdout.strip()

    from model_a.duel_live import LIVE_RECIPES
    d = json.loads(SPECS.read_text())
    finals = finals_from(d["contestants"], teams_of(a.team), start, end, knobs)
    d["contestants"] = [c for c in d["contestants"] if not c["name"].startswith("final/")] + finals
    record = {"frozen_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "commit": commit,
              "race": {"start": a.start, "end": a.end, "start_epoch": start, "end_epoch": end},
              "team": a.team, "live_recipes": LIVE_RECIPES, "contestants": finals,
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
