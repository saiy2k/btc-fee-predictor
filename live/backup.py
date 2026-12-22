"""Back up the bid record and the recorded quotes to Google Cloud Storage, keeping the newest KEEP daily copies.

    uv run python -m live.backup

Run once a day by launchd (live/launchd.sh). Only live/bids.sqlite and live/quotes.sqlite are backed up: models, tables and
raw data can be fetched or trained again, these records cannot. A copy is taken with sqlite's backup API (safe while the collector writes),
checked, compressed with xz and uploaded as bids/bids_<UTC date>.sqlite.xz (or quotes/quotes_...); a second run on the same day replaces that
day's copy. Older copies are deleted only after an upload succeeds, so a long time off never empties the bucket.

To restore, with the collector stopped:

    gcloud storage cp gs://<bucket>/bids/bids_<date>.sqlite.xz /tmp/ && xz -dc /tmp/bids_<date>.sqlite.xz > live/bids.sqlite
"""

from __future__ import annotations

import lzma
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DBS = [ROOT / "live" / "bids.sqlite", ROOT / "live" / "quotes.sqlite"]
BUCKET = os.environ.get("BACKUP_BUCKET", "gs://bitcoin-fee-predictor-backups")
KEEP = 7


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), msg, flush=True)


def snapshot(src: Path, dst: Path) -> None:
    """A consistent copy of src at dst, checked; raises if the copy is damaged."""
    with sqlite3.connect(f"file:{src}?mode=ro", uri=True) as s, sqlite3.connect(dst) as d:
        s.backup(d)
        ok = d.execute("pragma quick_check").fetchone()[0]
    if ok != "ok":
        raise RuntimeError(f"copy of {src} failed its check: {ok}")


def compress(src: Path, dst: Path) -> None:
    with open(src, "rb") as f, lzma.open(dst, "wb", preset=6) as g:
        shutil.copyfileobj(f, g, 1 << 20)


def to_delete(names: list[str], keep: int = KEEP, stem: str = "bids") -> list[str]:
    """All but the newest `keep` copies; the date in each name sorts them."""
    ours = sorted(n for n in names if n.rsplit("/", 1)[-1].startswith(f"{stem}_") and n.endswith(".sqlite.xz"))
    return ours[:-keep] if keep else ours


def gcloud(*args: str) -> str:
    exe = shutil.which("gcloud") or str(Path.home() / "google-cloud-sdk" / "bin" / "gcloud")
    return subprocess.run([exe, "storage", *args], check=True, capture_output=True, text=True).stdout


def back_up(db: Path) -> None:
    t0, stem = time.time(), db.stem
    name = f"{BUCKET}/{stem}/{stem}_{time.strftime('%Y-%m-%d', time.gmtime())}.sqlite.xz"
    with tempfile.TemporaryDirectory() as tmp:
        copy, packed = Path(tmp) / db.name, Path(tmp) / f"{db.name}.xz"
        snapshot(db, copy)
        compress(copy, packed)
        gcloud("cp", str(packed), name)
        size = packed.stat().st_size
    old = to_delete(gcloud("ls", f"{BUCKET}/{stem}/").split(), stem=stem)
    if old:
        gcloud("rm", *old)
    log(f"backed up {db.name} to {name} ({size / 1e6:.1f} MB) in {time.time() - t0:.0f}s; deleted {len(old)} older")


def main() -> None:
    for db in DBS:
        if db.exists():
            back_up(db)


if __name__ == "__main__":
    main()
