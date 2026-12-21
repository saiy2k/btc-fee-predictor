"""The daily backup of the bid record (live/backup.py)."""

import lzma
import sqlite3

from live.backup import compress, snapshot, to_delete


def test_snapshot_copies_committed_rows_while_a_writer_is_open(tmp_path):
    src, dst = tmp_path / "bids.sqlite", tmp_path / "copy.sqlite"
    w = sqlite3.connect(src)
    w.execute("pragma journal_mode=wal")
    w.execute("create table bids (block int, fee real)")
    w.executemany("insert into bids values (?, ?)", [(980_000 + i, 1.5) for i in range(100)])
    w.commit()
    w.execute("insert into bids values (1, 1.0)")          # not committed: not in the copy
    snapshot(src, dst)
    assert sqlite3.connect(dst).execute("select count(*) from bids").fetchone()[0] == 100
    w.close()


def test_compress_round_trips(tmp_path):
    src, dst = tmp_path / "a", tmp_path / "a.xz"
    src.write_bytes(b"bids" * 10_000)
    compress(src, dst)
    assert lzma.decompress(dst.read_bytes()) == src.read_bytes()


def test_only_the_newest_copies_are_kept():
    names = [f"gs://b/bids/bids_2026-12-{d:02d}.sqlite.xz" for d in range(10, 20)] + ["gs://b/bids/notes.txt"]
    gone = to_delete(names, keep=7)
    assert gone == [f"gs://b/bids/bids_2026-12-{d:02d}.sqlite.xz" for d in (10, 11, 12)]


def test_nothing_is_deleted_while_there_are_few_copies():
    assert to_delete(["gs://b/bids/bids_2026-12-21.sqlite.xz"], keep=7) == []
