"""Live fee benchmark collector (TECH_DESIGN sections 4.1, 4.2, 4.6).

    uv run python -m live.collector

For each new block N it stores the block, freezes a mempool snapshot and the
external quotes, asks every contestant for a bid, writes the bids with their
own timestamps, then scores whatever has matured. Bids are never backfilled:
blocks that arrive while the collector is down get their statistics filled in
(outcomes are facts) but no bids, and the outage is recorded in `gaps`.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
import traceback

from core.threshold import is_full, threshold
from live.adapters import MAX_HORIZON, REQUOTES, Inputs, current
from live.db import connect
from live.scorer import rebuild, score_matured, unscore_from
from live.sources import NoAnswer, Sources
from model_a import stage2

CONTEXT_BLOCKS = 20  # recent blocks kept on record: the averages and Model A's 12-block window
REQUOTE_AFTER = 60   # seconds after first seeing a block that the duel opponents are asked again
SERVER_TRIES = 8     # how many of mempool.space's servers to try for a complete, up-to-date projection (about 2 s each)
SERVER_TIME = 14     # seconds after which no further one is tried
STUCK_AFTER = 120    # seconds without a new block after which blockstream.info is asked whether there is one
RAW_WAIT = 0         # seconds to wait for mempool.space's own effective feerates on a fresh block before rebuilding
                     # them from the raw block for the models (until 14 Dec 2026 the models sat out instead, after
                     # waiting 45 s; their figures can take 25 minutes: docs/beat-mempool-core-log.md section 14).
                     # None of the 12 waits on 14 Dec, 10 to 160 s, ended with them in, so no wait (section 15).


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def store_block(con: sqlite3.Connection, src: Sources, block: dict, first_seen: float | None) -> None:
    stats = src.block_stats(block)
    height, weight = block["height"], block["weight"]
    con.execute(
        "insert or replace into blocks values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (height, block["id"], block.get("previousblockhash"), block["timestamp"], first_seen,
         block["tx_count"], weight, int(is_full(weight)),
         stats["fee_min"], stats["fee_p10"], stats["fee_p25"], stats["fee_p50"], stats["fee_p75"], stats["fee_p90"],
         threshold(height, weight, block["tx_count"], stats["fee_p10"]),
         stats["fee_source"], str(block["extras"].get("feeRange"))),
    )
    con.commit()


def refresh_recent(con: sqlite3.Connection, src: Sources, tip: int, lookback: int = 144) -> None:
    """Ask again for blocks that only had raw feerates when first stored.

    Effective figures usually appear within minutes of a block being mined.
    Bids are untouched; scores waiting on the block are computed once it improves.
    """
    stale = con.execute("select height, hash, first_seen from blocks where height > ? and height <= ? and fee_source = 'summary-raw'",
                        (tip - lookback, tip)).fetchall()
    for r in stale:
        store_block(con, src, src.block(r["hash"]), r["first_seen"])
        now = con.execute("select fee_source from blocks where height = ?", (r["height"],)).fetchone()
        if now is not None and now["fee_source"] != "summary-raw" and r["first_seen"]:
            log(f"  block {r['height']}: effective feerates arrived within {time.time() - r['first_seen']:.0f}s ({now['fee_source']})")


def rebuild_recent(con: sqlite3.Connection, src: Sources, tip: int) -> None:
    """Rebuild effective fee figures for recent blocks that mempool.space still serves raw.

    They go to `rebuilt_fees` and only ever feed the models (model_blocks). Scores keep waiting
    for mempool.space's own figures, which refresh_recent keeps asking for."""
    rows = con.execute(
        "select b.height, b.hash, b.weight, b.tx_count from blocks b left join rebuilt_fees r on r.hash = b.hash"
        " where b.height > ? and b.height <= ? and b.fee_source = 'summary-raw' and b.tx_count > 1 and r.hash is null",
        (tip - CONTEXT_BLOCKS, tip)).fetchall()
    for r in rows:
        try:
            st = src.rebuilt_stats({"id": r["hash"]})
        except Exception as e:  # the models then refuse the block, as they did before
            log(f"  block {r['height']}: could not rebuild effective feerates: {e!r}")
            continue
        con.execute("insert or replace into rebuilt_fees values (?,?,?,?,?,?,?,?,?,?)",
                    (r["hash"], r["height"], time.time(), st["fee_min"], st["fee_p10"], st["fee_p25"], st["fee_p50"],
                     st["fee_p75"], st["fee_p90"], threshold(r["height"], r["weight"], r["tx_count"], st["fee_p10"])))
        con.commit()
        log(f"  block {r['height']}: effective feerates rebuilt from the raw block, p10 {st['fee_p10']:.3f}")


def model_blocks(con: sqlite3.Connection, height: int) -> list[dict]:
    """Block rows up to `height` for the models, oldest first.

    A block mempool.space still serves raw carries its rebuilt figures instead, when there are any,
    with fee_source 'rebuilt'. The blocks table itself is never changed, so scores are unaffected."""
    rows = [dict(r) for r in reversed(con.execute(
        "select * from blocks where height <= ? and height > ? order by height desc",
        (height, height - CONTEXT_BLOCKS)).fetchall())]
    for b in rows:
        if b["fee_source"] == "summary-raw":
            r = con.execute("select * from rebuilt_fees where hash = ?", (b["hash"],)).fetchone()
            if r is not None:
                b.update({k: r[k] for k in ("fee_min", "fee_p10", "fee_p25", "fee_p50", "fee_p75", "fee_p90", "threshold")})
                b["fee_source"] = "rebuilt"
    return rows


def fill_block(con: sqlite3.Connection, src: Sources, height: int) -> None:
    """Record a block we did not see arrive. No first_seen, no bids."""
    if con.execute("select 1 from blocks where height = ?", (height,)).fetchone() is None:
        store_block(con, src, src.block(src.hash_at(height)), None)


def look(src: Sources, height: int, johoe: str | None) -> tuple[str | None, str]:
    """The projected blocks of the mempool.space server we talk to, and what is wrong with them: nothing (""), or it
    has not processed block `height` yet, or it holds only part of the queue."""
    try:
        behind = src.processed_height(tries=1) < height
        raw = src.mempool_blocks(tries=1)
    except Exception as e:
        return None, type(e.__cause__ or e).__name__
    if behind:
        return None, "behind"
    return raw, "" if stage2.complete(raw, johoe) else f"{stage2.share(raw, johoe):.0%} of the queue"


def projection(src: Sources, height: int, johoe: str | None) -> str | None:
    """mempool.space's projected blocks, from a server that has processed block `height` and holds the whole queue.

    Its servers do not always agree: some are a few seconds behind, and one that has just restarted holds only part
    of the queue (run log, section 22). So the one we talk to is checked, and if it fails, the next ones. We stay with
    the one that passes: the quotes fetched next come from it, so the opponents get a good server too. If none passes,
    the most complete up-to-date answer is returned, which stage 2 refuses if it misses much of the queue, or None if
    every server was behind."""
    best, at, passed_over, started = None, src.server, [], time.time()
    for i in range(SERVER_TRIES):
        if i:
            if time.time() - started > SERVER_TIME:
                break
            src.move_on()
        raw, problem = look(src, height, johoe)
        if not problem:
            best, at = raw, src.server
            break
        passed_over.append(f"{src.server}: {problem}")
        if raw is not None and (best is None or stage2.share(raw, johoe) > stage2.share(best, johoe)):
            best, at = raw, src.server
    src.server = at
    if passed_over:
        log(f"  mempool.space servers passed over in {time.time() - started:.0f}s: {', '.join(passed_over)}; now at {at}")
    return best


def stuck(src: Sources, height: int) -> bool:
    """Whether blockstream.info knows a later block than `height` and our mempool.space server, 5 seconds on, still
    does not: it has stopped following the chain, or we are cut off from it."""
    try:
        if src.esplora_height() <= height:
            return False
        time.sleep(5)
        return src.block(src.tip_hash())["height"] <= height
    except Exception:
        return False


def safe(fetch) -> str | None:
    try:
        return fetch()
    except Exception as e:  # a failed feed is recorded as an error bid, never fatal
        log(f"  feed failed: {e}")
        return None


def on_new_block(con: sqlite3.Connection, src: Sources, block: dict, first_seen: float) -> None:
    height, block_hash = block["height"], block["id"]

    prev = con.execute("select hash from blocks where height = ?", (height - 1,)).fetchone()
    if prev is not None and prev["hash"] != block.get("previousblockhash"):
        log(f"  reorganisation: block {height - 1} replaced")
        con.execute("insert into stale_blocks values (?,?,?)", (height - 1, prev["hash"], time.time()))
        con.execute("update bids set status = 'reorged' where tip_hash = ?", (prev["hash"],))
        con.execute("delete from blocks where height = ?", (height - 1,))
        con.commit()
        unscore_from(con, height - 1, MAX_HORIZON)
        fill_block(con, src, height - 1)

    store_block(con, src, block, first_seen)
    row = con.execute("select * from blocks where height = ?", (height,)).fetchone()
    # A fresh block's effective feerates can take a while to appear on mempool.space; the models need them.
    # Everyone waits together (the quotes below are fetched after), and never past the next block.
    # If they are still missing, the models get figures rebuilt from the raw block (rebuild_recent).
    waited = 0.0
    while row["fee_source"] == "summary-raw" and row["tx_count"] > 1 and waited < RAW_WAIT:
        time.sleep(5 if waited < 45 else 15)   # gentler on mempool.space once the usual delay has passed
        waited = time.time() - first_seen
        if src.tip_hash() != block_hash:
            break
        store_block(con, src, src.block(block_hash), first_seen)
        row = con.execute("select * from blocks where height = ?", (height,)).fetchone()
    if waited:
        log(f"  waited {waited:.0f}s for effective feerates: source now {row['fee_source']}")
    refresh_recent(con, src, height - 1)   # earlier blocks still on raw feerates: ask again before the models read them
    rebuild_recent(con, src, height)       # any still raw, the tip included: rebuild their figures for the models
    scored = score_matured(con)   # bids whose window ends with this block, so duel policies see them before bidding

    johoe_2h = safe(lambda: src.johoe_latest(rows=10_000))
    johoe_3 = None if johoe_2h is None else json.dumps(json.loads(johoe_2h)[-3:])
    snapshot = {"mempool": safe(src.mempool), "mempool_blocks": projection(src, height, johoe_3), "johoe": johoe_3}
    con.execute("insert or replace into snapshots values (?,?,?,?,?,?)",
                (height, block_hash, time.time(), snapshot["mempool"], snapshot["mempool_blocks"], snapshot["johoe"]))
    quotes = {"mempool_precise": safe(src.fees_precise), "mempool_recommended": safe(src.fees_recommended),
              "core": safe(src.core_estimates)}

    recent = con.execute("select height, threshold from blocks where height <= ? order by height desc limit ?",
                         (height, CONTEXT_BLOCKS)).fetchall()
    contiguous = [r for i, r in enumerate(recent) if r["height"] == height - i]
    inputs = Inputs(height, block_hash, [r["threshold"] for r in reversed(contiguous)], quotes, snapshot,
                    blocks=model_blocks(con, height),
                    johoe_2h=johoe_2h, first_seen=first_seen, con=con)

    adapters = current()
    for a in adapters:
        try:
            feerate, raw = a.bid(inputs)
            status = "on_time"
        except Exception as e:
            feerate, raw, status = None, repr(e), "error"
        con.execute(
            "insert or ignore into bids (tip_height, tip_hash, contestant, version, horizon_k, bid_feerate, bid_at, status, raw_response)"
            " values (?,?,?,?,?,?,?,?,?)",
            (height, block_hash, a.contestant, a.version, a.horizon_k, feerate, time.time(), status, raw))
    con.commit()

    # If the next block arrived while these bids were being made, they may have
    # seen information from after their own block. Mark them late.
    if src.tip_hash() not in (block_hash, block.get("previousblockhash")):     # the latter: a server that is behind
        con.execute("update bids set status = 'late' where tip_hash = ? and status = 'on_time'", (block_hash,))
        con.commit()
        log("  next block arrived during bidding; bids marked late")

    bid_delay = time.time() - first_seen
    refresh_recent(con, src, height)
    scored += score_matured(con)
    rebuilt = con.execute("select fee_p10 from rebuilt_fees where hash = ?", (block_hash,)).fetchone() \
        if row["fee_source"] == "summary-raw" else None
    log(f"block {height}: threshold {row['threshold']:.3f} sat/vB "
        f"({'full' if row['is_full'] else 'not full'}, p10 {row['fee_p10']:.3f}, source {row['fee_source']}"
        f"{f', rebuilt p10 {rebuilt[0]:.3f} for the models' if rebuilt else ''}), "
        f"{len(adapters)} bids logged {bid_delay:.1f}s after first seen, {scored} bids scored")


def requote(con: sqlite3.Connection, src: Sources, height: int, block_hash: str) -> None:
    """Ask mempool.space and Core again about a minute after the block, before the next one arrives.

    Stored as bids of their own ("...@60s") with the time they were made. If the next block turns up
    while asking, they are marked late and never scored, like any other late bid."""
    quotes = {"mempool_precise": safe(src.fees_precise), "mempool_recommended": safe(src.fees_recommended),
              "core": safe(src.core_estimates)}
    x = Inputs(height, block_hash, [], quotes, {})
    now = time.time()
    for a in REQUOTES:
        try:
            feerate, raw = a.bid(x)
            status = "on_time"
        except Exception as e:
            feerate, raw, status = None, repr(e), "error"
        con.execute(
            "insert or ignore into bids (tip_height, tip_hash, contestant, version, horizon_k, bid_feerate, bid_at, status, raw_response)"
            " values (?,?,?,?,?,?,?,?,?)",
            (height, block_hash, a.contestant, a.version, a.horizon_k, feerate, now, status, raw))
    con.commit()
    if src.tip_hash() != block_hash:
        con.execute("update bids set status = 'late' where tip_hash = ? and contestant like '%@60s' and status = 'on_time'",
                    (block_hash,))
        con.commit()


def record_interrupted(con: sqlite3.Connection) -> None:
    """A block seen live but left without bids means the collector stopped mid-block. Record it as a gap."""
    rows = con.execute("""
        select b.height from blocks b
        where b.first_seen is not null
          and not exists (select 1 from bids where tip_hash = b.hash)
          and not exists (select 1 from gaps g where g.last_height < b.height and g.new_height >= b.height)
    """).fetchall()
    for r in rows:
        con.execute("insert into gaps values (?,?,?)", (time.time(), r["height"] - 1, r["height"]))
        log(f"block {r['height']} was seen but the collector stopped before bidding; recorded as a gap")
    con.commit()


def run(poll: float, max_blocks: int | None) -> None:
    con, src = connect(), Sources()
    rebuild(con)   # thresholds and scores always follow the current rule
    record_interrupted(con)
    last = con.execute("select height, hash from blocks order by height desc limit 1").fetchone()
    tip = src.block(src.tip_hash())
    for _ in src.servers:
        if last is None or tip["height"] >= last["height"]:
            break
        src.move_on()     # this server is behind the blocks we already have
        tip = src.block(src.tip_hash())

    if last is not None and tip["height"] > last["height"]:
        con.execute("insert into gaps values (?,?,?)", (time.time(), last["height"], tip["height"]))
        con.commit()
        log(f"collector was down for blocks {last['height'] + 1}-{tip['height']}; recorded as a gap")
        for h in range(last["height"] + 1, min(last["height"] + MAX_HORIZON, tip["height"]) + 1):
            fill_block(con, src, h)   # lets bids made before the outage be scored
    for h in range(tip["height"] - CONTEXT_BLOCKS + 1, tip["height"] + 1):
        fill_block(con, src, h)
    score_matured(con)
    last_hash, last_height = tip["id"], tip["height"]
    log(f"watching from block {last_height}; first bids come with the next block")

    seen_blocks = 0
    requote_due: tuple[float, int, str] | None = None
    asked_others = time.time()
    while max_blocks is None or seen_blocks < max_blocks:
        time.sleep(poll)
        try:
            tip_hash = src.tip_hash()
            if tip_hash == last_hash:
                if requote_due is not None and time.time() >= requote_due[0]:
                    _, h, bh = requote_due
                    requote_due = None
                    requote(con, src, h, bh)
                elif time.time() - asked_others > STUCK_AFTER:
                    if stuck(src, last_height):
                        log(f"  mempool.space's server {src.server} has missed a block; moving on")
                        src.move_on()
                    else:
                        asked_others = time.time()
                continue
            first_seen = time.time()
            block = src.block(tip_hash)
            if block["height"] < last_height:     # we have moved on to a server that is behind
                src.move_on()
                continue
            requote_due, asked_others = None, first_seen
            for h in range(last_height + 1, block["height"]):   # more than one block since the last poll
                fill_block(con, src, h)
            on_new_block(con, src, block, first_seen)
            last_hash, last_height = block["id"], block["height"]
            requote_due = (first_seen + REQUOTE_AFTER, block["height"], block["id"])
            seen_blocks += 1
        except NoAnswer as e:
            log(f"no answer, will retry: {e}")
        except Exception:
            log("error, will retry:\n" + traceback.format_exc())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--poll", type=float, default=10, help="seconds between tip checks")
    ap.add_argument("--max-blocks", type=int, default=None, help="stop after this many new blocks (for testing)")
    args = ap.parse_args()
    run(args.poll, args.max_blocks)
