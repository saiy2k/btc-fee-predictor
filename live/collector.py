"""Live fee benchmark collector (TECH_DESIGN sections 4.1, 4.2, 4.6).

    uv run python -m live.collector

For each new block N it stores the block, freezes a mempool snapshot and the
external quotes, asks every contestant for a bid, writes the bids with their
own timestamps, then scores whatever has matured. Bids are never backfilled:
blocks that arrive while the collector is down get their statistics filled in
(outcomes are facts) but no bids, and the outage is recorded in `gaps`.

Everything a bid needs is fetched side by side, in threads (live/sources.py); only this module's main thread
touches the database.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
import traceback
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from core.threshold import is_full, threshold
from live.adapters import MAX_HORIZON, REQUOTES, Inputs, current
from live.db import connect
from live.scorer import rebuild, score_matured, unscore_from
from live.sources import DOUBTFUL, GOOD, NoAnswer, Sources
from model_a import stage2

CONTEXT_BLOCKS = 20  # recent blocks kept on record: the averages and Model A's 12-block window
JOHOE_AFTER = 4      # seconds after first seeing a block that johoe's feed is fetched: a row appears 2 to 3 s after its time
QUOTE_AFTER = 10     # ... that the opponents' quotes and the queue are: about when the collector got to them on 14 and
                     # 15 December, fetching one thing after the other. Core's public quote is cached for a minute, so
                     # asking sooner would catch an old one more often (run log, section 24).
CORE_BY = 30         # ... that we wait no longer for Core's, should its site be down
REQUOTE_AFTER = 60   # ... that the duel opponents are asked again
EVERYONE_EVERY = 35  # seconds between polls that go to all of mempool.space's servers; the others go to the best one
LOOK_TIME = 14       # seconds to find a server with a complete, up-to-date queue
REFRESH_EVERY = 120  # seconds between asking again for blocks mempool.space still serves with raw feerates
SUMMARY_AFTER = 1800 # seconds after which such a block's summary (up to half a megabyte) is asked for again as well


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --- blocks -------------------------------------------------------------------------------------------------------
def on_record(con: sqlite3.Connection, up_to: int) -> set[str]:
    """Hashes of the blocks we have up to height `up_to`, and of those that lost the race to one of them."""
    return {r[0] for r in con.execute("select hash from blocks where height <= ? union select hash from stale_blocks", (up_to,))}


def save_rebuilt(con: sqlite3.Connection, block: dict, fees: dict) -> None:
    """Fee figures rebuilt from the raw block only ever feed the models (model_blocks). Scores keep waiting for
    mempool.space's own."""
    con.execute("insert or replace into rebuilt_fees values (?,?,?,?,?,?,?,?,?,?)",
                (block["id"], block["height"], time.time(), fees["fee_min"], fees["fee_p10"], fees["fee_p25"], fees["fee_p50"],
                 fees["fee_p75"], fees["fee_p90"], threshold(block["height"], block["weight"], block["tx_count"], fees["fee_p10"])))
    con.commit()
    log(f"  block {block['height']}: effective feerates rebuilt from the raw block, p10 {fees['fee_p10']:.3f}")


def save_block(con: sqlite3.Connection, block: dict, fees: dict, first_seen: float | None) -> None:
    height, weight, tx_count = block["height"], block["weight"], block["tx_count"]
    con.execute(
        "insert or replace into blocks values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (height, block["id"], block.get("previousblockhash"), block["timestamp"], first_seen, tx_count, weight, int(is_full(weight)),
         fees["fee_min"], fees["fee_p10"], fees["fee_p25"], fees["fee_p50"], fees["fee_p75"], fees["fee_p90"],
         threshold(height, weight, tx_count, fees["fee_p10"]), fees["fee_source"], str(fees["fee_range"])),
    )
    con.commit()
    if "rebuilt" in fees:
        save_rebuilt(con, block, fees["rebuilt"])
    elif "rebuild_error" in fees:
        log(f"  block {height}: could not rebuild effective feerates: {fees['rebuild_error']}")


def fill_block(con: sqlite3.Connection, src: Sources, height: int) -> None:
    """Record a block we did not see arrive. No first_seen, no bids."""
    if con.execute("select 1 from blocks where height = ?", (height,)).fetchone() is None:
        block = src.block(src.hash_at(height))
        save_block(con, block, src.fees(block), None)


def raw_blocks(con: sqlite3.Connection, tip: int, lookback: int) -> list[dict]:
    """Blocks on record for which mempool.space only had raw feerates, named as it names their facts."""
    return [{"id": r["hash"], "height": r["height"], "previousblockhash": r["prev_hash"], "timestamp": r["timestamp"],
             "tx_count": r["tx_count"], "weight": r["weight"], "first_seen": r["first_seen"]}
            for r in con.execute("select * from blocks where height > ? and height <= ? and fee_source = 'summary-raw'", (tip - lookback, tip))]


def better_fees(src: Sources, blocks: list[dict]) -> list[tuple[dict, dict]]:
    """mempool.space's effective figures for raw_blocks, for those that have them by now: usually within half an hour."""
    out = []
    for b in blocks:
        try:
            old = time.time() - (b["first_seen"] or b["timestamp"]) > SUMMARY_AFTER
            fees = src.fees(b) if old else src.quick_fees(b)
        except Exception:
            continue                   # next time
        if fees is not None and fees["fee_source"] != "summary-raw":
            out.append((b, fees))
    return out


def save_better(con: sqlite3.Connection, found: list[tuple[dict, dict]]) -> None:
    """Bids are untouched; scores waiting on these blocks are computed now."""
    for b, fees in found:
        if con.execute("select 1 from blocks where hash = ? and fee_source = 'summary-raw'", (b["id"],)).fetchone() is None:
            continue                   # replaced in a reorganisation meanwhile
        save_block(con, b, fees, b["first_seen"])
        if b["first_seen"]:
            log(f"  block {b['height']}: effective feerates arrived within {time.time() - b['first_seen']:.0f}s ({fees['fee_source']})")
    score_matured(con)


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


# --- quotes and bids ----------------------------------------------------------------------------------------------
def safe(fetch: Callable) -> Any:
    try:
        return fetch()
    except Exception as e:  # a failed feed is recorded as an error bid, never fatal
        log(f"  feed failed: {e or type(e).__name__}")
        return None


def best_look(src: Sources, height: int, johoe: Callable[[], str | None]) -> dict:
    """The queue and the fee quotes (sources.look) from the first mempool.space server that has worked block `height`
    in and holds the whole queue, as `johoe`, the newest rows of johoe's feed, has it.

    The servers do not always agree: some are a few seconds behind, and one that has just restarted holds only part
    of the queue (run log, section 22). The opponents' quotes come from the same answer, so they get a good server
    too. If none passes: the most complete one that is up to date, whose queue stage 2 refuses if it misses much, or
    else one that is behind, for its quotes only."""
    def judged(server: str) -> dict:
        look = src.look(server, height) | {"at": time.time(), "share": None, "problem": ""}
        if look["processed"] < height:
            look |= {"mempool_blocks": None, "problem": "behind"}
        elif not stage2.complete(look["mempool_blocks"], johoe()):
            look["share"] = stage2.share(look["mempool_blocks"], johoe())
            look["problem"] = f"{look['share']:.0%} of the queue"
        src.rate(server, DOUBTFUL if look["problem"] else GOOD)
        return look

    seen: list[dict] = []
    for _ in range(2):
        for _, look in src.each(judged, patience=LOOK_TIME, first=3):
            seen.append(look)
            if not look["problem"]:
                break
        if seen:
            break
    if not seen:
        log("  no mempool.space server answered: no queue and no quotes")
        return {"server": None, "processed": height, "at": time.time(), "mempool": None, "mempool_blocks": None,
                "mempool_precise": None, "mempool_recommended": None}
    best = max(seen, key=lambda x: (not x["problem"], x["mempool_blocks"] is not None, x["share"] or 0))
    if len(seen) > 1 or best["problem"]:
        log(f"  mempool.space's servers: {', '.join(f'{x['server']} {x['problem'] or 'good'}' for x in seen)}; we use {best['server']}")
    return best


def make_bids(con: sqlite3.Connection, adapters: list, x: Inputs) -> None:
    for a in adapters:
        try:
            feerate, raw = a.bid(x)
            status = "on_time"
        except Exception as e:
            feerate, raw, status = None, repr(e), "error"
        con.execute(
            "insert or ignore into bids (tip_height, tip_hash, contestant, version, horizon_k, bid_feerate, bid_at, status, raw_response)"
            " values (?,?,?,?,?,?,?,?,?)",
            (x.tip_height, x.tip_hash, a.contestant, a.version, a.horizon_k, feerate, time.time(), status, raw))
    con.commit()


def next_block_is_out(con: sqlite3.Connection, src: Sources, look: dict, height: int) -> bool:
    """Whether the block after `height` arrived before the bids were in: then they may have seen information from
    after their own block. While no server answers we cannot tell, so we keep asking."""
    while not (tips := src.tips()):
        log("  no answer from mempool.space; waiting to learn whether the next block has come")
        time.sleep(5)
    return look["processed"] > height or bool(tips - on_record(con, height))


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

    # Side by side, so that on a bad line one slow feed does not hold up the others.
    took: dict[str, float] = {}

    def start(name: str, call: Callable, after: float = 0) -> Future:
        def timed():
            time.sleep(max(0, first_seen + after - time.time()))
            try:
                return call()
            finally:
                took[name] = time.time() - first_seen
        return src.pool.submit(timed)

    def johoe_feed() -> tuple[str, str]:
        """The last two hours, and the newest three rows on their own."""
        text = src.johoe_latest(rows=10_000)
        return text, json.dumps(json.loads(text)[-3:])

    fees = start("fees", lambda: src.fees(block, rebuild=True))
    # Earlier blocks still on raw feerates whose rebuild failed at the time: the models refuse a window with such a block.
    missing = [b for b in raw_blocks(con, height - 1, CONTEXT_BLOCKS - 1) if b["tx_count"] > 1 and con.execute(
        "select 1 from rebuilt_fees where hash = ?", (b["id"],)).fetchone() is None]
    again = [(b, start("rebuild", lambda b=b: src.rebuilt_fees(b["id"]))) for b in missing]
    johoe = start("johoe", lambda: safe(johoe_feed) or (None, None), JOHOE_AFTER)
    core = start("core", lambda: safe(lambda: src.core_estimates(height)), QUOTE_AFTER)
    look = start("queue", lambda: best_look(src, height, lambda: johoe.result()[1]), QUOTE_AFTER).result()

    save_block(con, block, fees.result(), first_seen)
    for b, f in again:
        if f.exception() is None:
            save_rebuilt(con, b, f.result())
        else:
            log(f"  block {b['height']}: could not rebuild effective feerates: {f.exception()!r}")
    scored = score_matured(con)   # bids whose window ends with this block, so duel policies see them before bidding

    snapshot = {"mempool": look["mempool"], "mempool_blocks": look["mempool_blocks"], "johoe": johoe.result()[1]}
    con.execute("insert or replace into snapshots values (?,?,?,?,?,?)",
                (height, block_hash, look["at"], snapshot["mempool"], snapshot["mempool_blocks"], snapshot["johoe"]))
    recent = con.execute("select height, threshold from blocks where height <= ? order by height desc limit ?",
                         (height, CONTEXT_BLOCKS)).fetchall()
    contiguous = [r for i, r in enumerate(recent) if r["height"] == height - i]
    core_quote = safe(lambda: core.result(timeout=max(0, first_seen + CORE_BY - time.time())))
    adapters = current()
    make_bids(con, adapters, Inputs(
        height, block_hash, [r["threshold"] for r in reversed(contiguous)],
        {"mempool_precise": look["mempool_precise"], "mempool_recommended": look["mempool_recommended"], "core": core_quote},
        snapshot, blocks=model_blocks(con, height), johoe_2h=johoe.result()[0], first_seen=first_seen, con=con))
    bid_delay = time.time() - first_seen

    src.pool.submit(src.find_servers)     # in case the line or their addresses have changed
    if next_block_is_out(con, src, look, height):
        con.execute("update bids set status = 'late' where tip_hash = ? and status = 'on_time'", (block_hash,))
        con.commit()
        log("  next block arrived during bidding; bids marked late")

    row = con.execute("select b.*, r.fee_p10 as rebuilt from blocks b left join rebuilt_fees r on r.hash = b.hash"
                      " where b.height = ?", (height,)).fetchone()
    log(f"block {height}: threshold {row['threshold']:.3f} sat/vB "
        f"({'full' if row['is_full'] else 'not full'}, p10 {row['fee_p10']:.3f}, source {row['fee_source']}"
        f"{f', rebuilt p10 {row['rebuilt']:.3f} for the models' if row['rebuilt'] is not None else ''}), "
        f"{len(adapters)} bids logged {bid_delay:.1f}s after first seen "
        f"({', '.join(f'{k} {v:.1f}' for k, v in list(took.items()))}), {scored} bids scored")


def requote(con: sqlite3.Connection, src: Sources, height: int, block_hash: str) -> None:
    """Ask mempool.space and Core again about a minute after the block, before the next one arrives.

    Stored as bids of their own ("...@60s") with the time they were made. If the next block turns up
    while asking, they are marked late and never scored, like any other late bid."""
    johoe = con.execute("select johoe from snapshots where tip_height = ?", (height,)).fetchone()["johoe"]
    core = src.pool.submit(safe, lambda: src.core_estimates(height))
    look = best_look(src, height, lambda: johoe)
    make_bids(con, REQUOTES, Inputs(height, block_hash, [], {"mempool_precise": look["mempool_precise"],
                                                             "mempool_recommended": look["mempool_recommended"], "core": core.result()}, {}))
    if next_block_is_out(con, src, look, height):
        con.execute("update bids set status = 'late' where tip_hash = ? and contestant like '%@60s' and status = 'on_time'",
                    (block_hash,))
        con.commit()


# --- the loop -----------------------------------------------------------------------------------------------------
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


def catch_up(con: sqlite3.Connection, src: Sources) -> int:
    """Fill in the blocks that came while the collector was down. Returns the newest height."""
    record_interrupted(con)
    last = con.execute("select max(height) as height from blocks").fetchone()["height"]
    for _ in range(3):
        if tips := src.tips():
            break
        time.sleep(10)     # by then the servers are asked at their other addresses
    else:
        raise NoAnswer("no mempool.space server answers")     # live/keepalive.sh starts us again
    tip = max(src.block(h)["height"] for h in tips)
    if last is not None and tip > last:
        con.execute("insert into gaps values (?,?,?)", (time.time(), last, tip))
        con.commit()
        log(f"collector was down for blocks {last + 1}-{tip}; recorded as a gap")
        for h in range(last + 1, min(last + MAX_HORIZON, tip) + 1):
            fill_block(con, src, h)   # lets bids made before the outage be scored
    for h in range(tip - CONTEXT_BLOCKS + 1, tip + 1):
        fill_block(con, src, h)
    score_matured(con)
    return max(tip, last or 0)


def run(poll: float, max_blocks: int | None) -> None:
    con, src = connect(), Sources()
    rebuild(con)   # thresholds and scores always follow the current rule
    last_height = catch_up(con, src)
    log(f"watching from block {last_height}; first bids come with the next block")

    seen_blocks, asked_everyone, refresh_due = 0, 0.0, 0.0
    requote_due: tuple[float, int, str] | None = None
    better: Future | None = None
    while max_blocks is None or seen_blocks < max_blocks:
        time.sleep(poll)
        try:
            everyone = time.time() - asked_everyone > EVERYONE_EVERY
            if everyone:
                asked_everyone = time.time()
            tip_hash = src.new_tip(on_record(con, last_height), everyone)
            if better is not None and better.done():
                found, better = better.result(), None
                save_better(con, found)
            if tip_hash is None:
                if requote_due is not None and time.time() >= requote_due[0]:
                    _, h, bh = requote_due
                    requote_due = None
                    requote(con, src, h, bh)
                elif better is None and time.time() >= refresh_due:
                    refresh_due = time.time() + REFRESH_EVERY
                    better = src.pool.submit(better_fees, src, raw_blocks(con, last_height, 144))
                continue
            first_seen = time.time()
            block = src.block(tip_hash)
            if block["height"] <= last_height:     # a block that lost the race to one we have, or one from a server far behind
                con.execute("insert into stale_blocks values (?,?,?)", (block["height"], tip_hash, time.time()))
                con.commit()
                continue
            requote_due = None
            for h in range(last_height + 1, block["height"]):   # more than one block since the last poll
                fill_block(con, src, h)
            on_new_block(con, src, block, first_seen)
            last_height = block["height"]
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
