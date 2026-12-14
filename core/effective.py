"""Effective feerates of a mined block's transactions, rebuilt from public data.

mempool.space publishes each mined transaction's effective feerate: the rate of the package
it was mined in, so a cheap parent pulled in by a generous child counts at the package's rate.
On a fresh block its backend sometimes takes many minutes to work these out (block 980,134:
25 minutes), and until then it serves raw feerates, which understate the cheapest seat. The
model refuses such a tip, so the duel contestants sat out about one block in eight.

This rebuilds the effective rates at bid time from:
- the block summary: every transaction's fee and vsize, in block order;
- the raw block: which earlier transaction in the same block each input spends.

Packages are chosen the way a block template is built (mempool.space runs the same
greedy over the block's own transactions): repeatedly take the transaction whose
not-yet-taken in-block ancestors have the highest combined feerate (its ancestor score).
All of them get that rate, capped by the rate of any package one of them depends on.
"""

from __future__ import annotations

import hashlib
import heapq


def _varint(b: bytes, p: int) -> tuple[int, int]:
    x = b[p]
    if x < 0xFD:
        return x, p + 1
    if x == 0xFD:
        return int.from_bytes(b[p + 1:p + 3], "little"), p + 3
    if x == 0xFE:
        return int.from_bytes(b[p + 1:p + 5], "little"), p + 5
    return int.from_bytes(b[p + 1:p + 9], "little"), p + 9


def parse_block(raw: bytes) -> list[tuple[str, list[str], int]]:
    """(txid, the txids its inputs spend, weight) for every transaction, in block order."""
    p = 80                                     # header
    n, p = _varint(raw, p)
    out = []
    for _ in range(n):
        start = p
        p += 4                                 # version
        segwit = raw[p] == 0 and raw[p + 1] == 1
        if segwit:
            p += 2                             # marker and flag
        io_start = p
        n_in, p = _varint(raw, p)
        prevs = []
        for _ in range(n_in):
            prevs.append(raw[p:p + 32][::-1].hex())
            p += 36                            # previous txid and output index
            script_len, p = _varint(raw, p)
            p += script_len + 4                # script and sequence
        n_out, p = _varint(raw, p)
        for _ in range(n_out):
            p += 8                             # value
            script_len, p = _varint(raw, p)
            p += script_len
        io_end = p
        if segwit:
            for _ in range(n_in):
                items, p = _varint(raw, p)
                for _ in range(items):
                    item_len, p = _varint(raw, p)
                    p += item_len
        locktime = raw[p:p + 4]
        p += 4
        legacy = raw[start:start + 4] + raw[io_start:io_end] + locktime
        txid = hashlib.sha256(hashlib.sha256(legacy).digest()).digest()[::-1].hex()
        out.append((txid, prevs, 3 * len(legacy) + (p - start)))
    if p != len(raw):
        raise ValueError(f"raw block parsed to byte {p} of {len(raw)}")
    return out


def effective_rates(fees: list[float], vsizes: list[float], parents: list[list[int]]) -> list[float]:
    """Each transaction's effective feerate, given in-block parent indices (parents come first).

    Index 0 is the coinbase and keeps rate 0, as in mempool.space's summaries."""
    n = len(fees)
    children: list[list[int]] = [[] for _ in range(n)]
    for i, ps in enumerate(parents):
        for j in ps:
            children[j].append(i)
    rate = [0.0] * n
    for i in range(1, n):
        if not parents[i] and not children[i]:
            rate[i] = fees[i] / vsizes[i]      # most transactions stand alone
    # The rest form clusters of related transactions; run the greedy on each.
    seen = [False] * n
    for root in range(1, n):
        if seen[root] or (not parents[root] and not children[root]):
            continue
        cluster, stack = [], [root]
        seen[root] = True
        while stack:
            i = stack.pop()
            cluster.append(i)
            for j in parents[i] + children[i]:
                if not seen[j]:
                    seen[j] = True
                    stack.append(j)
        _cluster_rates(sorted(cluster), fees, vsizes, parents, children, rate)
    return rate


def _cluster_rates(cluster: list[int], fees, vsizes, parents, children, rate: list[float]) -> None:
    # Ancestor sets inside the block; in block order every parent precedes its child.
    anc: dict[int, set[int]] = {}
    for i in cluster:
        a: set[int] = set()
        for j in parents[i]:
            a |= anc[j]
            a.add(j)
        anc[i] = a
    a_fee = {i: fees[i] + sum(fees[j] for j in anc[i]) for i in cluster}
    a_vsize = {i: vsizes[i] + sum(vsizes[j] for j in anc[i]) for i in cluster}
    dep = {i: float("inf") for i in cluster}  # lowest rate among packages it already depends on
    used: set[int] = set()
    version = {i: 0 for i in cluster}
    heap = [(-a_fee[i] / a_vsize[i], i, 0) for i in cluster]
    heapq.heapify(heap)
    while heap:
        neg, i, v = heapq.heappop(heap)
        if i in used or v != version[i]:
            continue
        score = -neg
        pkg = [j for j in anc[i] if j not in used] + [i]
        r = min(dep[i], score)
        for j in pkg:
            used.add(j)
            rate[j] = r
        # Descendants lose these ancestors from their packages and now depend on a package at rate r.
        touched: set[int] = set()
        for j in pkg:
            stack = list(children[j])
            while stack:
                d = stack.pop()
                if d in used or d in touched:
                    continue
                touched.add(d)
                stack.extend(children[d])
        for d in touched:
            gone = [j for j in pkg if j in anc[d]]
            if not gone:
                continue
            for j in gone:
                anc[d].discard(j)
                a_fee[d] -= fees[j]
                a_vsize[d] -= vsizes[j]
            dep[d] = min(dep[d], r)
            version[d] += 1
            heapq.heappush(heap, (-a_fee[d] / a_vsize[d], d, version[d]))


def effective_summary(summary: list[dict], raw: bytes) -> list[dict]:
    """The block summary with `rate` replaced by rebuilt effective feerates.

    Fees come from the summary; sizes and parent links from the raw block. Sizes are weight / 4,
    unrounded: mempool.space's backends disagree on the summary's `vsize` (some round it up) and on
    the rates (unrounded on most, rounded on some), by up to half a percent.
    Raises ValueError unless the raw block holds exactly the summary's transactions in the same order."""
    txs = parse_block(raw)
    if len(txs) != len(summary) or any(t[0] != s["txid"] for t, s in zip(txs, summary)):
        raise ValueError("raw block and summary disagree")
    pos = {t[0]: i for i, t in enumerate(txs)}
    parents = [sorted({pos[p] for p in prevs if p in pos}) for _, prevs, _ in txs]
    parents[0] = []
    rates = effective_rates([float(s["fee"]) for s in summary], [w / 4 for _, _, w in txs], parents)
    out = [dict(s, rate=r) for s, r in zip(summary, rates)]
    out[0]["rate"] = summary[0]["rate"]
    return out
