import random

from game.sim import Game, make_wallet, oracle_preserved, play, tx_fee, tx_vsize
from game.strategies import ALL


def flat(level, n=101):
    return [level] * n


def test_transaction_size():
    assert tx_vsize(1) == 11 + 68 + 43
    assert tx_vsize(100) == 11 + 6800 + 43
    assert tx_fee(1, 10.0) == 1220


def test_confirms_in_first_later_block_at_or_below_feerate():
    thr = [5, 50, 50, 8, 50] + [50] * 96
    g = Game(thr, [100_000])
    g.apply({"type": "submit", "utxos": [0], "feerate": 8.0})
    for _ in range(3):
        g.advance()
    assert g.txs[0].confirmed_at == 3
    assert g.preserved() == 100_000 - tx_fee(1, 8.0)


def test_not_eligible_for_the_block_it_was_submitted_at():
    g = Game([1, 99] + [99] * 99, [100_000])
    g.apply({"type": "submit", "utxos": [0], "feerate": 5.0})   # block 0 was cheap, but it is already mined
    g.advance()
    assert g.txs[0].confirmed_at is None


def test_bump_needs_higher_feerate_and_replaces():
    g = Game(flat(20), [100_000])
    g.apply({"type": "submit", "utxos": [0], "feerate": 5.0})
    g.apply({"type": "bump", "tx": 0, "feerate": 5.0})
    assert g.invalid_actions == 1
    g.apply({"type": "bump", "tx": 0, "feerate": 25.0})
    g.advance()
    assert g.txs[0].replaced and g.txs[1].confirmed_at == 1
    assert g.preserved() == 100_000 - tx_fee(1, 25.0)   # only the confirmed transaction's fee is paid


def test_no_utxo_spent_twice():
    g = Game(flat(1), [100_000, 50_000])
    g.apply({"type": "submit", "utxos": [0], "feerate": 2.0})
    g.apply({"type": "submit", "utxos": [0, 1], "feerate": 2.0})
    assert g.invalid_actions == 1 and len(g.txs) == 1


def test_unconfirmed_at_q_day_is_lost():
    g = play(ALL["never"](), flat(10), make_wallet(1), [])
    assert g.preserved() == 0
    late = Game(flat(10), [100_000], deadline=100)
    while not late.over:
        late.advance()
    late.apply({"type": "submit", "utxos": [0], "feerate": 50.0})
    assert late.preserved() == 0


def test_no_strategy_beats_the_oracle_and_sats_are_conserved():
    rng = random.Random(7)
    for trial in range(40):
        level = rng.choice([0.2, 3, 30, 300])
        thr = [max(0.1, level * rng.lognormvariate(0, 0.6)) for _ in range(245)]
        history, blocks = thr[:144], thr[144:]
        wallet = make_wallet(trial)
        best, _, _ = oracle_preserved(blocks, wallet)
        for name, make in ALL.items():
            g = play(make(), blocks, wallet, history)
            assert g.invalid_actions == 0, name
            assert 0 <= g.preserved() <= best <= sum(wallet), name
            spent = [u for t in g.txs if t.confirmed_at is not None for u in t.utxos]
            assert len(spent) == len(set(spent)), name
            assert all(t.confirmed_at <= 100 for t in g.txs if t.confirmed_at is not None), name


def test_empty_blocks_confirm_nothing_and_do_not_break_strategies():
    inf = float("inf")
    thr = [10.0, inf, inf, 10.0] + [10.0] * 97
    history = [10.0] * 140 + [inf, 10.0, inf, inf]      # the newest visible blocks are empty
    wallet = make_wallet(3)
    best, block, rate = oracle_preserved(thr, wallet)
    assert block == 3 and rate == 10.0                   # the oracle cannot use an empty block
    for name, make in ALL.items():
        g = play(make(), thr, wallet, history)
        assert g.invalid_actions == 0, name
        assert g.preserved() <= best, name
    g = Game(thr, [100_000])
    g.apply({"type": "submit", "utxos": [0], "feerate": inf})
    assert g.invalid_actions == 1
