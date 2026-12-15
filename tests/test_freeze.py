import copy
import json

from live.freeze import DUELS, SPECS, finals_from, teams_of


def test_finals_are_the_chosen_teams_own_contestants_with_a_fresh_count():
    running = json.loads(SPECS.read_text())["contestants"]
    before = copy.deepcopy(running)
    finals = finals_from(running, teams_of("1=duel3,2=duel2,3=duel2"), start=123, end=456)
    assert running == before
    by_name = {c["name"]: c for c in running}
    assert [f["name"] for f in finals] == [f"final/{d}" for d, _ in DUELS] and len({f["name"] for f in finals}) == 5
    for f, (d, k) in zip(finals, DUELS):
        own = by_name[f"{'duel3' if k == 1 else 'duel2'}/{d}"]
        assert f["model"] == f"cdf_h{k}" and f["policy"]["start"] == 123 and f["tag"] == "final"
        assert {**f, "name": 0, "tag": 0, "policy": {**f["policy"], "start": 0}} == \
               {**own, "name": 0, "tag": 0, "policy": {**own["policy"], "start": 0}}


def test_a_knob_given_by_hand_replaces_the_teams():
    running = json.loads(SPECS.read_text())["contestants"]
    finals = finals_from(running, teams_of("duel2"), 5, 6, {1: [2, 0.3, 0], 2: [6, 0.4, 0.01], 3: [8, 0.4, 0.02]})
    assert [f["policy"]["kappa0"] for f in finals] == [2, 2, 6, 8, 8]
    assert finals[0]["policy"]["opponent"] == "mempool.space/fastestFee" and finals[0]["policy"]["scale"] == "opp"


def test_a_policy_that_plans_for_the_end_gets_the_races_end():
    running = [{"name": f"duel9/{d}", "model": f"cdf_h{k}", "policy": {"type": "race", "opponent": "o", "start": 1, "end": 2,
                "lookback": [f"duel9/{d}"]}} for d, k in DUELS]
    for f, (d, _) in zip(finals_from(running, teams_of("duel9"), 100, 900), DUELS):
        assert (f["policy"]["start"], f["policy"]["end"], f["policy"]["lookback"]) == (100, 900, [f"duel9/{d}"])
    assert "end" not in finals_from(json.loads(SPECS.read_text())["contestants"], teams_of("duel2"), 100, 900)[0]["policy"]
