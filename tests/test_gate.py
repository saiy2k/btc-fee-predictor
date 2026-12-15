"""A damaged retrain must not go live, and an unreadable model file must not stop the bids."""
import numpy as np
import pandas as pd
import pytest

from live import contestants
from model_a import duel_live, gate
from model_a.duel import LIVE_FEATURES, RECIPES, WALL_GRID
from tests.test_duel import synthetic_rows

RECIPE = "r14w_hl8"


@pytest.fixture
def table(monkeypatch, tmp_path):
    """A small training table that duel_live.build reads, the collector's own record of it, and an empty models folder."""
    df = synthetic_rows(600)
    df["height"], df["era"], df["label_ts1"] = 980_000 + np.arange(600), "2026", df.timestamp + 600
    own = pd.DataFrame({"tip_height": df.height, "min_next_1": df.thr_next1.copy()})
    monkeypatch.setattr(duel_live, "load_wide", lambda **_: df)
    monkeypatch.setattr(duel_live, "load", lambda _: own)
    monkeypatch.setattr(duel_live, "MODELS", tmp_path)
    monkeypatch.setitem(RECIPES, RECIPE, {**RECIPES[RECIPE], "rounds": 40})
    return df, own, tmp_path


def files(models):
    return {p.name: p.read_text() for p in (models / "cdf_h1").iterdir()}


def test_a_healthy_retrain_goes_live(table):
    assert "no live model" in duel_live.build(1, RECIPE)["note"]
    assert "live model" in duel_live.build(1, RECIPE)["note"]


def refused(table, match):
    _, _, models = table
    before = files(models)
    with pytest.raises(gate.Refused, match=match):
        duel_live.build(1, RECIPE)
    assert files(models) == before                                        # the live model is untouched


def test_outcomes_that_differ_from_the_collectors_record_are_refused(table):
    df, own, _ = table
    duel_live.build(1, RECIPE)
    df.loc[df.index[-20:], "thr_next1"] = 0.1
    refused(table, "differ from the collector's own record")
    own.loc[own.index[-20:], "min_next_1"] = 0.1                           # fees really fell: the collector saw it too
    assert duel_live.build(1, RECIPE)["version"]


def test_inputs_that_stand_still_are_refused(table):
    df, *_ = table
    duel_live.build(1, RECIPE)
    df.loc[df.index[-40:], LIVE_FEATURES] = 0.0
    refused(table, "stood still")


def test_damage_further_back_shows_on_the_newest_blocks(table):
    df, *_ = table
    duel_live.build(1, RECIPE)
    df.loc[df.index[:-144], "thr_next1"] = 3.0
    refused(table, "worse than the live model")


def test_chances_that_are_not_numbers_are_refused():
    F = np.tile(np.linspace(0, 1, len(WALL_GRID)), (5, 1))
    F[0, 3] = np.nan
    with pytest.raises(gate.Refused, match="not all numbers"):
        gate.check_model(F, None, WALL_GRID, np.ones(5))


def test_the_last_good_model_keeps_bidding_if_new_files_are_unreadable(table, monkeypatch):
    *_, models = table
    monkeypatch.setattr(contestants, "MODELS", models)
    monkeypatch.setattr(contestants, "_model_cache", {})
    good = duel_live.build(1, RECIPE)["version"]
    assert contestants.model("cdf_h1")[0]["version"] == good
    (models / "cdf_h1" / "meta.json").write_text("{ half a file")
    meta, boosters = contestants.model("cdf_h1")
    assert meta["version"] == good and len(boosters) == 3 and meta["features"] == LIVE_FEATURES
