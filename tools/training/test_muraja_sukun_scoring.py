"""The sukun flag as a scoring (#347): how the Python client names, records and requests it.

Muraja 18d300b4 grades sukun behind ``modelHearsSukun`` (default false; the app sets it from a
44-class head). Flag off must stay exactly what it was: a scoring that does not ask for it
records, names and requests as before. That the binary which recorded the fixtures declared the
key is read off the recording's build record (``test_muraja_sukun_pin.py``), not its source."""

from __future__ import annotations

import pytest

from training import muraja_policy as mp
from training.muraja_policy import SHIPPED_DEFAULT, Scoring


@pytest.fixture
def sukun() -> Scoring:
    return Scoring("sukun", model_hears_sukun=True)


def test_a_scoring_hears_no_sukun_unless_it_asks_to(sukun):
    assert SHIPPED_DEFAULT.model_hears_sukun is False
    assert mp.STRICT.model_hears_sukun is False
    assert sukun.model_hears_sukun is True


def test_flag_off_records_names_and_requests_exactly_as_before():
    assert "model_hears_sukun" not in SHIPPED_DEFAULT.as_dict()
    assert SHIPPED_DEFAULT.engine_name == "balanced|soft_pairs=None|shaddah=None"
    (run,) = mp.engine_runs([SHIPPED_DEFAULT])
    assert "model_hears_sukun" not in run


def test_flag_on_is_recorded_and_requested(sukun):
    assert sukun.as_dict()["model_hears_sukun"] is True
    (run,) = mp.engine_runs([sukun])
    assert run["model_hears_sukun"] is True
    assert run["name"] == sukun.engine_name


def test_the_flag_is_its_own_engine_run(sukun):
    assert sukun.engine_name != SHIPPED_DEFAULT.engine_name
    runs = mp.engine_runs([SHIPPED_DEFAULT, sukun])
    assert len(runs) == 2 and {r["name"] for r in runs} == {SHIPPED_DEFAULT.engine_name, sukun.engine_name}


def test_the_flag_composes_with_the_mode_and_the_ft_folds_in_the_engine_name():
    a = Scoring("a", mode="strict", model_hears_sukun=True)
    b = Scoring("b", mode="strict", model_hears_sukun=True, ft_folds=("rare_marks",))
    assert len({a.engine_name, b.engine_name, mp.STRICT.engine_name}) == 3

