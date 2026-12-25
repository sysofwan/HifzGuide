"""G6 from the committed qdat decodes (#409 round 3; architect r28 §1, principal r13 §2).

Contract this file pins (``training.freeze_calc``)
--------------------------------------------------
* ``QDAT_ITEMS = 1505``: the signed population, "qdat, as round 2 (1,505 items)" (P:174). Every
  decoded item counts: the disagreement worklist is not a filter.
* ``model_hears_sukun(classes) -> bool``: the head width decides the flag, never a caller's
  argument: 43 -> ``False``, 44 -> ``True``, any other width ``ValueError`` (P:118-119).
  ``g6_scoring(classes)`` is ``mp.SHIPPED_DEFAULT`` with ``model_hears_sukun`` set from it, and
  there is no way to pass a scoring in.
* ``g6_word_grades(decodes, harness) -> {model: {key: (flagged, graded)}}`` grades every item of
  ``decodes`` (``{model: {key: decode row}}``) with the shipped-default scoring through
  ``harness``. It refuses (``ValueError`` naming the commit) a harness whose build record or
  ``muraja_commit`` is not the pin ``mp.SUKUN_COMMIT``, before any grading. The default
  ``99c326f3`` of ``require_harness()`` is refused.
* ``g6_from_decodes(decodes, *, grade, harness) -> dict``: the record's ``g6`` section.
  ``decodes`` maps ``"base"`` and ``"h448"`` to ``{key: row}``, each row with ``reciter`` and
  ``audio_sha256``. It refuses (``ValueError``, naming the key where there is one) unless both
  models hold the same keys, the same ``audio_sha256`` per key and exactly ``QDAT_ITEMS`` keys. It
  calls ``grade(decodes, harness)`` once, with every key of both models, and needs a
  ``(flagged, graded)`` for every key of both models. The section is
  ``{**g6_section(items), "items": <keys>, "reciters": <distinct reciters>}`` with one item per
  key: ``{"reciter", "base": (flagged, graded), "h448": (...)}``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from training import freeze_calc
from training import freeze_fixtures as fixtures
from training import freeze_record
from training import muraja_policy as mp

KEYS = [f"k{number:02d}#0" for number in range(12)]
RECITERS = ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e", "f", "f"]
COUNTS = {"base": [(1, 6), (0, 6), (2, 6), (0, 6), (0, 6), (1, 6),
                   (0, 6), (3, 6), (0, 6), (1, 6), (0, 6), (0, 6)],
          "h448": [(0, 6), (0, 6), (1, 6), (0, 6), (1, 6), (0, 6),
                   (0, 6), (1, 6), (0, 6), (0, 6), (1, 6), (0, 6)]}


@pytest.fixture
def small_population(monkeypatch):
    """The synthetic fixture holds 12 items, so the signed population is stood in for."""
    monkeypatch.setattr(freeze_calc, "QDAT_ITEMS", len(KEYS), raising=False)


def _decodes() -> dict:
    return {model: {key: {"key": key, "reciter": reciter, "audio_sha256": f"{number:064x}",
                          "checks": []}
                    for number, (key, reciter) in enumerate(zip(KEYS, RECITERS))}
            for model in ("base", "h448")}


class _Grader:
    def __init__(self, counts=COUNTS):
        self.calls = []
        self.counts = counts

    def __call__(self, decodes, harness):
        self.calls.append((decodes, harness))
        return {model: dict(zip(KEYS, self.counts[model])) for model in ("base", "h448")}


def test_the_signed_population_is_1505():
    assert freeze_calc.QDAT_ITEMS == 1505


def test_the_section_is_g6_section_over_one_item_per_key_with_the_counts(small_population):
    grader = _Grader()
    items = [{"reciter": reciter, "base": COUNTS["base"][n], "h448": COUNTS["h448"][n]}
             for n, reciter in enumerate(RECITERS)]

    section = freeze_calc.g6_from_decodes(_decodes(), grade=grader, harness="the harness")

    assert section == {**freeze_calc.g6_section(items), "items": 12, "reciters": 6}


def test_every_decoded_key_of_both_models_reaches_the_grader_once_with_the_harness(small_population):
    grader = _Grader()

    freeze_calc.g6_from_decodes(_decodes(), grade=grader, harness="the harness")

    assert len(grader.calls) == 1
    decodes, harness = grader.calls[0]
    assert {model: sorted(rows) for model, rows in decodes.items()} == {
        "base": sorted(KEYS), "h448": sorted(KEYS)}
    assert harness == "the harness"


def test_the_section_passes_the_schema_and_the_power_floor(small_population):
    section = freeze_calc.g6_from_decodes(_decodes(), grade=_Grader(), harness=None)
    record = fixtures.valid_record()
    record["g6"] = section
    record["power"]["per_bar"]["G6"] = section["p_pass"]

    assert freeze_record.validate(fixtures.reprice(record)) is None


def test_a_key_one_model_lacks_is_refused_naming_it(small_population):
    decodes = _decodes()
    del decodes["h448"][KEYS[3]]

    with pytest.raises(ValueError, match=KEYS[3]):
        freeze_calc.g6_from_decodes(decodes, grade=_Grader(), harness=None)


def test_an_audio_digest_that_differs_between_models_is_refused_naming_the_key(small_population):
    decodes = _decodes()
    decodes["h448"][KEYS[5]]["audio_sha256"] = "f" * 64

    with pytest.raises(ValueError, match=KEYS[5]):
        freeze_calc.g6_from_decodes(decodes, grade=_Grader(), harness=None)


def test_a_population_other_than_the_signed_one_is_refused():
    # no small_population here: the signed 1,505 stays in force and these decodes hold fewer items
    assert len(KEYS) != 1505

    with pytest.raises(ValueError, match="1505"):
        freeze_calc.g6_from_decodes(_decodes(), grade=_Grader(), harness=None)


def test_a_grader_that_skips_a_key_is_refused_naming_it(small_population):
    def forgetful(decodes, harness):
        out = {model: dict(zip(KEYS, COUNTS[model])) for model in ("base", "h448")}
        del out["base"][KEYS[7]]
        return out

    with pytest.raises(ValueError, match=KEYS[7]):
        freeze_calc.g6_from_decodes(_decodes(), grade=forgetful, harness=None)


def test_the_reciter_is_the_cluster_so_items_of_one_reciter_pool(small_population):
    items = [{"reciter": reciter, "base": COUNTS["base"][n], "h448": COUNTS["h448"][n]}
             for n, reciter in enumerate(RECITERS)]
    by_reciter = {}
    for item in items:
        merged = by_reciter.setdefault(item["reciter"], {"reciter": item["reciter"],
                                                        "base": (0, 0), "h448": (0, 0)})
        for model in ("base", "h448"):
            merged[model] = (merged[model][0] + item[model][0], merged[model][1] + item[model][1])

    section = freeze_calc.g6_from_decodes(_decodes(), grade=_Grader(), harness=None)

    assert section["se_per_1000"] == freeze_calc.g6_section(list(by_reciter.values()))[
        "se_per_1000"]


# --- the grader's flag and its harness ------------------------------------------------------


@pytest.mark.parametrize(("classes", "hears"), [(43, False), (44, True)])
def test_the_head_width_sets_the_sukun_flag(classes, hears):
    assert freeze_calc.model_hears_sukun(classes) is hears
    assert freeze_calc.g6_scoring(classes) == replace(mp.SHIPPED_DEFAULT,
                                                      model_hears_sukun=hears)


@pytest.mark.parametrize("classes", [0, 42, 45, "43", None])
def test_any_other_head_width_is_refused(classes):
    with pytest.raises(ValueError):
        freeze_calc.model_hears_sukun(classes)


def test_the_baseline_scoring_is_the_shipped_default_with_the_flag_off():
    assert freeze_calc.g6_scoring(43) == mp.SHIPPED_DEFAULT
    assert not freeze_calc.g6_scoring(43).model_hears_sukun


@pytest.mark.parametrize("commit", [mp.MURAJA_COMMIT, mp.CURRENT_COMMIT, "e" * 40])
def test_a_harness_that_is_not_at_the_pin_is_refused_before_any_grading(commit):
    harness = SimpleNamespace(build={"muraja_commit": commit}, muraja_commit=commit,
                              quran_db=Path("/nonexistent/quran.db"))

    with pytest.raises(ValueError, match="commit"):
        freeze_calc.g6_word_grades(_decodes(), harness)
