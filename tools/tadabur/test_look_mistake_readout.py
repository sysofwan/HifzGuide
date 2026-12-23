"""The look-mistake yield readout (#381): its counts, intervals, decision and mistake rows.

Committed before ``tadabur.look_mistake_readout`` exists and **locked**: later turns may add
tests but never weaken or rewrite these. They pin the module's public surface on small
synthetic inputs; ``test_look_mistake_readout_committed`` pins the committed files.

The surface (``from tadabur import look_mistake_readout as readout``)
---------------------------------------------------------------------
``build_readout(key, verdicts, power, *, sitting_minutes=None) -> dict`` reads only each key
row's ``id`` and ``stratum``, the verdict rows by id and the power report (the dict that
``look_mistake_power --json`` prints). Its JSON-ready result holds:

* ``answered`` -- every answered snip, ``none`` included.
* ``headline`` -- the five base-flagged strata only, never ``none``: ``answered``, ``correct``,
  ``mistake``, ``unclear``, ``different_text``, ``kinds`` (confirmed mistakes per kind, all five
  kinds present; a mistake may carry several kinds, so the counts are not additive),
  ``unclear_rate`` (``{"unclear", "with_different_text"}`` over the headline's answered snips)
  and ``haraka`` (``label``, ``mistakes``, ``by_stratum``).
* ``strata`` -- per headline stratum the same counts plus ``yield``: ``mistakes``, ``answered``,
  ``rate`` and ``wilson95`` (``[low, high]`` from ``training.counterfactual_eval.wilson_interval``).
* ``none`` -- ``answered``, ``mistakes`` and ``wilson95``: the miss bound, outside the headline.
* ``timing`` -- ``sitting_minutes``, ``seconds_per_snip`` and ``mistakes_per_owner_hour``; all
  ``None`` unless ``sitting_minutes`` is given, because the page recorded no times.
* ``power`` -- the power report, verbatim.
* ``decision`` -- ``scale_up_decision(power)``.

``scale_up_decision(power) -> dict``, ``render_markdown(readout) -> str``,
``tlog_mistake_rows(key, verdicts, worklist, snips) -> list[dict]`` and ``main(argv)``.
"""

from __future__ import annotations

import re

import pytest

from tadabur import look_mistake_readout as readout
from tadabur.look_mistake_draw import HEADLINE_STRATA
from tadabur.look_mistake_ui import MISTAKE_KINDS
from training.counterfactual_eval import wilson_interval

CONSONANT, SHADDAH, TASHKEEL, SKIPPED, UNRECORDED = (
    "base_flagged:consonant", "base_flagged:shaddah", "base_flagged:tashkeel",
    "base_flagged:skipped", "base_flagged:unrecorded")
NONE = "none"
POWER = {"n": 42, "x": 40, "p10": 0.7294, "p15": 0.9711, "stop": True}


def verdict(item: str, answer: str, kinds: tuple[str, ...] = (), *, whole_played=False) -> dict:
    return {"id": item, "kinds": list(kinds), "note": "owner's words", "sub_reason": None,
            "verdict": answer, "whole_played": whole_played}


def sitting(plan: list[tuple[str, str, tuple[str, ...]]]) -> tuple[list[dict], dict[str, dict]]:
    """A key and verdicts: ``plan`` is ``(stratum, answer, kinds)`` per snip, ids ``w0``…."""
    key = [{"id": f"w{i}", "stratum": stratum} for i, (stratum, _, _) in enumerate(plan)]
    verdicts = {f"w{i}": verdict(f"w{i}", answer, kinds)
                for i, (_, answer, kinds) in enumerate(plan)}
    return key, verdicts


def small_sitting():
    return sitting([
        (CONSONANT, "mistake", ("letter",)), (CONSONANT, "mistake", ("letter", "shaddah")),
        (CONSONANT, "mistake", ("haraka",)), (CONSONANT, "correct", ()),
        (CONSONANT, "unclear", ()), (CONSONANT, "different text", ()),
        (SHADDAH, "mistake", ("shaddah",)), (SHADDAH, "correct", ()),
        (SKIPPED, "mistake", ("skipped",)),
        (TASHKEEL, "mistake", ("haraka",)), (TASHKEEL, "correct", ()),
        (UNRECORDED, "unclear", ()),
        (NONE, "correct", ()), (NONE, "correct", ()),
    ])


# --- counts by stratum and kind ------------------------------------------------------------------
def test_the_counts_per_stratum_are_the_verdicts_per_answer():
    key, verdicts = small_sitting()
    strata = readout.build_readout(key, verdicts, POWER)["strata"]
    assert set(strata) == set(HEADLINE_STRATA)
    consonant = strata[CONSONANT]
    assert {name: consonant[name] for name in
            ("answered", "correct", "mistake", "unclear", "different_text")} == {
        "answered": 6, "correct": 1, "mistake": 3, "unclear": 1, "different_text": 1}
    assert strata[UNRECORDED]["unclear"] == 1 and strata[UNRECORDED]["mistake"] == 0


def test_confirmed_mistakes_are_counted_by_kind_per_stratum_with_every_kind_present():
    key, verdicts = small_sitting()
    strata = readout.build_readout(key, verdicts, POWER)["strata"]
    assert strata[CONSONANT]["kinds"] == {"letter": 2, "haraka": 1, "shaddah": 1,
                                          "skipped": 0, "added": 0}
    assert set(strata[SKIPPED]["kinds"]) == set(MISTAKE_KINDS)


def test_the_headline_totals_sum_the_five_strata_and_leave_none_out():
    key, verdicts = small_sitting()
    headline = readout.build_readout(key, verdicts, POWER)["headline"]
    assert {name: headline[name] for name in
            ("answered", "correct", "mistake", "unclear", "different_text")} == {
        "answered": 12, "correct": 3, "mistake": 6, "unclear": 2, "different_text": 1}
    assert headline["kinds"] == {"letter": 2, "haraka": 2, "shaddah": 2, "skipped": 1, "added": 0}


def test_every_answered_snip_is_counted_in_answered_none_included():
    key, verdicts = small_sitting()
    assert readout.build_readout(key, verdicts, POWER)["answered"] == 14


# --- yield and the Wilson interval ---------------------------------------------------------------
def test_yield_per_stratum_is_mistakes_over_answered_with_a_wilson_interval():
    key, verdicts = small_sitting()
    strata = readout.build_readout(key, verdicts, POWER)["strata"]
    consonant = strata[CONSONANT]["yield"]
    assert (consonant["mistakes"], consonant["answered"]) == (3, 6)
    assert consonant["rate"] == pytest.approx(0.5)
    assert consonant["wilson95"] == pytest.approx(list(wilson_interval(3, 6)))
    assert strata[SKIPPED]["yield"]["wilson95"] == pytest.approx(list(wilson_interval(1, 1)))


def test_the_unclear_rate_is_given_with_and_without_different_text_over_the_headline():
    key, verdicts = small_sitting()
    rate = readout.build_readout(key, verdicts, POWER)["headline"]["unclear_rate"]
    assert rate["unclear"] == pytest.approx(2 / 12)
    assert rate["with_different_text"] == pytest.approx(3 / 12)


# --- the none stratum: a miss bound outside the headline -----------------------------------------
def test_none_is_a_miss_bound_with_its_wilson_interval_and_not_in_the_headline():
    key, verdicts = small_sitting()
    built = readout.build_readout(key, verdicts, POWER)
    assert NONE not in built["strata"]
    assert (built["none"]["answered"], built["none"]["mistakes"]) == (2, 0)
    assert built["none"]["wilson95"] == pytest.approx(list(wilson_interval(0, 2)))


def test_a_mistake_heard_in_none_counts_as_a_miss_and_changes_no_headline_number():
    key, verdicts = small_sitting()
    base = readout.build_readout(key, verdicts, POWER)
    key.append({"id": "extra", "stratum": NONE})
    verdicts["extra"] = verdict("extra", "mistake", ("letter",))
    built = readout.build_readout(key, verdicts, POWER)
    assert built["none"]["mistakes"] == 1
    assert built["none"]["wilson95"] == pytest.approx(list(wilson_interval(1, 3)))
    assert built["headline"] == base["headline"] and built["strata"] == base["strata"]


# --- dropped vowels, apart -----------------------------------------------------------------------
def test_haraka_mistakes_are_reported_apart_and_labelled_as_not_separable():
    key, verdicts = small_sitting()
    haraka = readout.build_readout(key, verdicts, POWER)["headline"]["haraka"]
    assert haraka["mistakes"] == 2
    assert haraka["by_stratum"][CONSONANT] == 1 and haraka["by_stratum"][TASHKEEL] == 1
    assert set(haraka["by_stratum"]) == set(HEADLINE_STRATA)
    assert "wrong or dropped vowel" in haraka["label"]
    assert "not separable from the verdicts" in haraka["label"]


# --- seconds per snip: not measured --------------------------------------------------------------
def test_seconds_per_snip_and_the_hourly_yield_are_not_measured_without_a_recorded_time():
    key, verdicts = small_sitting()
    assert readout.build_readout(key, verdicts, POWER)["timing"] == {
        "sitting_minutes": None, "seconds_per_snip": None, "mistakes_per_owner_hour": None}


def test_a_recorded_sitting_time_fills_both_over_the_answered_snips_and_headline_mistakes():
    key, verdicts = small_sitting()
    timing = readout.build_readout(key, verdicts, POWER, sitting_minutes=7.0)["timing"]
    assert timing["sitting_minutes"] == 7.0
    assert timing["seconds_per_snip"] == pytest.approx(7.0 * 60 / 14)
    assert timing["mistakes_per_owner_hour"] == pytest.approx(6 * 60 / 7.0)


def test_the_power_report_rides_along_verbatim():
    key, verdicts = small_sitting()
    assert readout.build_readout(key, verdicts, POWER)["power"] == POWER


# --- the scale-up decision -----------------------------------------------------------------------
def test_the_decision_on_the_pilots_numbers_stops_fails_minus_10_and_takes_minus_15():
    decision = readout.scale_up_decision(POWER)
    assert decision["stop"] is True and decision["n"] == 42
    assert (decision["p10"], decision["p15"]) == (0.7294, 0.9711)
    assert decision["bar"] == 0.85 and decision["minimum_n"] == 30
    assert decision["check_10_passes"] is False and decision["check_15_passes"] is True
    assert decision["g1_margin_pts"] == 15


def test_the_decision_names_amendment_1_a3_as_replacing_the_60_mistake_target():
    decision = readout.scale_up_decision(POWER)
    assert "amendment 1" in decision["rule"] and "A3" in decision["rule"]
    assert "~60 confirmed mistakes" in decision["replaces"]


def test_stop_at_the_pilot_boundary_means_extension_1_is_not_served_or_needed():
    decision = readout.scale_up_decision(POWER)
    assert decision["extension_1_served"] is False
    assert decision["extension_1_needed"] is False


def test_the_readout_never_performs_or_claims_the_freeze():
    assert readout.scale_up_decision(POWER)["freeze_performed"] is False
    assert readout.scale_up_decision({**POWER, "p10": 0.9, "p15": 0.99})["freeze_performed"] is False


def test_a_pilot_that_passes_at_minus_10_takes_minus_10():
    decision = readout.scale_up_decision({**POWER, "p10": 0.9, "p15": 0.99})
    assert decision["check_10_passes"] is True and decision["g1_margin_pts"] == 10


def test_a_pilot_that_passes_neither_check_takes_no_margin_and_needs_the_extension():
    decision = readout.scale_up_decision({**POWER, "p10": 0.5, "p15": 0.8, "stop": False})
    assert decision["check_10_passes"] is False and decision["check_15_passes"] is False
    assert decision["g1_margin_pts"] is None
    assert decision["extension_1_needed"] is True and decision["extension_1_served"] is False


def test_a_bar_reached_exactly_passes():
    decision = readout.scale_up_decision({**POWER, "p10": 0.85, "p15": 0.85})
    assert decision["check_10_passes"] is True


def test_undefined_p_values_pass_no_check():
    decision = readout.scale_up_decision(
        {"n": 0, "x": 0, "p10": None, "p15": None, "stop": False})
    assert decision["check_10_passes"] is False and decision["check_15_passes"] is False
    assert decision["g1_margin_pts"] is None


def test_the_decision_rides_in_the_readout():
    key, verdicts = small_sitting()
    assert readout.build_readout(key, verdicts, POWER)["decision"] == \
        readout.scale_up_decision(POWER)


# --- the markdown --------------------------------------------------------------------------------
def test_the_markdown_is_a_pure_function_of_the_readout():
    key, verdicts = small_sitting()
    built = readout.build_readout(key, verdicts, POWER)
    assert readout.render_markdown(built) == readout.render_markdown(built)
    assert isinstance(readout.render_markdown(built), str)


def test_the_markdown_says_not_measured_when_there_is_no_recorded_time():
    key, verdicts = small_sitting()
    text = readout.render_markdown(readout.build_readout(key, verdicts, POWER))
    assert "not measured" in text


def test_the_markdown_gives_the_recorded_time_when_there_is_one():
    key, verdicts = small_sitting()
    text = readout.render_markdown(
        readout.build_readout(key, verdicts, POWER, sitting_minutes=7.0))
    assert "not measured" not in text
    assert re.search(r"\b30(\.0+)?\b", text)  # 7 min over 14 snips = 30 s each


# --- the dataset rows ----------------------------------------------------------------------------
def provenance_inputs():
    """Two confirmed mistakes (one aligned, one whole-clip fallback), a correct word and an
    unclear one, with the worklist and snip rows the real files carry."""
    key = [
        {"id": "a1", "stratum": CONSONANT, "group_key": "g-a", "weight": 9.0, "pi": 0.1,
         "base": {"graded": True}, "h448": {"graded": True}},
        {"id": "b2", "stratum": TASHKEEL, "group_key": "g-b", "weight": 3.0, "pi": 0.3,
         "base": {"graded": True}, "h448": {"graded": True}},
        {"id": "c3", "stratum": CONSONANT, "group_key": "g-c", "weight": 9.0, "pi": 0.1,
         "base": {"graded": True}, "h448": {"graded": True}},
        {"id": "d4", "stratum": NONE, "group_key": "g-d", "weight": 1.0, "pi": 1.0,
         "base": {"graded": True}, "h448": {"graded": True}},
    ]
    verdicts = {
        "a1": verdict("a1", "mistake", ("letter", "shaddah")),
        "b2": verdict("b2", "mistake", ("haraka",), whole_played=True),
        "c3": verdict("c3", "unclear"),
        "d4": verdict("d4", "correct"),
    }
    worklist = [
        {"id": identity, "audio_filename": f"{identity}.flac", "audio_sha256": f"sha-{identity}",
         "shard_file": f"clean-0000{index}-of-00411", "split": "clean", "row": 10 + index,
         "start_sample": 0, "end_sample": 1000 * (index + 1), "surah_ayah": f"{index + 2}:{index + 5}",
         "word": "x", "word_index": index}
        for index, identity in enumerate(("a1", "b2", "c3", "d4"))]
    snips = [
        {"id": "a1", "audio_sha256": "sha-a1", "snip_source": "alignment",
         "start_sample": 120, "end_sample": 640},
        {"id": "b2", "audio_sha256": "sha-b2", "snip_source": "whole_clip",
         "start_sample": None, "end_sample": None},
        {"id": "c3", "audio_sha256": "sha-c3", "snip_source": "alignment",
         "start_sample": 5, "end_sample": 50},
        {"id": "d4", "audio_sha256": "sha-d4", "snip_source": "alignment",
         "start_sample": 7, "end_sample": 70},
    ]
    return key, verdicts, worklist, snips


def test_one_row_per_confirmed_mistake_sorted_by_id_tashkeel_included():
    rows = readout.tlog_mistake_rows(*provenance_inputs())
    assert [row["id"] for row in rows] == ["a1", "b2"]
    assert [row["stratum"] for row in rows] == [CONSONANT, TASHKEEL]


def test_a_row_carries_exactly_the_prereg_section_9_fields_the_stratum_and_the_group_key():
    rows = readout.tlog_mistake_rows(*provenance_inputs())
    assert set(rows[0]) == {
        "id", "stratum", "group_key", "verdict", "kinds", "whole_played",
        "audio_path", "audio_sha256", "split", "shard_file", "row", "start_sample", "end_sample",
        "surah", "ayah", "word_index", "dataset_revision", "license"}


def test_a_row_binds_the_clip_the_word_and_the_owners_kinds():
    first, second = readout.tlog_mistake_rows(*provenance_inputs())
    assert first == {
        "id": "a1", "stratum": CONSONANT, "group_key": "g-a", "verdict": "mistake",
        "kinds": ["letter", "shaddah"], "whole_played": False,
        "audio_path": "a1.flac", "audio_sha256": "sha-a1", "split": "clean",
        "shard_file": "clean-00000-of-00411", "row": 10,
        "start_sample": 120, "end_sample": 640,
        "surah": 2, "ayah": 5, "word_index": 0,
        "dataset_revision": "9fe4f7e6d1b372c2c11157d6d2f0f91ca344eb51", "license": "CC-BY-4.0"}
    assert (second["surah"], second["ayah"], second["word_index"]) == (3, 6, 1)
    assert second["whole_played"] is True


def test_a_whole_clip_fallback_snip_takes_the_clips_span():
    _, second = readout.tlog_mistake_rows(*provenance_inputs())
    assert (second["start_sample"], second["end_sample"]) == (0, 2000)


def test_a_row_carries_no_note_weight_model_grade_or_audio():
    banned = {"note", "weight", "pi", "base", "h448", "sub_reason", "audio", "wav"}
    for row in readout.tlog_mistake_rows(*provenance_inputs()):
        assert not banned & set(row)


def test_a_confirmed_mistake_with_no_worklist_or_snip_row_is_refused():
    key, verdicts, worklist, snips = provenance_inputs()
    with pytest.raises((KeyError, ValueError)):
        readout.tlog_mistake_rows(key, verdicts, worklist[1:], snips)
    with pytest.raises((KeyError, ValueError)):
        readout.tlog_mistake_rows(key, verdicts, worklist, snips[1:])
