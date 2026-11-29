"""The confidence dial's τ sweep (#338): gating, tables, and a fixture through the harness.

A word is flagged by the dial only when the harness flags it **and** its margin exceeds τ, so the
dial only ever removes flags. The tables count, per model, scoring and fold, the flags per page
and the catches, and catches are reported per label source, never pooled. Nothing here is a
readout: the numbers are the fixtures' own.
"""

from __future__ import annotations

import json
import math

import pytest

from muraja_harness.make_parity_fixtures import recited, words
from training import lineage
from training import muraja_policy as mp
from training.confidence_dial_sweep import (
    DialItem,
    DialWord,
    WordLabel,
    dial_words,
    render_markdown,
    require_baseline_model,
    sweep_report,
    sweep_rows,
    write_report,
)

HARNESS = mp.Harness.locate(commit=mp.CURRENT_COMMIT)
needs_harness = pytest.mark.skipif(HARNESS is None, reason="the Muraja harness is not built here")
FOLDS = ("none", "rare_marks", "madd_collapse", "all")


def _word(page=12, word=1, margin=0.0, flagged=False, label="none", source="none", weight=1.0,
          model="base", scoring="strict", fold="none", item="i") -> DialWord:
    return DialWord(model=model, scoring=scoring, fold=fold, item=item, page=page, word=word,
                    margin=margin, flagged=flagged, label=label, label_source=source, weight=weight)


def _row(rows, **where):
    (row,) = (r for r in rows if all(r[k] == v for k, v in where.items()))
    return row


# --- gating --------------------------------------------------------------------------------------
def test_at_minus_infinity_the_gated_flags_are_the_harness_flags():
    ws = [_word(word=1, margin=-5.0, flagged=True), _word(word=2, margin=9.0, flagged=True),
          _word(word=3, margin=9.0, flagged=False)]
    (row,) = sweep_rows(ws, [-math.inf])
    assert row["flags"] == 2


def test_a_word_is_flagged_only_above_tau_strictly():
    ws = [_word(word=1, margin=1.0, flagged=True), _word(word=2, margin=2.0, flagged=True)]
    rows = sweep_rows(ws, [0.5, 1.0, 1.5, 2.0])
    assert [_row(rows, tau=t)["flags"] for t in (0.5, 1.0, 1.5, 2.0)] == [2, 1, 1, 0]


def test_a_word_the_harness_does_not_flag_is_never_flagged_whatever_its_margin():
    (row,) = sweep_rows([_word(margin=99.0, flagged=False)], [-math.inf])
    assert row["flags"] == 0


def test_flags_never_increase_with_tau():
    ws = [_word(word=n, margin=m, flagged=True) for n, m in enumerate((-2, 0, 0.5, 3, 3, 8), 1)]
    flags = [r["flags"] for r in sweep_rows(ws, [-math.inf, -1, 0, 1, 4, 10])]
    assert flags == sorted(flags, reverse=True)


# --- flags per page and catches ---------------------------------------------------------------------
def test_flags_per_page_is_gated_flags_over_the_pages_the_group_read():
    ws = [_word(page=12, word=1, margin=5, flagged=True), _word(page=12, word=2, margin=5, flagged=True),
          _word(page=13, word=1, margin=5, flagged=False), _word(page=14, word=1, margin=5, flagged=False)]
    (row,) = sweep_rows(ws, [0.0])
    assert (row["pages"], row["flags"]) == (3, 2)
    assert row["flags_per_page"] == pytest.approx(2 / 3)


def test_catches_count_the_labelled_mistakes_the_gated_flags_reach():
    ws = [_word(word=1, margin=5, flagged=True, label="mistake", source="planted"),
          _word(word=2, margin=1, flagged=True, label="mistake", source="planted"),
          _word(word=3, margin=5, flagged=False, label="mistake", source="planted"),
          _word(word=4, margin=5, flagged=True, label="correct", source="planted")]
    rows = sweep_rows(ws, [0.0, 2.0])
    assert _row(rows, tau=0.0)["catches"]["planted"]["mistakes"] == 3
    assert _row(rows, tau=0.0)["catches"]["planted"]["caught"] == 2
    assert _row(rows, tau=2.0)["catches"]["planted"]["caught"] == 1


def test_catches_are_reported_per_source_never_pooled():
    ws = [_word(word=1, margin=5, flagged=True, label="mistake", source="owner_panel", weight=4.0),
          _word(word=2, margin=5, flagged=False, label="mistake", source="owner_panel", weight=2.0),
          _word(word=3, margin=5, flagged=True, label="mistake", source="planted"),
          _word(word=4, margin=5, flagged=True, label="mistake", source="hard_case")]
    (row,) = sweep_rows(ws, [0.0])
    assert set(row["catches"]) == {"owner_panel", "planted", "hard_case"}
    panel = row["catches"]["owner_panel"]
    assert (panel["mistakes"], panel["caught"]) == (2, 1)
    assert (panel["mistake_weight"], panel["caught_weight"]) == (6.0, 4.0)
    assert row["catches"]["planted"]["caught"] == 1


def test_an_unlabelled_word_is_a_flag_but_never_a_mistake_or_a_catch():
    ws = [_word(margin=5, flagged=True, label="none", source="none")]
    (row,) = sweep_rows(ws, [0.0])
    assert row["flags"] == 1
    assert row["catches"] == {}


def test_every_model_scoring_and_fold_is_its_own_row_per_tau_in_a_stable_order():
    ws = [_word(model=m, scoring=s, fold=f, margin=1, flagged=True)
          for m in ("h448", "base") for s in ("shipped_default", "strict") for f in FOLDS]
    rows = sweep_rows(ws, [1.5, 0.5])
    assert len(rows) == 2 * 2 * 4 * 2
    keys = [(r["model"], r["scoring"], r["fold"], r["tau"]) for r in rows]
    assert keys == sorted(keys)
    assert _row(rows, model="base", scoring="strict", fold="all", tau=0.5)["flags"] == 1
    assert _row(rows, model="base", scoring="strict", fold="all", tau=1.5)["flags"] == 0


def test_sweep_rows_do_not_depend_on_the_order_of_the_words():
    ws = [_word(page=12 + n % 3, word=n, margin=n, flagged=n % 2 == 0, label="mistake", source="planted")
          for n in range(9)]
    assert sweep_rows(ws, [2.0, 4.0]) == sweep_rows(list(reversed(ws)), [2.0, 4.0])


# --- the report ------------------------------------------------------------------------------------
def test_only_the_baseline_models_are_measured():
    assert require_baseline_model("base") == "base"
    assert require_baseline_model("h448") == "h448"
    for model in ("candidate", "some-other-model", ""):
        with pytest.raises(ValueError, match="base|h448"):
            require_baseline_model(model)
    with pytest.raises(ValueError):
        sweep_report([], [0.0], model="candidate", commit=mp.CURRENT_COMMIT)


def test_dial_words_refuses_another_model_before_it_touches_the_harness():
    with pytest.raises(ValueError):
        dial_words([], None, model="candidate")


def test_the_report_records_the_muraja_commit_and_refuses_the_frozen_pin():
    report = sweep_report([_word(flagged=True)], [0.0], model="base", commit=mp.CURRENT_COMMIT)
    assert report["muraja_commit"] == mp.CURRENT_COMMIT
    assert report["model"] == "base"
    assert report["taus"] == [0.0]
    with pytest.raises(ValueError, match=mp.MURAJA_COMMIT[:7]):
        sweep_report([_word()], [0.0], model="base", commit=mp.MURAJA_COMMIT)


def test_the_written_report_is_deterministic_json_that_passes_the_lineage_guard(tmp_path):
    ws = [_word(word=n, margin=n, flagged=True, label="mistake", source="planted") for n in range(4)]
    report = sweep_report(ws, [0.5, 2.5], model="h448", commit=mp.CURRENT_COMMIT)
    lineage.require_clean(report)
    first, second = tmp_path / "a" / "sweep.json", tmp_path / "b" / "sweep.json"
    write_report(report, first)
    write_report(sweep_report(list(reversed(ws)), [0.5, 2.5], model="h448", commit=mp.CURRENT_COMMIT), second)
    assert first.read_bytes() == second.read_bytes()
    assert json.loads(first.read_text(encoding="utf-8")) == report


def test_the_markdown_leads_with_strict_names_the_commit_and_carries_the_madd_note():
    ws = [_word(scoring=s, fold=f, margin=1, flagged=True)
          for s in ("shipped_default", "strict") for f in FOLDS]
    text = render_markdown(sweep_report(ws, [0.5], model="base", commit=mp.CURRENT_COMMIT))
    assert mp.CURRENT_COMMIT in text
    assert text.index("strict") < text.index("shipped_default")
    assert "madd length" in text


# --- a fixture through the harness -------------------------------------------------------------------
def _fixture_items() -> list[DialItem]:
    clean = DialItem(
        key="clean", surah=2, ayah=80, start_word=1, checks=tuple(recited(words(1, 7))),
        margins={n: 0.1 for n in range(1, 8)},
        labels=(WordLabel(3, "correct", "owner_panel", 2.0),))
    planted = DialItem(
        key="planted", surah=2, ayah=80, start_word=1,
        checks=tuple(recited(words(1, 7, w3="تَمَسسنَ"))),  # a geminate decoded as a bare double
        margins={**{n: 0.1 for n in range(1, 8)}, 3: 6.0},
        labels=(WordLabel(3, "mistake", "planted", 1.0),))
    return [clean, planted]


@needs_harness
def test_dial_words_grade_every_fold_under_strict_and_the_shipped_default():
    ws = dial_words(_fixture_items(), HARNESS, model="base")
    assert {(w.scoring, w.fold) for w in ws} == {
        (s, f) for s in ("strict", "shipped_default") for f in FOLDS}
    assert {w.model for w in ws} == {"base"}
    assert {w.page for w in ws} == {12}
    assert len([w for w in ws if (w.scoring, w.fold) == ("strict", "none")]) == 14


@needs_harness
def test_the_fixtures_flags_are_the_harness_flags_and_the_dial_only_removes_them():
    ws = dial_words(_fixture_items(), HARNESS, model="base")
    flagged = {(w.item, w.word) for w in ws if (w.scoring, w.fold) == ("strict", "none") and w.flagged}
    assert flagged == {("planted", 3)}  # strict has no shaddah forgiveness; the shipped default does
    shipped = {(w.item, w.word) for w in ws if (w.scoring, w.fold) == ("shipped_default", "none") and w.flagged}
    assert shipped == set()
    rows = sweep_rows(ws, [-math.inf, 1.0, 6.0])
    strict = {t: _row(rows, scoring="strict", fold="none", tau=t) for t in (-math.inf, 1.0, 6.0)}
    assert [strict[t]["flags"] for t in strict] == [1, 1, 0]
    assert strict[1.0]["catches"]["planted"] == {
        "mistakes": 1, "caught": 1, "mistake_weight": 1.0, "caught_weight": 1.0}
    assert strict[-math.inf]["pages"] == 1
