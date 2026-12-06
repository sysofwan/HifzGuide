"""Acceptance tests for #338 phase 1: the readout's populations, shares and wording.

Committed before the implementation and **locked**: later turns may add tests but never weaken or
rewrite these. They pin, under architect r7 rulings 1, 2, 3, 5 and 6, how the sweep of
``training.confidence_dial_sweep`` and the runner of ``training.confidence_dial_run`` report the
fresh.look frame:

* a ``gating`` flag on ``DialItem`` / ``DialWord`` (default ``False``; the manifest item's
  ``"gating"``), so every row carries ``population``: ``"frame"`` (every word, the headline) and,
  only when some word is gating, ``"gating"`` (the gating words alone, with their own pages);
* a ``kept_share`` on every row: its flags over the same group's flags at τ = −∞ (``None`` when
  the harness flags nothing), the "share of flags kept";
* ``sweep_report(..., frame=)`` keeps the carve's skip summary in the report;
* the page says "flags per page (an upper bound on false flags)", marks catches "not yet
  measured (phase 2)" when no word is labelled, leads with the fold test at τ = −∞ in the code's
  fold names (never "FT0"–"FT3"), strict before the shipped default, whole frame before the
  gating subset;
* ``run`` reads a ``.json.gz`` manifest as ``training.confidence_dial_fresh.write_manifest``
  writes it and carries its ``frame`` into the report.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from muraja_harness.make_parity_fixtures import recited, words
from training import muraja_policy as mp
from training import truth_baseline
from training.confidence_dial_run import run
from training.confidence_dial_sweep import (
    DialItem,
    DialWord,
    manifest_items,
    render_markdown,
    sweep_report,
    sweep_rows,
)
from training.decoding import APP_CHECKS, SPANS, DecodeFingerprint

HARNESS = mp.Harness.locate(commit=mp.CURRENT_COMMIT)
needs_harness = pytest.mark.skipif(HARNESS is None, reason="the Muraja harness is not built here")
FOLDS = ("none", "rare_marks", "madd_collapse", "all")
FRAME = {"look_rows": 20, "items": 16, "gating_items": 6,
         "skipped": {"straddles": 2, "unphraseable": 1, "word_parity": 1}}
BASE_REF = truth_baseline.DEFAULT_MODELS["base"]


def _word(*, page=12, word=1, margin=0.0, flagged=False, gating=False, scoring="strict",
          fold="none", item="i") -> DialWord:
    extra = {"gating": True} if gating else {}  # the field is #338 phase 1's: only set when on
    return DialWord(model="base", scoring=scoring, fold=fold, item=item, page=page, word=word,
                    margin=margin, flagged=flagged, **extra)


def _row(rows, **where):
    (row,) = (r for r in rows if all(r[k] == v for k, v in where.items()))
    return row


def _every_cell(**over) -> list[DialWord]:
    return [_word(scoring=s, fold=f, margin=2.0, flagged=True, **over)
            for s in ("shipped_default", "strict") for f in FOLDS]


# --- populations and kept shares ---------------------------------------------------------------
def test_without_gating_words_every_row_is_the_frame_and_nothing_else():
    rows = sweep_rows([_word(margin=1.0, flagged=True)], [0.0])
    assert [row["population"] for row in rows] == ["frame"]


def test_the_frame_counts_every_word_and_the_gating_row_only_the_gating_ones():
    ws = [_word(page=12, word=1, margin=5.0, flagged=True, gating=True),
          _word(page=13, word=2, margin=5.0, flagged=True, gating=False),
          _word(page=13, word=3, margin=5.0, flagged=False, gating=False)]
    rows = sweep_rows(ws, [0.0])
    frame, gating = _row(rows, population="frame"), _row(rows, population="gating")
    assert (frame["flags"], frame["pages"], frame["flags_per_page"]) == (2, 2, 1.0)
    assert (gating["flags"], gating["pages"], gating["flags_per_page"]) == (1, 1, 1.0)


def test_a_gating_row_is_its_own_group_for_every_model_scoring_and_fold():
    rows = sweep_rows(_every_cell(gating=True), [0.0, 1.0])
    assert len(rows) == 2 * 4 * 2 * 2  # scoring x fold x tau x population
    assert {row["population"] for row in rows} == {"frame", "gating"}
    keys = [(r["model"], r["scoring"], r["fold"], r["population"], r["tau"]) for r in rows]
    assert len(set(keys)) == len(keys)


def test_kept_share_is_the_flags_over_the_flags_at_minus_infinity():
    ws = [_word(word=n, margin=float(n), flagged=True) for n in (1, 2, 3, 4)]
    rows = sweep_rows(ws, [-math.inf, 2.0, 4.0])
    assert [_row(rows, tau=tau)["kept_share"] for tau in (-math.inf, 2.0, 4.0)] == [1.0, 0.5, 0.0]


def test_the_kept_share_of_a_group_the_harness_never_flags_is_null_not_zero():
    rows = sweep_rows([_word(margin=9.0, flagged=False)], [-math.inf, 1.0])
    assert [row["kept_share"] for row in rows] == [None, None]


def test_the_gating_row_keeps_its_own_baseline():
    ws = [_word(word=1, margin=1.0, flagged=True, gating=True),
          _word(word=2, margin=9.0, flagged=True, gating=False),
          _word(word=3, margin=9.0, flagged=True, gating=False)]
    rows = sweep_rows(ws, [5.0])
    assert _row(rows, population="frame")["kept_share"] == pytest.approx(2 / 3)
    assert _row(rows, population="gating")["kept_share"] == 0.0


def test_the_kept_share_survives_the_no_floor_row_being_written_as_null():
    report = sweep_report(_every_cell(), [-math.inf, 1.0], model="base", commit=mp.CURRENT_COMMIT)
    strict = _row(report["rows"], scoring="strict", fold="none", tau=None)
    assert strict["kept_share"] == 1.0


# --- the manifest's gating flag and the carve's frame summary ----------------------------------
def _manifest_dict() -> dict:
    producer = {
        "model": "base", "model_ref": BASE_REF,
        "identity": {"model_ref": BASE_REF, "hub_revision": "0123456789abcdef" * 2 + "01234567"},
        "fingerprints": {
            "checks": DecodeFingerprint(BASE_REF, APP_CHECKS, "bf16", 1, "cuda", True).as_dict(),
            "posteriors": DecodeFingerprint(BASE_REF, SPANS, "bf16", 1, "cuda", True).as_dict(),
        },
    }
    return {"producer": producer, "frame": FRAME, "items": [
        {"key": "clean", "surah": 2, "ayah": 80, "start_word": 1, "gating": True,
         "checks": recited(words(1, 7)), "margins": {str(n): 0.1 for n in range(1, 8)},
         "audio_sha256": "0" * 64},
        {"key": "planted", "surah": 2, "ayah": 80, "start_word": 1, "gating": False,
         "checks": recited(words(1, 7, w3="تَمَسسنَ")),
         "margins": {**{str(n): 0.1 for n in range(1, 8)}, "3": 6.0},
         "audio_sha256": "1" * 64}]}


def test_the_manifests_gating_flag_reaches_the_dial_item_and_defaults_to_off():
    manifest = _manifest_dict()
    del manifest["items"][1]["gating"]
    assert [item.gating for item in manifest_items(manifest)] == [True, False]
    assert DialItem(key="k", surah=1, ayah=1, start_word=1, checks=(), margins={}).gating is False


def test_the_report_keeps_the_frames_skip_summary_and_none_when_there_is_none():
    ws = [_word(margin=1.0, flagged=True)]
    kept = sweep_report(ws, [0.0], model="base", commit=mp.CURRENT_COMMIT, frame=FRAME)
    assert kept["frame"] == FRAME
    assert "frame" not in sweep_report(ws, [0.0], model="base", commit=mp.CURRENT_COMMIT)


# --- the readout page --------------------------------------------------------------------------
def _page(**over) -> str:
    ws = _every_cell() + [replace(w, gating=True) for w in _every_cell()]
    return render_markdown(sweep_report(
        ws, [-math.inf, 1.0], model="base", commit=mp.CURRENT_COMMIT, frame=FRAME, **over))


def test_the_page_says_flags_per_page_an_upper_bound_on_false_flags():
    text = _page()
    assert "flags per page (an upper bound on false flags)" in text
    assert "est. unavailable" not in text  # exposure stays unset in phase 1


def test_the_page_marks_catches_as_not_yet_measured_until_phase_2():
    text = _page()
    assert "not yet measured" in text and "phase 2" in text


def test_the_page_never_uses_the_ft_labels_and_names_the_folds_in_code_names():
    text = _page()
    assert not any(f"FT{n}" in text for n in range(4))
    assert all(fold in text for fold in FOLDS)


def test_the_fold_test_leads_at_minus_infinity_strict_first_in_fold_order():
    text = _page()
    section = text.split("## Fold test", 1)[1].split("\n## ", 1)[0]
    assert "−∞" in section
    assert section.index("strict") < section.index("shipped_default")
    strict_part = section.split("shipped_default", 1)[0]
    positions = [strict_part.index(fold) for fold in FOLDS]
    assert positions == sorted(positions)
    assert text.index("## Fold test") < text.index("## strict")


def test_the_page_leads_with_the_whole_frame_then_the_gating_subset():
    text = _page()
    assert text.index("whole frame") < text.index("gating subset")


def test_the_page_counts_the_skips_per_reason():
    text = _page()
    assert all(reason in text for reason in FRAME["skipped"])
    assert "16" in text and "20" in text  # the items kept of the look rows


def test_a_page_without_a_frame_still_renders():
    ws = _every_cell()
    assert "# Confidence dial" in render_markdown(
        sweep_report(ws, [0.0], model="base", commit=mp.CURRENT_COMMIT))


# --- the runner reads the committed .json.gz ---------------------------------------------------
def test_a_gz_manifest_of_another_baseline_is_refused_before_the_harness_opens(tmp_path):
    from training.confidence_dial_fresh import write_manifest  # the module is #338's new carve

    path = write_manifest(_manifest_dict(), tmp_path / "base.json.gz")
    with pytest.raises(ValueError, match="produced by 'base'"):
        run(path, model="h448", out=tmp_path / "report.json")


@needs_harness
def test_the_runner_grades_a_gz_manifest_by_population_and_keeps_its_frame(tmp_path):
    from training.confidence_dial_fresh import write_manifest

    path = write_manifest(_manifest_dict(), tmp_path / "base.json.gz")
    report = run(path, model="base", out=tmp_path / "report.json", taus=(-math.inf, 1.0, 6.0))
    assert report["frame"] == FRAME
    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8")) == report
    frame = _row(report["rows"], scoring="strict", fold="none", population="frame", tau=None)
    assert (frame["flags"], frame["pages"], frame["kept_share"]) == (1, 1, 1.0)
    gating = _row(report["rows"], scoring="strict", fold="none", population="gating", tau=None)
    assert (gating["flags"], gating["kept_share"]) == (0, None)  # only the clean item is gating
    assert _row(report["rows"], scoring="strict", fold="none", population="frame",
                tau=6.0)["kept_share"] == 0.0  # 6.0 is not above 6.0
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "not yet measured" in text
