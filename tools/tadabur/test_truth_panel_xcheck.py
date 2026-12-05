"""Evidence rendering for the #340 cross-check when a model matches no ayah (review R1.2).

An empty decode is a valid result: :func:`tadabur.tlog_ident.identify` returns a matchless
identification with ``score=None`` and ``class_label=None``. The evidence writer used to format
that score as a float and crashed after the decodes had already been run, so an answered clip a
model heard nothing in could not be written up.
"""

from __future__ import annotations

from tadabur import tlog_ident, truth_panel_xcheck

ITEM = "0" * 16
HEALTHY = {"class_label": "1:1", "score": 0.9, "floor_ok": True, "decode": "اب"}
HEALTHY_ALIGNMENT = {"similarity": 1.0, "lead": 0.0, "tail": 0.0, "words_missing": [],
                     "site_present": True}


class _Database:
    """The one lookup :func:`truth_panel_xcheck.verdict` makes for a numeric match."""

    def text_class(self, surah: int, ayah: int) -> int:
        return 7


def _unmatched() -> tuple[dict, dict]:
    """A model that matched no ayah, and its alignment against an empty decode."""
    model = truth_panel_xcheck._new_identification(
        tlog_ident.identify("", database=None), None)
    alignment = truth_panel_xcheck.reference_alignment("اب", "", ())
    return {**model, "alignment": alignment, "decode": ""}, alignment


def _row(base: dict, h448: dict) -> dict:
    return {
        "item_id": ITEM,
        "owner": {"heard": "fatha", "note": ""},
        "surah_ayah": "1:1",
        "label_source": "both",
        "filename_label": "1:1",
        "page_text": {"before": "", "carrier": "ا", "after": "ب"},
        "reference": "اب",
        "base": base,
        "h448": h448,
        "base_verdict": truth_panel_xcheck.verdict(
            base, 7, _Database(), base["alignment"]),
        "h448_verdict": truth_panel_xcheck.verdict(
            h448, 7, None if h448["score"] is None else _Database(), h448["alignment"]),
        "overall": "no",
    }


def test_evidence_renders_an_h448_that_matched_no_ayah():
    unmatched, _ = _unmatched()
    healthy = {**HEALTHY, "alignment": HEALTHY_ALIGNMENT}
    assert unmatched["class_label"] is None and unmatched["score"] is None

    markdown = truth_panel_xcheck._markdown({}, {}, [_row(healthy, unmatched)])

    assert "- Base teacher: best 1:1 (score 0.900), floor pass;" in markdown
    assert "- h448: no ayah match, floor FAIL;" in markdown
    assert "h448 verdict: **unclear** — the model produced no ayah match" in markdown


def test_evidence_renders_a_base_teacher_that_matched_no_ayah():
    unmatched, _ = _unmatched()
    healthy = {**HEALTHY, "alignment": HEALTHY_ALIGNMENT}

    markdown = truth_panel_xcheck._markdown({}, {}, [_row(unmatched, healthy)])

    assert "- Base teacher: no ayah match, floor FAIL;" in markdown
    assert "- h448: best 1:1 (score 0.900), floor pass;" in markdown
