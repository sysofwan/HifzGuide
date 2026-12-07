"""``truth_panel.reference_from_ident``: the one public provider of a clip's realized reference (#342 PR a).

Committed before the code and **locked**: later turns may add tests but never weaken or rewrite
these. The truth panel's draw builds a clip's reference inside ``_look_inputs`` (a closure over the
fresh ident tree); the #342 labeller driver needs the same reference for training rows, and architect
r9 R5 forbids a copy. ``reference_from_ident(facts) -> (reference, offsets, tanween)`` takes one
identification record (a Mapping with ``assigned_label``, ``word_from``, ``word_to`` and
``straddles``; the span is 1-based and inclusive, ``test_truth_panel_window.py``) and is what the
panel's own provider returns for the same record. A record with no single-ayah reference (no label or
span, a straddle, a span outside the ayah) or words the phonetizer refuses is an
``UnphraseableRow`` -- the driver counts it as ``phonetizer_fallback`` or ``not_identified`` -- and a
refusal happens before the phonetizer sees a word.
"""

from __future__ import annotations

import pytest

from tadabur import truth_panel
from tadabur import truth_panel_fixtures as fx
from tadabur import waqf_segments
from tadabur.test_truth_panel_window import STUB_WORDS, _provider, _stub_provider_inputs

FACTS = {"assigned_label": "2:155", "word_from": 3, "word_to": 7, "straddles": False}


def test_the_reference_is_the_phonetizers_for_the_spans_words_and_tanween(monkeypatch):
    asked = _stub_provider_inputs(monkeypatch)

    reference, offsets, tanween = truth_panel.reference_from_ident(FACTS)

    assert (reference, offsets) == (fx.REFERENCE, list(fx.OFFSETS))
    assert asked == [["w3", "w4", "w5", "w6", "w7"]]
    assert tanween == [2, 3, 4, 5, 6]


def test_it_is_what_the_panels_own_provider_returns(tmp_path, monkeypatch):
    _stub_provider_inputs(monkeypatch)
    reference_of, row = _provider(tmp_path, word_from=3, word_to=7)

    assert reference_of(row) == truth_panel.reference_from_ident(FACTS)


@pytest.mark.parametrize("facts", [
    {**FACTS, "assigned_label": None},
    {**FACTS, "word_from": None},
    {**FACTS, "word_to": None},
    {**FACTS, "straddles": True},
    {**FACTS, "word_from": 0},
    {**FACTS, "word_to": len(STUB_WORDS) + 1},
    {**FACTS, "word_from": 5, "word_to": 3},
], ids=["no-label", "no-start", "no-end", "straddles", "zero-based", "past-the-ayah", "reversed"])
def test_a_record_without_a_single_ayah_reference_is_unphraseable_before_any_phonetizing(
        monkeypatch, facts):
    asked = _stub_provider_inputs(monkeypatch)

    with pytest.raises(truth_panel.UnphraseableRow):
        truth_panel.reference_from_ident(facts)
    assert asked == []


@pytest.mark.parametrize("error", [KeyError("x"), IndexError("x"), ValueError("x")])
def test_words_the_phonetizer_refuses_are_unphraseable(monkeypatch, error):
    _stub_provider_inputs(monkeypatch)

    def refuse(words):
        raise error

    monkeypatch.setattr(waqf_segments, "hafs_segment_reference", lambda: refuse)

    with pytest.raises(truth_panel.UnphraseableRow):
        truth_panel.reference_from_ident(FACTS)
