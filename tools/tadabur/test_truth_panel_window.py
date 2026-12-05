"""Acceptance tests for the truth panel's word window and its ``not_confirmed`` refusal (#340 fix).

Committed before the fix and **locked**: later turns may add tests but never weaken or rewrite
these. The first draw sliced the model's span as if it were 0-based, so every page window started one
word late. Pinned here:

* the span ``word_from..word_to`` of an ident fact is **1-based and inclusive**: the draw's reference
  provider (``truth_panel._look_inputs``'s ``reference_of``) phonetizes words
  ``[word_from - 1:word_to]`` of the label's ayah and slices the tanween list the same way. Pinned
  once on stubs (the exact words and tanween the provider asks for) and once on the real phonetizer
  for 2:155, the item ``274626d9`` of the first draw: span words 3-7 is ``من الخوف والجوع ونقص من``,
  not words 4-8;
* a span outside ``1..len(words)`` (or with ``word_from > word_to``) is an ``UnphraseableRow``, so one
  bad row costs the row and not the draw;
* a look row whose page ayah is the tlog filename the model did not confirm
  (``label_source == "filename"``) is skipped and counted as ``not_confirmed``. A ``both`` row whose
  recitation check failed (``id_floor_ok`` false) is still drawn: model and filename agree on the ayah.
"""

from __future__ import annotations

import json

import pytest

from tadabur import listening_session, tlog_fresh, truth_panel, waqf_segments
from tadabur import truth_panel_fixtures as fx
from tadabur.test_truth_panel_draw import _keyed, _run, _write_tree
from tadabur.tlog_index import sha256_file

LABEL = "2:155"
#: Eight stub words, so a span's words are told apart by position.
STUB_WORDS = [f"w{number}" for number in range(1, 9)]


def _provider(tmp_path, **ident_fields):
    """The draw's ``reference_of`` over one synthetic look row whose ident fact is ``ident_fields``."""
    row = fx.look_rows()[0]
    decodes_dir = _write_tree(tmp_path / "decodes", [
        _keyed(row, spans=fx.decodes()[fx.key(row)])], decoded=True)
    tree = decodes_dir / tlog_fresh.FRESH_ROLES[0] / "clean.jsonl.gz"
    ident_dir = _write_tree(tmp_path / "ident", [
        _keyed(row, assigned_label=LABEL, straddles=False, **ident_fields)],
        data_slices=[{"path": str(tree), "sha256": sha256_file(tree)}])
    _, reference_of, _ = truth_panel._look_inputs(decodes_dir, ident_dir, [row], {})
    return reference_of, row


def _stub_provider_inputs(monkeypatch) -> list[list[str]]:
    """Stub the phonetizer; return the list that records the words each realization was asked for."""
    asked: list[list[str]] = []

    def realized(words):
        asked.append(list(words))
        return fx.REFERENCE, list(fx.OFFSETS)

    monkeypatch.setattr(waqf_segments, "uthmani_words", lambda label: list(STUB_WORDS))
    monkeypatch.setattr(waqf_segments, "hafs_segment_reference", lambda: realized)
    monkeypatch.setattr(listening_session, "uthmani_tanween",
                        lambda: lambda label: list(range(len(STUB_WORDS))))
    return asked


# --- the span is 1-based and inclusive -----------------------------------------------------------


def test_the_span_is_one_based_for_the_words_and_the_tanween_slice(tmp_path, monkeypatch):
    asked = _stub_provider_inputs(monkeypatch)
    reference_of, row = _provider(tmp_path, word_from=3, word_to=7)

    _, _, tanween = reference_of(row)

    assert asked == [["w3", "w4", "w5", "w6", "w7"]]
    assert tanween == [2, 3, 4, 5, 6]  # the entries of words 3..7, 0-based positions 2..6


def test_a_span_of_the_first_and_last_word_covers_the_whole_ayah(tmp_path, monkeypatch):
    asked = _stub_provider_inputs(monkeypatch)
    reference_of, row = _provider(tmp_path, word_from=1, word_to=len(STUB_WORDS))

    _, _, tanween = reference_of(row)

    assert asked == [STUB_WORDS]
    assert tanween == list(range(len(STUB_WORDS)))


def test_a_one_word_span_is_that_word_alone(tmp_path, monkeypatch):
    asked = _stub_provider_inputs(monkeypatch)
    reference_of, row = _provider(tmp_path, word_from=8, word_to=8)

    _, _, tanween = reference_of(row)

    assert asked == [["w8"]]
    assert tanween == [7]


@pytest.mark.parametrize("word_from, word_to", [(0, 2), (1, 9), (5, 3), (9, 9)],
                         ids=["zero-based-start", "past-the-ayah", "reversed", "after-the-ayah"])
def test_a_span_outside_the_ayah_is_an_unphraseable_row(tmp_path, monkeypatch, word_from, word_to):
    asked = _stub_provider_inputs(monkeypatch)
    reference_of, row = _provider(tmp_path, word_from=word_from, word_to=word_to)

    with pytest.raises(truth_panel.UnphraseableRow):
        reference_of(row)
    assert asked == []  # refused before the phonetizer sees anything


def test_the_real_phonetizer_gets_span_words_three_to_seven_of_2_155(tmp_path):
    """The first draw's item ``274626d9``: the model's span was words 3-7, the page showed 4-8."""
    pytest.importorskip("hafs_phonetizer")
    words = waqf_segments.uthmani_words(LABEL)
    realized = waqf_segments.hafs_segment_reference()
    tanween_of = listening_session.uthmani_tanween()
    reference_of, row = _provider(tmp_path, word_from=3, word_to=7)

    reference, offsets, tanween = reference_of(row)

    expected, expected_offsets = realized(words[2:7])
    assert (reference, list(offsets)) == (expected, list(expected_offsets))
    assert reference != realized(words[3:8])[0]  # not the late window of the first draw
    assert len(offsets) - 1 == 5
    assert list(tanween) == tanween_of(LABEL)[2:7]


# --- the filename the model did not confirm is not the panel's ayah ---------------------------


def _fresh_with(tmp_path, **by_row: dict):
    """A synthetic fresh dir whose look rows carry the given field overrides, keyed ``row_<n>``."""
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    rows = fx.look_rows()
    for name, fields in by_row.items():
        rows[int(name.removeprefix("row_"))].update(fields)
    (fresh / "look.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8")
    return fresh


def _drawn_rows(manifest: dict) -> set[int]:
    return {item["row"] for item in manifest["items"]}


def test_a_row_whose_ayah_is_the_unconfirmed_filename_is_skipped_and_counted(tmp_path):
    fresh = _fresh_with(tmp_path, row_0={"label_source": "filename"},
                        row_1={"label_source": "filename", "id_floor_ok": False})

    manifest = _run(tmp_path, fresh, allow_synthetic=True,
                    sizes={"random": 0, "teacher_flagged": 500, "teacher_passed": 500})

    assert manifest["skipped"] == {"not_confirmed": 2}
    assert _drawn_rows(manifest).isdisjoint({0, 1})
    assert {2, 3} <= _drawn_rows(manifest)


def test_a_row_the_model_confirms_or_identifies_is_drawn_even_when_its_recitation_check_failed(
        tmp_path):
    fresh = _fresh_with(tmp_path, row_4={"label_source": "both", "id_floor_ok": False},
                        row_5={"label_source": "identified", "id_floor_ok": True})

    manifest = _run(tmp_path, fresh, allow_synthetic=True,
                    sizes={"random": 0, "teacher_flagged": 500, "teacher_passed": 500})

    assert manifest["skipped"] == {}
    assert {4, 5} <= _drawn_rows(manifest)


def test_the_unconfirmed_rows_never_reach_the_frame_the_strata_are_drawn_from(tmp_path):
    fresh = _fresh_with(tmp_path, row_0={"label_source": "filename"})

    manifest = _run(tmp_path, fresh, allow_synthetic=True,
                    sizes={"random": 0, "teacher_flagged": 500, "teacher_passed": 500})

    population = sum(stratum["population"] for name, stratum in manifest["strata"].items()
                     if name != "random")
    assert population == (fx.CLIPS - 1) * 4  # every clip but row 0 yields its four items
