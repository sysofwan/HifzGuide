"""Tests for the text the planted-edit blind page shows (#343, after #340).

The owner asked that the blind listen show the item's Uthmani words with every tashkeel
stripped, as the truth panel does (:func:`tadabur.truth_panel_worklist.panel_text`), not the
phonetizer's reference: the question is the same, which mark was heard on the carrier, so the
text must stay blind. Only the planted check's items get this text; #88's edit check keeps its
masked reference (``test_tashkeel_audit_ui.py``). The committed worklist and its words do not
change: the text is resolved when the page loads.
"""

from __future__ import annotations

import bisect
import json
import unicodedata
from dataclasses import replace

import pytest

from tadabur import edit_check, tashkeel_audit_ui
from tadabur.edit_check import EditCheckSite, load_edit_check
from tadabur.planted_edits import (
    PLANTS_PATH,
    WORDS_PATH,
    WORKLIST_PATH,
    blind_check,
    blind_check_words,
    opaque_id,
    read_items,
)
from tadabur.planted_fixtures import fixture_text, plant_items
from tadabur.tashkeel_audit_ui import SessionState
from tadabur.truth_panel_worklist import PanelText, without_tashkeel
from tadabur.truth_sites import load_truth_sites, write_truth_sites

#: Characters that exist only in the phonetizer's reference: ghunna, idgham and qalqala
#: spellings and the madd letters it spells as ۥ ۦ.
PHONEME_ONLY = set("ں۾ڇۥۦ")
#: Four clips of two plants each, as :mod:`test_plant_blind_page` builds them.
CLIPS = [("a.wav", 7, 2), ("b.wav", 8, 4), ("c.wav", 9, 6), ("d.wav", 10, 8)]


def _fixture_items() -> list[dict]:
    return [item for name, reciter, site in CLIPS for item in
            plant_items(name, reciter=reciter, site=site)
            + plant_items(name, reciter=reciter, site=site + 2)]


def _mn(text: str) -> list[str]:
    return [char for char in text if unicodedata.category(char) == "Mn"]


def _shown(view: dict) -> str:
    return view["before"] + view["carrier"] + view["after"]


def _state(tmp_path, monkeypatch, worklist, words, **load_args) -> SessionState:
    """The page's state for a planted worklist, audio left unverified."""
    monkeypatch.setattr(tashkeel_audit_ui, "verify_edit_check_audio", lambda *_: None)
    (tmp_path / "session.jsonl").write_text("", encoding="utf-8")
    return SessionState.load(tmp_path / "session.jsonl", tmp_path / "verdicts.jsonl", tmp_path,
                             {}, edit_check=worklist, edit_words=words, **load_args)


def _fixture_state(tmp_path, monkeypatch, items, provider=fixture_text) -> SessionState:
    worklist = tmp_path / "blind_check.jsonl"
    write_truth_sites(blind_check(items), worklist)
    words = tmp_path / "words.json"
    words.write_text(json.dumps({"ayahs": blind_check_words(items)}), encoding="utf-8")
    return _state(tmp_path, monkeypatch, worklist, words, keep_item_order=True,
                  edit_text_of=provider)


# --- the page shows each item's text, not its reference (synthetic items) ----------------


def test_a_planted_item_is_shown_as_its_providers_text_with_the_carrier_letter_marked(
    tmp_path, monkeypatch
):
    items = _fixture_items()
    state = _fixture_state(tmp_path, monkeypatch, items)
    assert len(state.rows) == 16
    for row, view in zip(state.rows, state.payload()["sites"]):
        reference, index = row.site.reference, row.site.reference_index
        assert view["carrier"] == reference[index]  # the carrier letter, not its haraka
        assert _shown(view) == without_tashkeel(reference)
        assert view["before"] == without_tashkeel(reference[:index])
        assert view["choices"] == ["fatha", "damma", "kasra", "sukun", "unclear"]


def test_the_provider_is_asked_once_per_planted_item_with_the_item(tmp_path, monkeypatch):
    asked = []

    def provider(item):
        asked.append(item)
        return fixture_text(item)

    state = _fixture_state(tmp_path, monkeypatch, _fixture_items(), provider)
    assert [item.site.site_id for item in asked] == [row.site.site_id for row in state.rows]
    assert all(isinstance(item, EditCheckSite) for item in asked)


def test_no_phoneme_reference_and_no_mark_reaches_the_planted_page(tmp_path, monkeypatch):
    state = _fixture_state(tmp_path, monkeypatch, _fixture_items())
    body = json.dumps(state.payload(), ensure_ascii=False)
    assert not _mn(body)
    assert not set(body) & PHONEME_ONLY
    for row in state.rows:
        assert row.site.reference not in body


def test_a_plant_and_its_decoy_reach_the_page_identically(tmp_path, monkeypatch):
    items = _fixture_items()
    state = _fixture_state(tmp_path, monkeypatch, items)
    pair_of = {item["output"]["audio_filename"]: item["pair_id"] for item in items}
    views: dict[str, list[dict]] = {}
    for row, view in zip(state.rows, state.payload()["sites"]):
        views.setdefault(pair_of[row.site.audio_filename], []).append({**view, "key": None})
    assert len(views) == 8
    for first, second in views.values():
        assert first == second


def test_an_edit_check_item_outside_the_planted_stratum_keeps_its_masked_reference(
    tmp_path, monkeypatch
):
    """#88's check is not asked for text: its items are shown as before, and the page never
    calls the provider for them."""
    items = _fixture_items()
    worklist = tmp_path / "blind_check.jsonl"
    write_truth_sites([replace(site, stratum="synthetic_edit:blind_check")
                       for site in blind_check(items)], worklist)
    words = tmp_path / "words.json"
    words.write_text(json.dumps({"ayahs": blind_check_words(items)}), encoding="utf-8")

    def refuse(item):
        raise AssertionError(f"{item.site.site_id} is not a planted item")

    state = _state(tmp_path, monkeypatch, worklist, words, edit_text_of=refuse)
    assert len(state.payload()["sites"]) == 16


# --- the committed worklist, with the real phonetizer ------------------------------------


def _real_state(tmp_path, monkeypatch) -> SessionState:
    pytest.importorskip("quran_transcript")
    return _state(tmp_path, monkeypatch, WORKLIST_PATH, WORDS_PATH, keep_item_order=True)


def test_the_committed_worklist_and_words_are_what_the_manifest_draws_byte_for_byte(tmp_path):
    """The text is resolved at page load, so the committed artifacts do not change: the eval
    sitting's 232 items, in the worklist's order, with the words of their ayat."""
    eval_items = [item for item in read_items(PLANTS_PATH) if item["split"] == "eval"]
    assert len(eval_items) == 232 and len({item["pair_id"] for item in eval_items}) == 116
    drawn = blind_check(eval_items)
    assert drawn == blind_check(eval_items) == load_truth_sites(WORKLIST_PATH)
    written = tmp_path / "blind_check.jsonl"
    write_truth_sites(drawn, written)
    assert written.read_bytes() == WORKLIST_PATH.read_bytes()
    record = json.loads(WORDS_PATH.read_text(encoding="utf-8"))
    assert record["ayahs"] == blind_check_words(eval_items)
    assert WORDS_PATH.read_text(encoding="utf-8") == json.dumps(
        record, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def test_edit_text_is_the_ayahs_unvocalized_uthmani_words_and_the_carrier_in_its_word():
    """12:7's item with its carrier at reference index 35: the ت of the fifth word, which
    is word 4 counted from zero (an off-by-one here would mark the neighbour)."""
    pytest.importorskip("quran_transcript")
    row = next(row for row in load_edit_check(WORKLIST_PATH, WORDS_PATH)
               if row.site.site_id == "synthetic_edit:5066a46471fc32493c0a")
    assert row.site.surah_ayah == "12:7" and row.site.reference_index == 35

    text = edit_check.edit_text(row)

    assert text == PanelText(
        ("لقد", "كان", "فى", "يوسف", "وإخوته", "ءايت", "للسائلين"), (4, 4))
    assert text.words[4][4] == "ت"


def test_every_committed_item_is_served_as_its_ayahs_text_marked_at_its_own_word(
    tmp_path, monkeypatch
):
    from tadabur.waqf_segments import uthmani_words

    state = _real_state(tmp_path, monkeypatch)
    views = state.payload()["sites"]
    assert len(views) == 232
    for row, view in zip(state.rows, views):
        where = row.site.site_id
        ayah = [without_tashkeel(word) for word in uthmani_words(row.site.surah_ayah)]
        assert _shown(view).split(" ") == ayah, where
        # The word the site sits in, counted from zero in the reference's own word offsets,
        # is the word the carrier is marked in: as many words before it as that index.
        word = bisect.bisect_right(row.word_offsets, row.site.reference_index) - 1
        assert view["before"].count(" ") == word, where
        assert len(view["carrier"]) == 1 and view["carrier"] != " ", where
        assert view["choices"] == ["fatha", "damma", "kasra", "sukun", "unclear"], where


def test_the_committed_page_carries_no_mark_and_no_phoneme_reference(tmp_path, monkeypatch):
    state = _real_state(tmp_path, monkeypatch)
    body = json.dumps(state.payload(), ensure_ascii=False)
    assert not _mn(body)
    assert not "".join(char for char in body if "ۖ" <= char <= "ۭ")
    assert not set(body) & PHONEME_ONLY
    for row in state.rows:
        assert row.site.reference not in body


def test_every_committed_plant_and_its_decoy_reach_the_page_identically(tmp_path, monkeypatch):
    state = _real_state(tmp_path, monkeypatch)
    pair_of = {item["output"]["audio_filename"]: item["pair_id"]
               for item in read_items(PLANTS_PATH) if item["split"] == "eval"}
    views: dict[str, list[dict]] = {}
    for row, view in zip(state.rows, state.payload()["sites"]):
        views.setdefault(pair_of[row.site.audio_filename], []).append({**view, "key": None})
    assert len(views) == 116
    for pair in views.values():
        assert len(pair) == 2 and pair[0] == pair[1]


def test_the_manifest_ids_still_name_the_worklist_rows():
    """The eval half's items are the worklist's rows under their opaque ids."""
    by_id = {f"synthetic_edit:{opaque_id(item['item_id'])}"
             for item in read_items(PLANTS_PATH) if item["split"] == "eval"}
    assert by_id == {site.site_id for site in load_truth_sites(WORKLIST_PATH)}
