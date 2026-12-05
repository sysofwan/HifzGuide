"""Tests for the owner's blind listen of planted dropped vowels (#343).

Admission of the plants is the owner's blind listen, in the existing session page
(:mod:`tadabur.tashkeel_audit_ui` ``--edit-check``): the page needs a worklist of truth-site
skeletons and the words of their references, and the session's fetch needs to know where the
items were rendered. These tests pin what the worklist may and may not show, and the
parameterised audio remote. Verdicts are committed later, after the sitting.
"""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from tadabur import listening_session, tashkeel_audit_ui
from tadabur.edit_check import EDIT_AUDIO_REMOTE, load_edit_check
from tadabur.listening_session import TASHKEEL_MODE
from tadabur.planted_edits import blind_check, blind_check_words
from tadabur.planted_fixtures import FATHA, REFERENCE, fixture_text, plant_items
from tadabur.tashkeel_audit_ui import SessionState, choices
from tadabur.truth_sites import HARAKA_CHARS, PENDING, SYNTHETIC_EDIT, load_truth_sites, write_truth_sites

#: Four clips of two plants each: sixteen items in the worklist.
CLIPS = [("a.wav", 7, 2), ("b.wav", 8, 4), ("c.wav", 9, 6), ("d.wav", 10, 8)]


def _all_items() -> list[dict]:
    return [item for name, reciter, site in CLIPS for item in
            plant_items(name, reciter=reciter, site=site)
            + plant_items(name, reciter=reciter, site=site + 2)]


def _by_output(items: list[dict]) -> dict[str, dict]:
    return {item["output"]["audio_filename"]: item for item in items}


def test_every_item_is_one_pending_whole_file_row_that_asks_the_mark_on_the_source_carrier():
    items = _all_items()
    sites = blind_check(items)
    by_output = _by_output(items)
    assert len(sites) == len(items) == 16
    mark = next(name for name, char in HARAKA_CHARS.items() if char == FATHA)
    for site in sites:
        item = by_output[site.audio_filename]
        assert (site.source, site.heard) == (SYNTHETIC_EDIT, PENDING)
        assert (site.start_sample, site.end_sample) == (0, item["output"]["num_samples"])
        assert site.audio_sha256 == item["output"]["audio_sha256"]
        assert site.surah_ayah == item["source"]["surah_ayah"]
        assert site.reference == REFERENCE  # the source's, for the plant and the decoy alike
        assert site.reference_index == item["reference_index"]
        assert site.mark == site.prescribed == mark


def test_the_worklist_is_a_valid_truth_site_file(tmp_path):
    sites = blind_check(_all_items())
    write_truth_sites(sites, tmp_path / "blind_check.jsonl")
    assert load_truth_sites(tmp_path / "blind_check.jsonl") == sites


def test_nothing_on_a_row_tells_a_plant_from_its_decoy():
    items = _all_items()
    sites = blind_check(items)
    by_output = _by_output(items)
    for site in sites:
        item = by_output[site.audio_filename]
        shown = json.dumps(asdict(site), ensure_ascii=False)
        names = site.site_id.split(":", 1)[1] + site.audio_filename
        for secret in (item["pair_id"], item["item_id"], item["source"]["audio_filename"]):
            assert secret not in shown
        for secret in (item["role"], "plant", "decoy", "sukun", "unchanged"):
            assert secret not in names
    rows = {}
    for site in sites:
        item = by_output[site.audio_filename]
        rows.setdefault(item["pair_id"], {})[item["role"]] = (
            site.reference, site.reference_index, site.mark, site.prescribed, site.surah_ayah)
    assert all(len(set(pair.values())) == 1 for pair in rows.values())


def test_a_plant_and_its_decoy_are_never_heard_within_two_items_of_each_other():
    items = _all_items()
    by_output = _by_output(items)
    positions: dict[str, list[int]] = {}
    for position, site in enumerate(blind_check(items)):
        positions.setdefault(by_output[site.audio_filename]["pair_id"], []).append(position)
    assert len(positions) == 8
    for pair_id, (first, second) in positions.items():
        assert abs(first - second) >= 3, pair_id


def test_the_order_is_fixed_by_the_items_and_not_by_the_order_they_are_given_in():
    items = _all_items()
    assert blind_check(items) == blind_check(items)
    assert blind_check(items) == blind_check(list(reversed(items)))


def test_the_words_of_the_references_let_the_session_load_the_worklist(tmp_path):
    items = _all_items()
    words = blind_check_words(items)
    assert words == {"2:2": {"reference": REFERENCE, "word_offsets": [0, len(REFERENCE)]}}
    write_truth_sites(blind_check(items), tmp_path / "blind_check.jsonl")
    (tmp_path / "words.json").write_text(json.dumps({"ayahs": words}), encoding="utf-8")
    rows = load_edit_check(tmp_path / "blind_check.jsonl", tmp_path / "words.json")
    assert len(rows) == 16
    assert {row.mode for row in rows} == {TASHKEEL_MODE}
    assert {row.word_offsets for row in rows} == {(0, len(REFERENCE))}
    assert choices(rows[0]) == ("fatha", "damma", "kasra", "sukun", "unclear")


# --- the page's queue: the worklist's gap must survive it ------------------------------------


def _written(tmp_path, items) -> tuple:
    worklist = tmp_path / "blind_check.jsonl"
    write_truth_sites(blind_check(items), worklist)
    words = tmp_path / "words.json"
    words.write_text(json.dumps({"ayahs": blind_check_words(items)}), encoding="utf-8")
    (tmp_path / "session.jsonl").write_text("", encoding="utf-8")
    return worklist, words


def _served(tmp_path, items, keep_item_order: bool):
    """The queue the page actually serves for a planted worklist, audio left unverified."""
    worklist, words = _written(tmp_path, items)
    return SessionState.load(tmp_path / "session.jsonl", tmp_path / "verdicts.jsonl",
                             tmp_path, {}, edit_check=worklist, edit_words=words,
                             keep_item_order=keep_item_order, edit_text_of=fixture_text)


def test_the_page_serves_the_worklists_own_order(tmp_path, monkeypatch):
    """The page's seeded shuffle would put a plant beside its decoy wherever it liked; told to
    keep the order, the served queue is the worklist's, and every pair stays two items apart."""
    monkeypatch.setattr(tashkeel_audit_ui, "verify_edit_check_audio", lambda *_: None)
    items = _all_items()
    served = _served(tmp_path, items, keep_item_order=True)
    assert [row.site.site_id for row in served.rows] == [
        site.site_id for site in blind_check(items)]
    by_output = _by_output(items)
    positions: dict[str, list[int]] = {}
    for position, row in enumerate(served.rows):
        positions.setdefault(by_output[row.site.audio_filename]["pair_id"], []).append(position)
    assert len(positions) == 8
    assert all(abs(first - second) >= 3 for first, second in positions.values())


def test_the_page_refuses_a_planted_worklist_it_would_reshuffle(tmp_path, monkeypatch):
    """Without the opt-in the items are shuffled, and the owner's admission would be blind in
    name only: the page refuses instead of serving it."""
    monkeypatch.setattr(tashkeel_audit_ui, "verify_edit_check_audio", lambda *_: None)
    with pytest.raises(ValueError, match="worklist order"):
        _served(tmp_path, _all_items(), keep_item_order=False)


def test_a_worklist_of_fewer_than_three_pairs_is_refused_for_its_gap():
    two_pairs = (plant_items("a.wav", reciter=7, site=2)
                 + plant_items("a.wav", reciter=7, site=4))
    assert len({item["pair_id"] for item in two_pairs}) == 2
    with pytest.raises(ValueError, match="three pairs"):
        blind_check(two_pairs)


# --- fetching the items from where they were rendered -----------------------------------------


def test_the_session_fetch_takes_the_edit_check_worklist_words_and_remote_as_options(
    tmp_path, monkeypatch
):
    items = _all_items()
    write_truth_sites(blind_check(items), tmp_path / "blind_check.jsonl")
    (tmp_path / "words.json").write_text(
        json.dumps({"ayahs": blind_check_words(items)}), encoding="utf-8")
    (tmp_path / "session.jsonl").write_text("", encoding="utf-8")
    calls = []
    monkeypatch.setattr(listening_session, "fetch", lambda rows, edit_items, *args, **kwargs:
                        calls.append((edit_items, kwargs.get("sources"))))
    monkeypatch.setattr(listening_session, "load_staged_clips", lambda: {})
    base = ["listening_session", "fetch", "--audio-dir", str(tmp_path / "audio"),
            "--worklist", str(tmp_path / "session.jsonl"),
            "--edit-check", str(tmp_path / "blind_check.jsonl"),
            "--edit-words", str(tmp_path / "words.json")]

    monkeypatch.setattr("sys.argv", [*base, "--edit-remote", "/root/scratch/issue-343/audio"])
    listening_session.main()
    ((fetched, sources),) = calls
    assert len(fetched) == 16 and sources == {"edit_check": "/root/scratch/issue-343/audio"}


def test_the_default_edit_check_remote_is_the_one_88_s_items_sit_on(tmp_path, monkeypatch):
    assert EDIT_AUDIO_REMOTE == "/root/scratch/issue-117/stage/edits/audio"
    (tmp_path / "session.jsonl").write_text("", encoding="utf-8")
    calls = []
    monkeypatch.setattr(listening_session, "fetch", lambda rows, edit_items, *args, **kwargs:
                        calls.append(kwargs.get("sources")))
    monkeypatch.setattr(listening_session, "load_staged_clips", lambda: {})
    monkeypatch.setattr("sys.argv", ["listening_session", "fetch", "--audio-dir",
                                     str(tmp_path / "audio"), "--worklist",
                                     str(tmp_path / "session.jsonl")])
    listening_session.main()
    ((sources,),) = [(c,) for c in calls]
    assert (sources or {}).get("edit_check", EDIT_AUDIO_REMOTE) == EDIT_AUDIO_REMOTE
