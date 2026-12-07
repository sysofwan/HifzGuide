"""Regression tests for the r1 self-check findings on #341.

The capture page must name the site's letter (two sites can share a phrase and even a word),
a take needs an explicit keep or redo, and concurrent saves must not corrupt the log.
"""

from __future__ import annotations

import json
import threading
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import quote

import pytest

from tadabur.audit_http import serve
from tadabur.deliberate_sites import read_sites, worklist
from tadabur.deliberate_takes import TakeStore, verify_sums
from tadabur.deliberate_takes_ui import DeliberateHandler, DeliberateSession

from .test_counterfactual_record_ui import browser_wav

SITES_PATH = Path(__file__).parent / "deliberate_takes" / "sites.jsonl"


def _sites(*site_ids: str):
    by_id = {site.site_id: site for site in read_sites(SITES_PATH)}
    return [by_id[site_id] for site_id in site_ids]


def test_two_sites_in_one_phrase_name_different_letters():
    # Each pair shares the phrase and the highlighted word; only the site letter tells the
    # two drop takes apart.
    for first_id, second_id in (
        ("mid_word:68:50:29", "mid_word:68:50:25"),
        ("mid_word:74:19:4", "mid_word:74:19:2"),
        ("mid_word:93:8:6", "final_wasl:93:8:8"),
    ):
        first, second = _sites(first_id, second_id)
        assert (first.words, first.word_index) == (second.words, second.word_index)
        assert (first.site_word, first.site_index) != (second.site_word, second.site_index)
        assert first.site_char != second.site_char
        assert first.site_word[first.site_index] == first.site_char != ""


def test_the_page_entry_carries_the_letter_so_two_sites_differ(tmp_path):
    session = DeliberateSession(
        worklist(_sites("mid_word:68:50:29", "mid_word:68:50:25")),
        TakeStore(tmp_path / "takes"))
    entries = session.state()["worklist"]
    first, second = entries[0], entries[2]  # positions 0 and 1 of the mid-word stratum
    assert (first["words"], first["word_index"]) == (second["words"], second["word_index"])
    assert (first["site_word"], first["site_index"]) != (second["site_word"], second["site_index"])
    assert first["site_char"] != second["site_char"]


def test_concurrent_keeps_store_exactly_one_take(tmp_path):
    store = TakeStore(tmp_path / "takes")
    returned: list[dict] = []
    errors: list[ValueError] = []

    def save() -> None:
        try:
            returned.append(store.save_take("mid_word:2:255:7", "correct", 1, "mic",
                                            browser_wav(1.0), True))
        except ValueError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=save) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    rows = store.rows()
    assert len(rows) == 1 and rows[0]["kept"] is True and rows[0]["take_n"] == 1
    # Identical replays resolve to the one row that landed; none may write a second take.
    assert errors == []
    assert {row["audio_filename"] for row in returned} == {rows[0]["audio_filename"]}
    assert len(list((tmp_path / "takes").glob("*.wav"))) == 1


@pytest.fixture
def capture(tmp_path):
    site = _sites("mid_word:68:50:29")[0]
    session = DeliberateSession(worklist([site]), TakeStore(tmp_path / "takes"))
    server = serve(DeliberateHandler, session, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    connection = HTTPConnection("127.0.0.1", server.server_address[1])
    yield connection, session
    connection.close()
    server.shutdown()
    server.server_close()


def _post(connection: HTTPConnection, query: str, data: bytes | None = None):
    site_id, intent = "mid_word:68:50:29", "correct"
    body = browser_wav(1.0) if data is None else data
    connection.request("POST", f"/api/take/{quote(site_id, safe='')}/{intent}{query}", body=body)
    response = connection.getresponse()
    return response.status, json.loads(response.read())


@pytest.mark.parametrize("query", ["", "?kept=", "?kept=yes", "?kept=1", "?kept=True"])
def test_a_take_needs_an_explicit_keep_or_redo(capture, query):
    connection, session = capture
    status, reply = _post(connection, query)
    assert status == 400 and reply["error"]
    assert session.store.rows() == []


def test_a_redo_is_sent_as_false_and_is_not_kept(capture):
    connection, session = capture
    status, reply = _post(connection, "?device=mic&kept=false")
    assert status == 200 and reply["row"]["kept"] is False
    assert reply["progress"] == {"takes": 2, "kept": 0}


@pytest.fixture
def lost_keep_sums(tmp_path, monkeypatch):
    """A keep whose row and audio landed but whose ``SHA256SUMS`` write was lost."""
    store = TakeStore(tmp_path / "takes")
    original = TakeStore._refresh_sums
    calls = {"n": 0}

    def flaky(self):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("No space left on device")
        return original(self)

    monkeypatch.setattr(TakeStore, "_refresh_sums", flaky)
    with pytest.raises(OSError):
        store.save_take("mid_word:2:255:7", "correct", 1, "mic", browser_wav(1.0), True)
    return store


def test_an_identical_keep_retry_completes_a_lost_checksum_write(lost_keep_sums):
    store = lost_keep_sums
    row = store.save_take("mid_word:2:255:7", "correct", 1, "mic", browser_wav(1.0), True)
    assert (row["take_n"], row["kept"]) == (1, True)
    assert verify_sums(store.out_dir) == []
    assert len(store.rows()) == 1


def test_a_redo_is_refused_once_the_kept_row_landed(lost_keep_sums):
    store = lost_keep_sums
    with pytest.raises(ValueError, match="already kept"):
        store.save_take("mid_word:2:255:7", "correct", 1, "mic", browser_wav(1.0), False)
    # The sums are repaired from the log, but the persisted keep is not overridden.
    assert verify_sums(store.out_dir) == []
    assert [row["kept"] for row in store.rows()] == [True]


def test_a_changed_take_is_refused_once_the_kept_row_landed(lost_keep_sums):
    store = lost_keep_sums
    with pytest.raises(ValueError, match="already kept"):
        store.save_take("mid_word:2:255:7", "correct", 1, "other mic", browser_wav(2.0), True)
    assert verify_sums(store.out_dir) == []
    assert len(store.rows()) == 1


def test_a_restart_repairs_a_lost_checksum_write_from_the_log(tmp_path, monkeypatch):
    store = TakeStore(tmp_path / "takes")
    data = browser_wav(1.0)

    def broken(self):
        raise OSError("No space left on device")

    monkeypatch.setattr(TakeStore, "_refresh_sums", broken)
    with pytest.raises(OSError):
        store.save_take("mid_word:2:255:7", "correct", 1, "mic", data, True)
    monkeypatch.undo()
    resumed = TakeStore(tmp_path / "takes")
    assert verify_sums(resumed.out_dir) == []
    (row,) = resumed.rows()
    assert (resumed.out_dir / row["audio_filename"]).is_file()
    # Replaying the same keep resolves to the durable row; a redo cannot replace it.
    replayed = resumed.save_take("mid_word:2:255:7", "correct", 1, "mic", data, True)
    assert (replayed["take_n"], replayed["kept"]) == (1, True) and len(resumed.rows()) == 1
    with pytest.raises(ValueError):
        resumed.save_take("mid_word:2:255:7", "correct", 1, "mic", data, False)
