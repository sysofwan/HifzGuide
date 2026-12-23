"""Acceptance tests for the deliberate-takes capture page (#341), committed before the code, locked.

``tadabur.deliberate_takes_ui`` serves the owner's sitting from ``127.0.0.1`` (the browser
microphone needs a secure context). The page records, replays and asks keep or redo; the
browser holds the take until then, so the server sees it once, with the owner's choice. Contract
these tests pin:

* ``DeliberateSession(items, store)`` — ``items`` is :func:`tadabur.deliberate_sites.worklist`'s
  output, ``store`` a :class:`tadabur.deliberate_takes.TakeStore` (kept as ``session.store``). ``state()`` returns
  ``{"worklist": [...], "progress": {"takes": N, "kept": K}}``; an entry has ``site_id``,
  ``stratum``, ``intent``, ``order``, ``words`` (the phrase), ``word_index`` (the highlighted
  word *inside the phrase*) and ``done`` (the take for that intent is kept). The order a take is
  recorded in comes from the schedule, never from the client.
* ``session.save_take(site_id, intent, data, device, kept)`` stores one take and returns
  ``{"row": row, "progress": progress}``; a ``(site_id, intent)`` outside the worklist is a
  ``KeyError``, bad audio or an empty device a ``ValueError``.
* ``DeliberateHandler`` routes ``GET /`` (the page, which names both intents: ``correct`` and
  ``drop the vowel``), ``GET /api/state`` and
  ``POST /api/take/<url-quoted site_id>/<intent>?device=<label>&kept=true|false`` with the WAV as
  the body; a refusal is a 400 with ``{"error": ...}``.
* ``main(argv)`` refuses an ``--out-dir`` inside the repo before serving anything.
* The committed list grew from 110 to 210 sites (the A4 extension, 2026-12-23): a take log
  recorded against its first 110 rows resumes unchanged on the page that serves all 210.

Synthetic WAVs and a loopback server on an ephemeral port only.
"""

from __future__ import annotations

import hashlib
import json
import threading
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import quote

import pytest

from tadabur.audit_http import serve
from tadabur.deliberate_sites import FINAL_WASL, MID_WORD, Site, read_sites, worklist
from tadabur.deliberate_takes import TakeStore, check_complete, verify_sums
from tadabur.deliberate_takes_ui import SITES_PATH, DeliberateHandler, DeliberateSession, main

from .test_counterfactual_record_ui import browser_wav

REPO_ROOT = Path(__file__).resolve().parents[2]


def _site(surah: int, ayah: int, stratum: str = MID_WORD, word_index: int = 3,
          window: tuple[int, int] = (1, 6)) -> Site:
    words = tuple(f"w{k}" for k in range(*window))
    return Site(f"{stratum}:{surah}:{ayah}:9", stratum, surah, ayah, 9, word_index,
                window[0], window[1], words)


#: Two mid-word sites (positions 0 and 1 of their stratum) and the first final one (position 0).
SITES = [_site(2, 255), _site(3, 7, word_index=1, window=(0, 4)),
         _site(112, 1, FINAL_WASL, word_index=2, window=(0, 4))]


@pytest.fixture
def session(tmp_path) -> DeliberateSession:
    return DeliberateSession(worklist(SITES), TakeStore(tmp_path / "takes"))


def test_the_worklist_is_each_sites_two_takes_in_the_alternating_order(session):
    entries = session.state()["worklist"]
    assert [(e["site_id"], e["intent"], e["order"]) for e in entries] == [
        (SITES[0].site_id, "correct", 1), (SITES[0].site_id, "drop", 2),
        (SITES[1].site_id, "drop", 1), (SITES[1].site_id, "correct", 2),
        (SITES[2].site_id, "correct", 1), (SITES[2].site_id, "drop", 2),
    ]


def test_an_entry_shows_the_phrase_with_the_site_word_marked_inside_it(session):
    first, _, second, *_, last = session.state()["worklist"]
    assert (first["stratum"], first["words"], first["word_index"]) \
        == (MID_WORD, ["w1", "w2", "w3", "w4", "w5"], 2)
    assert (last["stratum"], last["words"], last["word_index"]) \
        == (FINAL_WASL, ["w0", "w1", "w2", "w3"], 2)
    assert (second["words"], second["word_index"]) == (["w0", "w1", "w2", "w3"], 1)
    assert first["words"][first["word_index"]] == "w3"


def test_nothing_is_done_before_a_take_is_kept(session):
    state = session.state()
    assert not any(entry["done"] for entry in state["worklist"])
    assert state["progress"] == {"takes": 6, "kept": 0}


def test_a_kept_take_marks_its_entry_done_and_a_redo_does_not(session):
    site = SITES[0].site_id
    redo = session.save_take(site, "correct", browser_wav(1.0), "MacBook mic", kept=False)
    assert redo["row"]["kept"] is False and redo["progress"] == {"takes": 6, "kept": 0}
    keep = session.save_take(site, "correct", browser_wav(1.2), "MacBook mic", kept=True)
    assert keep["row"]["take_n"] == 2 and keep["progress"] == {"takes": 6, "kept": 1}
    done = {(e["site_id"], e["intent"]): e["done"] for e in session.state()["worklist"]}
    assert [key for key, value in done.items() if value] == [(site, "correct")]
    assert len(done) == 6


def test_the_row_takes_its_order_from_the_schedule(session):
    row = session.save_take(SITES[1].site_id, "drop", browser_wav(1.0), "mic", kept=True)["row"]
    assert (row["order"], row["intent"]) == (1, "drop")
    row = session.save_take(SITES[1].site_id, "correct", browser_wav(1.0), "mic", kept=True)["row"]
    assert (row["order"], row["intent"]) == (2, "correct")


@pytest.mark.parametrize("site_id, intent", [
    ("mid_word:9:9:9", "correct"), (SITES[0].site_id, "fix"), ("../etc/passwd", "drop"),
])
def test_a_take_outside_the_worklist_is_refused(session, site_id, intent):
    with pytest.raises(KeyError):
        session.save_take(site_id, intent, browser_wav(1.0), "mic", kept=True)
    assert session.state()["progress"]["kept"] == 0


@pytest.mark.parametrize("data, device", [(b"junk", "mic"), (browser_wav(1.0), "")])
def test_bad_audio_or_no_device_is_refused(session, data, device):
    with pytest.raises(ValueError):
        session.save_take(SITES[0].site_id, "correct", data, device, kept=True)
    assert session.state()["progress"]["kept"] == 0


def test_a_finished_sitting_is_complete_and_its_checksums_verify(session, tmp_path):
    for entry in session.state()["worklist"]:
        session.save_take(entry["site_id"], entry["intent"], browser_wav(1.0), "mic", kept=True)
    rows = session.store.rows()
    check_complete(rows, [site.site_id for site in SITES])
    assert verify_sums(session.store.out_dir) == []
    assert session.state()["progress"] == {"takes": 6, "kept": 6}


# --- the page over loopback -----------------------------------------------------------


@pytest.fixture
def connection(session):
    server = serve(DeliberateHandler, session, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    conn = HTTPConnection("127.0.0.1", server.server_address[1])
    yield conn
    conn.close()
    server.shutdown()
    server.server_close()


def _get(conn, path: str) -> tuple[int, bytes]:
    conn.request("GET", path)
    response = conn.getresponse()
    return response.status, response.read()


def _post(conn, site_id: str, intent: str, data: bytes, device: str = "MacBook mic",
          kept: str = "true") -> tuple[int, dict]:
    conn.request("POST", f"/api/take/{quote(site_id, safe='')}/{intent}"
                         f"?device={quote(device)}&kept={kept}", body=data)
    response = conn.getresponse()
    return response.status, json.loads(response.read())


def test_the_page_names_both_intents(connection):
    status, body = _get(connection, "/")
    text = body.decode("utf-8")
    assert status == 200 and "drop the vowel" in text and "correct" in text


def test_the_state_endpoint_serves_the_session_state(connection, session):
    status, body = _get(connection, "/api/state")
    assert status == 200 and json.loads(body) == session.state()


def test_a_dry_run_take_round_trips_to_a_row_and_its_sha256(connection, session):
    data = browser_wav(1.0)
    status, reply = _post(connection, SITES[0].site_id, "correct", data)
    assert status == 200
    row = reply["row"]
    assert row["sha256"] == hashlib.sha256(data).hexdigest()
    assert (row["site_id"], row["intent"], row["order"], row["device"], row["kept"]) \
        == (SITES[0].site_id, "correct", 1, "MacBook mic", True)
    assert session.store.rows() == [row]
    assert reply["progress"] == {"takes": 6, "kept": 1}
    sums = (session.store.out_dir / "SHA256SUMS").read_text(encoding="utf-8")
    assert sums == f"{row['sha256']}  {row['audio_filename']}\n"


def test_a_redo_over_http_is_a_not_kept_row(connection, session):
    _post(connection, SITES[0].site_id, "drop", browser_wav(1.0), kept="false")
    status, reply = _post(connection, SITES[0].site_id, "drop", browser_wav(1.1))
    assert status == 200 and reply["row"]["take_n"] == 2
    assert [row["kept"] for row in session.store.rows()] == [False, True]


@pytest.mark.parametrize("site_id, intent, data, device", [
    ("mid_word:9:9:9", "correct", browser_wav(1.0), "mic"),
    (SITES[0].site_id, "correct", b"junk", "mic"),
    (SITES[0].site_id, "correct", browser_wav(1.0), ""),
])
def test_a_refused_take_is_a_400_with_the_reason_and_writes_nothing(
        connection, session, site_id, intent, data, device):
    status, reply = _post(connection, site_id, intent, data, device)
    assert status == 400 and reply["error"]
    assert session.store.rows() == []


# --- where it writes ------------------------------------------------------------------


def test_main_refuses_an_out_dir_inside_the_repo_before_serving(tmp_path):
    with pytest.raises(SystemExit) as raised:
        main(["--out-dir", str(REPO_ROOT / "tools" / "tadabur" / "deliberate_takes" / "audio")])
    assert raised.value.code != 0


# --- the extended list over a take log recorded against the first 110 sites ---------------

FIRST_SITES = 110


def _entries(session: DeliberateSession) -> list[tuple[str, str, int, bool]]:
    return [(e["site_id"], e["intent"], e["order"], e["done"])
            for e in session.state()["worklist"]]


def test_a_take_log_from_the_first_110_sites_resumes_on_the_extended_list(tmp_path):
    sites = read_sites(SITES_PATH)
    assert len(sites) == 210
    log_dir = tmp_path / "takes"
    first = DeliberateSession(worklist(sites[:FIRST_SITES]), TakeStore(log_dir))
    assert first.state()["progress"] == {"takes": 220, "kept": 0}
    first.save_take(sites[0].site_id, "correct", browser_wav(0.6), "mic", kept=False)
    for entry in first.state()["worklist"]:
        first.save_take(entry["site_id"], entry["intent"], browser_wav(0.6), "mic", kept=True)
    rows_before = TakeStore(log_dir).rows()
    sums_before = (log_dir / "SHA256SUMS").read_bytes()
    assert len(rows_before) == 221

    extended = DeliberateSession(worklist(sites), TakeStore(log_dir))

    entries = _entries(extended)
    assert entries[:220] == _entries(first)  # same site_id, intent and order; all done
    assert all(done for *_, done in entries[:220])
    assert not any(done for *_, done in entries[220:])
    assert extended.state()["progress"] == {"takes": 420, "kept": 220}
    assert TakeStore(log_dir).rows() == rows_before
    assert (log_dir / "SHA256SUMS").read_bytes() == sums_before
    assert verify_sums(log_dir) == []
    check_complete(rows_before, [site.site_id for site in sites[:FIRST_SITES]])


def test_the_first_extension_take_is_next_and_saves_with_its_scheduled_order(tmp_path):
    sites = read_sites(SITES_PATH)
    assert len(sites) == 210
    first = DeliberateSession(worklist(sites[:FIRST_SITES]), TakeStore(tmp_path / "takes"))
    for entry in first.state()["worklist"]:
        first.save_take(entry["site_id"], entry["intent"], browser_wav(0.6), "mic", kept=True)
    extended = DeliberateSession(worklist(sites), TakeStore(tmp_path / "takes"))
    expected = worklist(sites)[220]
    next_open = next(e for e in extended.state()["worklist"] if not e["done"])
    assert (next_open["site_id"], next_open["intent"], next_open["order"]) \
        == (expected.site.site_id, expected.intent, 1)
    assert expected.site.site_id == sites[FIRST_SITES].site_id and expected.site.stratum == MID_WORD
    result = extended.save_take(expected.site.site_id, expected.intent, browser_wav(0.6), "mic",
                                kept=True)
    assert result["row"]["order"] == 1
    assert result["progress"] == {"takes": 420, "kept": 221}
