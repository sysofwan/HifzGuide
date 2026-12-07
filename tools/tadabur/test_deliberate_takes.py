"""Acceptance tests for the deliberate-takes take log (#341), committed before the code and locked.

Contract these tests pin (architect r5), for ``tadabur.deliberate_takes``:

* ``TakeStore(out_dir, clock=...)`` is the take log on disk. ``save_take(site_id, intent, order,
  device, data, kept)`` is called when the owner presses keep (``kept=True``) or redo
  (``kept=False``): it checks ``data`` is a 16 kHz mono WAV the pipeline can decode, writes it
  under a name of its own, appends one row to ``takes.jsonl`` and its line to ``SHA256SUMS``, and
  returns the row. **Every** take's audio stays on disk and in ``SHA256SUMS``; rows are never
  rewritten; analysis reads only :func:`kept_rows`.
* A row has exactly ``ROW_FIELDS`` — ``site_id``, ``intent`` (``correct`` | ``drop``), ``order``
  (1 | 2), ``take_n`` (1, 2, ... per site and intent), ``device`` (free text), ``sha256`` (of the
  saved bytes), ``duration`` (seconds), ``kept``, ``audio_filename``, ``recorded_at`` (UTC
  ISO-8601 from the injectable clock) — and :func:`validate_row` enforces that schema.
* A redo is a ``kept=False`` row; the next take of that site and intent is ``take_n + 1``. Once a
  take of a (site, intent) is kept, that pair is finished: another take is refused.
  :func:`check_complete` requires exactly one kept row per intent for every site named.
* ``SHA256SUMS`` is ``sha256sum`` format, sorted by file name; :func:`verify_sums` returns one
  problem per file that is missing, changed or unlisted, and ``[]`` for a healthy directory.
* The store refuses an ``out_dir`` inside the repository (a public repo: audio is never
  committed); the capture writes to ``DEFAULT_OUT_DIR`` outside it, and the owner rsyncs to
  ``NAS_DIR``.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tadabur.deliberate_takes import (
    DEFAULT_OUT_DIR,
    NAS_DIR,
    ROW_FIELDS,
    TakeStore,
    check_complete,
    kept_rows,
    validate_row,
    verify_sums,
)

from .test_counterfactual_record_ui import browser_wav

REPO_ROOT = Path(__file__).resolve().parents[2]
SITE = "mid_word:2:255:7"
OTHER_SITE = "final_wasl:112:1:14"
NOON = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)


class Clock:
    """A clock that ticks one second per reading, so ``recorded_at`` orders the takes."""

    def __init__(self) -> None:
        self.now = NOON

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def store(tmp_path) -> TakeStore:
    return TakeStore(tmp_path / "takes", clock=Clock())


def _save(store, site=SITE, intent="correct", order=1, kept=True, device="MacBook mic",
          data=None) -> dict:
    return store.save_take(site, intent, order, device,
                           browser_wav(1.0) if data is None else data, kept)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wav(samples: np.ndarray, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_a_saved_take_round_trips_to_a_row_and_its_sha256(store):
    data = browser_wav(1.0)
    row = _save(store, data=data)
    assert set(row) == set(ROW_FIELDS)
    assert (row["site_id"], row["intent"], row["order"], row["take_n"], row["kept"]) \
        == (SITE, "correct", 1, 1, True)
    assert row["device"] == "MacBook mic" and row["duration"] == pytest.approx(1.0, abs=1e-3)
    assert row["sha256"] == _sha(data)
    saved = store.out_dir / row["audio_filename"]
    assert saved.read_bytes() == data and "/" not in row["audio_filename"]
    assert store.rows() == [row]
    (line,) = (store.out_dir / "takes.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(line) == row
    assert (store.out_dir / "SHA256SUMS").read_text(encoding="utf-8") \
        == f"{row['sha256']}  {row['audio_filename']}\n"


def test_the_row_is_stamped_utc_from_the_injected_clock(store):
    row = _save(store)
    stamped = datetime.fromisoformat(row["recorded_at"])
    assert NOON < stamped <= NOON + timedelta(seconds=10) and stamped.utcoffset() == timedelta(0)


def test_a_redo_is_a_not_kept_row_and_the_next_take_counts_on(store):
    redone = _save(store, kept=False, data=browser_wav(1.0))
    kept = _save(store, kept=True, data=browser_wav(1.5))
    assert (redone["take_n"], redone["kept"]) == (1, False)
    assert (kept["take_n"], kept["kept"]) == (2, True)
    assert redone["audio_filename"] != kept["audio_filename"]
    assert store.rows() == [redone, kept]
    assert kept_rows(store.rows()) == [kept]


def test_a_redone_take_keeps_its_audio_and_its_line_in_sha256sums(store):
    redone = _save(store, kept=False, data=browser_wav(1.0))
    kept = _save(store, kept=True, data=browser_wav(1.5))
    for row in (redone, kept):
        assert _sha((store.out_dir / row["audio_filename"]).read_bytes()) == row["sha256"]
    lines = (store.out_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert sorted(lines, key=lambda line: line.split("  ")[1]) == lines
    assert set(lines) == {f"{row['sha256']}  {row['audio_filename']}" for row in (redone, kept)}


def test_take_numbers_count_per_site_and_intent(store):
    first = _save(store, SITE, "correct", 1, kept=False)
    again = _save(store, SITE, "correct", 1, kept=True)
    drop = _save(store, SITE, "drop", 2)
    other = _save(store, OTHER_SITE, "correct", 2)
    assert [row["take_n"] for row in (first, again, drop, other)] == [1, 2, 1, 1]


def test_rows_are_only_ever_appended(store):
    _save(store, kept=False)
    before = (store.out_dir / "takes.jsonl").read_bytes()
    _save(store, kept=True)
    assert (store.out_dir / "takes.jsonl").read_bytes().startswith(before)


def test_a_take_after_the_kept_one_is_refused_and_writes_nothing(store):
    _save(store, kept=True)
    rows = (store.out_dir / "takes.jsonl").read_bytes()
    files = sorted(store.out_dir.iterdir())
    with pytest.raises(ValueError):
        _save(store, kept=False)
    assert (store.out_dir / "takes.jsonl").read_bytes() == rows
    assert sorted(store.out_dir.iterdir()) == files


def test_a_new_store_on_the_same_directory_resumes_the_take_numbers(tmp_path):
    first = TakeStore(tmp_path / "takes", clock=Clock())
    _save(first, kept=False)
    resumed = TakeStore(tmp_path / "takes", clock=Clock())
    assert _save(resumed, kept=True)["take_n"] == 2 and len(resumed.rows()) == 2


@pytest.mark.parametrize("data", [
    b"",
    b"not a wav file at all",
    browser_wav(0.2),
    browser_wav(1.0, sample_rate=44100),
    _wav(np.zeros((16000, 2), dtype="float32"), 16000),
], ids=["empty", "not-audio", "too-short", "44.1-kHz", "stereo"])
def test_a_take_the_pipeline_cannot_use_is_refused_and_leaves_no_trace(store, data):
    with pytest.raises(ValueError):
        _save(store, data=data)
    assert store.rows() == [] and list(store.out_dir.glob("*.wav")) == []
    assert not (store.out_dir / "SHA256SUMS").exists() or \
        (store.out_dir / "SHA256SUMS").read_text(encoding="utf-8") == ""


@pytest.mark.parametrize("change", [
    {"site_id": "no-stratum"}, {"intent": "fix"}, {"order": 3},
    {"device": ""}, {"device": "   "},
])
def test_a_take_with_a_bad_label_is_refused(store, change):
    arguments = {"site": SITE, "intent": "correct", "order": 1, "device": "mic"}
    arguments.update({"site" if key == "site_id" else key: value for key, value in change.items()})
    with pytest.raises(ValueError):
        _save(store, **arguments)
    assert store.rows() == []


# --- the row schema -------------------------------------------------------------------


def _good_row(**change) -> dict:
    row = {"site_id": SITE, "intent": "drop", "order": 2, "take_n": 1, "device": "MacBook mic",
           "sha256": "a" * 64, "duration": 14.8, "kept": True,
           "audio_filename": "take_0001.wav", "recorded_at": "2026-12-06T12:00:00+00:00"}
    return {**row, **change}


def test_the_row_fields_are_exactly_the_architects():
    assert ROW_FIELDS == ("site_id", "intent", "order", "take_n", "device", "sha256",
                          "duration", "kept", "audio_filename", "recorded_at")


def test_a_good_row_validates():
    validate_row(_good_row())
    validate_row(_good_row(site_id=OTHER_SITE, intent="correct", order=1, kept=False))


@pytest.mark.parametrize("change", [
    {"site_id": "mid_word:2:255"}, {"site_id": "pooled:2:255:7"}, {"site_id": "mid_word:2:255:x"},
    {"intent": "Drop"}, {"intent": ""},
    {"order": 0}, {"order": 3}, {"order": "1"},
    {"take_n": 0}, {"take_n": 1.5}, {"take_n": -1},
    {"device": ""}, {"device": 7},
    {"sha256": "abc"}, {"sha256": "g" * 64}, {"sha256": "A" * 64},
    {"duration": 0}, {"duration": -2.0}, {"duration": "14.8"},
    {"kept": "yes"}, {"kept": 1},
    {"audio_filename": ""}, {"audio_filename": "../take.wav"}, {"audio_filename": "a/b.wav"},
    {"recorded_at": "yesterday"}, {"recorded_at": "2026-12-06T12:00:00"},
])
def test_a_row_with_a_bad_value_is_refused(change):
    with pytest.raises(ValueError):
        validate_row(_good_row(**change))


@pytest.mark.parametrize("drop", ROW_FIELDS)
def test_a_row_missing_a_field_is_refused(drop):
    row = _good_row()
    del row[drop]
    with pytest.raises(ValueError, match=drop):
        validate_row(row)


def test_a_row_with_an_extra_field_is_refused():
    with pytest.raises(ValueError, match="extra"):
        validate_row(_good_row(extra="x"))


# --- completeness ---------------------------------------------------------------------


def _kept(site: str, intent: str, take_n: int = 1) -> dict:
    return _good_row(site_id=site, intent=intent, take_n=take_n)


def test_a_site_is_complete_with_exactly_one_kept_row_per_intent():
    rows = [_kept(SITE, "correct", 2), _kept(SITE, "drop"),
            _good_row(site_id=SITE, intent="correct", take_n=1, kept=False)]
    check_complete(rows, [SITE])


@pytest.mark.parametrize("rows, site", [
    ([_kept(SITE, "correct")], SITE),
    ([], SITE),
    ([_kept(SITE, "correct"), _kept(SITE, "correct", 2), _kept(SITE, "drop")], SITE),
    ([_kept(SITE, "correct"), _kept(SITE, "drop"),
      _good_row(site_id=OTHER_SITE, kept=False)], OTHER_SITE),
])
def test_an_incomplete_or_doubly_kept_site_is_named_in_the_refusal(rows, site):
    with pytest.raises(ValueError, match=re.escape(site)):
        check_complete(rows, [SITE, OTHER_SITE] if site == OTHER_SITE else [site])


def test_analysis_reads_only_the_kept_rows():
    rows = [_good_row(kept=False), _kept(SITE, "correct"), _good_row(take_n=2, kept=False)]
    assert kept_rows(rows) == [rows[1]]


# --- the checksums --------------------------------------------------------------------


def test_a_healthy_directory_verifies(store):
    _save(store, kept=False)
    _save(store, kept=True)
    _save(store, intent="drop", order=2)
    assert verify_sums(store.out_dir) == []


def test_a_changed_missing_or_unlisted_take_is_named(store):
    changed = _save(store, intent="correct", order=1, kept=True)
    missing = _save(store, intent="drop", order=2, kept=True)
    (store.out_dir / changed["audio_filename"]).write_bytes(browser_wav(2.0))
    (store.out_dir / missing["audio_filename"]).unlink()
    (store.out_dir / "stray.wav").write_bytes(browser_wav(1.0))
    problems = verify_sums(store.out_dir)
    assert len(problems) == 3
    for name in (changed["audio_filename"], missing["audio_filename"], "stray.wav"):
        assert len([problem for problem in problems if name in problem]) == 1


# --- where the audio goes -------------------------------------------------------------


def test_the_capture_writes_outside_the_repo_and_the_nas_copy_is_named():
    assert DEFAULT_OUT_DIR == Path.home() / "HifzGuide-backups" / "deliberate-takes"
    assert NAS_DIR == Path("/Volumes/NetBackup/HifzGuide/deliberate-takes")
    assert REPO_ROOT not in DEFAULT_OUT_DIR.parents


@pytest.mark.parametrize("inside", [
    ("tools", "tadabur", "deliberate_takes", "audio"), ("audio",), (),
])
def test_the_store_refuses_a_directory_inside_the_repo_and_creates_nothing(inside):
    target = REPO_ROOT.joinpath(*inside, "never-created-by-the-test")
    with pytest.raises(ValueError):
        TakeStore(target)
    assert not target.exists()
