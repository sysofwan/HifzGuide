"""The verdict grade-file format, and what the reader refuses (#348, PR 2), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
``training.verdict_grades`` is the ONE definition of the grade files the readout reads; #410's
grade step produces them through the same ``write_run``. A run is a directory:

* ``run.json``: the header (``schema "clean-tlog-verdict-grades/1"``, ``freeze_record_sha256``,
  ``pins`` {muraja_commit, harness_binary_sha256, quran_db_sha256}, ``models`` {model: {identity,
  fingerprints {set: decode fingerprint}}}, ``ungradable`` [{set, key, reason}]) plus ``files``, one
  entry per grade file {set, model, scoring, flag, stream, path, sha256}; ``write_run`` fills
  ``files``;
* one gzipped JSONL per file, a row per (key, word) with exactly ``ROW_FIELDS``.

A file is addressed by ``GradeKey(set, model, scoring, flag, stream)``: sets ``fresh_confirm_1`` and
``qdat``; models base, h448, control, labels_sukun; scorings strict, shipped_default (the app's
balanced default), lenient; flag ``off`` / ``on`` (Muraja's ``modelHearsSukun``); stream ``checks``
or, for labels_sukun only, ``checks_sukun_stripped`` (architect r25: the frame-level sukun strip).

``read_run(run_dir, record, record_sha256)`` returns a ``Run`` whose ``rows(key)`` lists a file's
rows sorted by (key, word). It raises ``ValueError`` (naming, in its message, the word quoted in
each test below) unless everything binds to the freeze record: the header's record digest, the pins,
each model's identity (base revision, h448's digest, an arm's keeper digest with EMA weights and its
own arm name), each decode fingerprint equal to the record's (``fresh_confirm_1`` against
``decode.fresh_look``) and equal across models, labels_sukun's ``tau_s`` / ``reported_tau_s`` equal
to the record's and absent from the 43-class models, every file present with its SHA-256, the same
(key, word) universe in every file of a set, and the ungradable rows (prereg §3) the only rows left
out.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import shutil

import pytest

from training import verdict_grades
from training import verdict_readout_fixtures as fx

REC = fx.record()
RECORD_SHA = "ab" * 32


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return fx.write(tmp_path_factory.mktemp("run") / "run", REC, RECORD_SHA)


def _read(directory, record=REC, sha=RECORD_SHA):
    return verdict_grades.read_run(directory, record, sha)


def _rewrite(tmp_path, *, edit=None, header_edit=None, record=REC):
    directory = fx.write(tmp_path / "run", record, RECORD_SHA, edit=edit, header_edit=header_edit)
    return directory


def test_a_grade_row_is_the_sizing_words_row_with_a_cluster_and_a_margin():
    assert verdict_grades.ROW_FIELDS == (
        "key", "word", "cluster", "gating", "graded", "flagged", "causes", "pairs", "letters",
        "swaps", "drops", "slots", "drop_slots", "margin")


def test_a_grade_file_is_addressed_by_set_model_scoring_flag_and_stream():
    assert verdict_grades.GradeKey._fields == ("set", "model", "scoring", "flag", "stream")


def test_a_run_reads_back_row_for_row(run_dir):
    run = _read(run_dir)
    for key in fx.grade_keys():
        assert run.rows(verdict_grades.GradeKey(*key)) == fx.make_rows(*key)


def test_the_header_lists_every_file_with_its_digest(run_dir):
    header = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert header["schema"] == "clean-tlog-verdict-grades/1"
    listed = {tuple(entry[name] for name in ("set", "model", "scoring", "flag", "stream"))
              for entry in header["files"]}
    assert listed == set(fx.grade_keys())
    assert all(len(entry["sha256"]) == 64 for entry in header["files"])


def test_writing_a_run_is_deterministic(tmp_path):
    first = fx.write(tmp_path / "a", REC, RECORD_SHA)
    second = fx.write(tmp_path / "b", REC, RECORD_SHA)
    names = sorted(path.relative_to(first).as_posix() for path in first.rglob("*") if path.is_file())
    assert names == sorted(path.relative_to(second).as_posix()
                           for path in second.rglob("*") if path.is_file())
    assert all((first / name).read_bytes() == (second / name).read_bytes() for name in names)


def test_the_writer_refuses_a_row_without_exactly_the_row_fields(tmp_path):
    def extra(rows):
        rows[fx.grade_keys()[0]][0]["surah"] = 1

    with pytest.raises(ValueError, match="fields"):
        _rewrite(tmp_path, edit=extra)


# --- refusals ----------------------------------------------------------------------------------


def test_a_row_that_lost_a_field_is_refused_even_with_a_matching_digest(tmp_path, run_dir):
    directory = tmp_path / "run"
    shutil.copytree(run_dir, directory)
    header = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    path = directory / header["files"][0]["path"]
    rows = [json.loads(line) for line in gzip.open(path, "rt", encoding="utf-8")]
    del rows[0]["margin"]
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    header["files"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / "run.json").write_text(json.dumps(header), encoding="utf-8")
    with pytest.raises(ValueError, match="fields"):
        _read(directory)


def test_a_file_changed_after_it_was_written_is_refused(tmp_path, run_dir):
    directory = tmp_path / "run"
    shutil.copytree(run_dir, directory)
    header = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    path = directory / header["files"][0]["path"]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="sha256"):
        _read(directory)


def test_a_missing_file_is_refused_by_name(tmp_path, run_dir):
    directory = tmp_path / "run"
    shutil.copytree(run_dir, directory)
    header = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    header["files"] = [entry for entry in header["files"]
                       if (entry["set"], entry["model"], entry["scoring"], entry["flag"],
                           entry["stream"]) != ("fresh_confirm_1", "h448", "strict", "off",
                                                "checks")]
    (directory / "run.json").write_text(json.dumps(header), encoding="utf-8")
    with pytest.raises(ValueError, match="missing.*h448|h448.*missing"):
        _read(directory)


HEADER_EDITS = {
    "freeze_record_sha256": (lambda h: h.update(freeze_record_sha256="cd" * 32),
                             "freeze_record_sha256"),
    "schema": (lambda h: h.update(schema="clean-tlog-verdict-grades/0"), "schema"),
    "muraja_commit": (lambda h: h["pins"].update(muraja_commit="1" * 40), "pins"),
    "harness": (lambda h: h["pins"].update(harness_binary_sha256="5" * 64), "pins"),
    "quran_db": (lambda h: h["pins"].update(quran_db_sha256="6" * 64), "pins"),
    "base_revision": (lambda h: h["models"]["base"]["identity"].update(revision="0" * 40),
                      "identity"),
    "h448_digest": (lambda h: h["models"]["h448"]["identity"].update(sha256="7" * 64), "identity"),
    "arm_not_the_keeper": (lambda h: h["models"]["control"]["identity"].update(sha256="8" * 64),
                           "identity"),
    "arm_live_weights": (lambda h: h["models"]["control"]["identity"].update(weights="live"),
                         "identity"),
    "arm_wrong_name": (lambda h: h["models"]["labels_sukun"]["identity"].update(arm="control"),
                       "identity"),
    "tau_s_primary": (lambda h: h["models"]["labels_sukun"]["fingerprints"]["fresh_confirm_1"]
                      .update(tau_s=0.1), "tau_s"),
    "tau_s_reported": (lambda h: h["models"]["labels_sukun"]["fingerprints"]["qdat"]
                       .update(reported_tau_s=[0.1]), "tau_s"),
    "tau_s_on_a_43_class_model": (lambda h: h["models"]["control"]["fingerprints"]["qdat"]
                                  .update(tau_s=0.5), "tau_s"),
    "fingerprint_not_the_records": (lambda h: h["models"]["h448"]["fingerprints"]["qdat"]
                                    .update(batch_size=99), "fingerprint"),
}


@pytest.mark.parametrize("name", sorted(HEADER_EDITS))
def test_a_header_that_does_not_bind_to_the_freeze_is_refused(tmp_path, name):
    edit, word = HEADER_EDITS[name]
    with pytest.raises(ValueError, match=word):
        _read(_rewrite(tmp_path, header_edit=edit))


def test_a_run_bound_to_another_record_digest_is_refused(run_dir):
    with pytest.raises(ValueError, match="freeze_record_sha256"):
        _read(run_dir, sha="ef" * 32)


def test_only_labels_sukun_has_a_stripped_stream(tmp_path):
    def stripped_control(rows):
        key = (fx.CONFIRM_1, "control", "strict", "off", "checks_sukun_stripped")
        rows[key] = fx.make_rows(*key)

    with pytest.raises(ValueError, match="stream"):
        _read(_rewrite(tmp_path, edit=stripped_control))


def test_a_row_dropped_from_one_file_is_refused_as_an_undeclared_exclusion(tmp_path):
    def drop(rows):
        rows[(fx.CONFIRM_1, "labels_sukun", "strict", "on", "checks")].pop(3)

    with pytest.raises(ValueError, match="universe"):
        _read(_rewrite(tmp_path, edit=drop))


def test_a_repeated_word_row_is_refused(tmp_path):
    def repeat(rows):
        file = rows[(fx.QDAT, "base", "shipped_default", "off", "checks")]
        file.append(copy.deepcopy(file[0]))

    with pytest.raises(ValueError, match="duplicate|universe"):
        _read(_rewrite(tmp_path, edit=repeat))


UNGRADABLE_KEY = "fresh_confirm_1:1:0"


def _leave_out(key: str):
    def edit(rows):
        for file_key, file_rows in rows.items():
            if file_key[0] == fx.CONFIRM_1:
                rows[file_key] = [row for row in file_rows if row["key"] != key]

    return edit


def _declare(reason: str):
    return lambda h: h["ungradable"].append(
        {"set": fx.CONFIRM_1, "key": UNGRADABLE_KEY, "reason": reason})


@pytest.mark.parametrize("reason", ["55:17", "90:8-10", "106:1-4", "no_ayah"])
def test_an_ungradable_item_left_out_of_every_model_alike_is_the_one_allowed_exclusion(
        tmp_path, reason):
    run = _read(_rewrite(tmp_path, edit=_leave_out(UNGRADABLE_KEY), header_edit=_declare(reason)))
    rows = run.rows(verdict_grades.GradeKey(*fx.grade_keys()[0]))
    assert all(row["key"] != UNGRADABLE_KEY for row in rows)


def test_an_exclusion_for_any_other_reason_refuses_the_run(tmp_path):
    with pytest.raises(ValueError, match="ungradable"):
        _read(_rewrite(tmp_path, edit=_leave_out(UNGRADABLE_KEY),
                       header_edit=_declare("looked_odd")))


def test_an_item_declared_ungradable_but_still_graded_refuses_the_run(tmp_path):
    with pytest.raises(ValueError, match="ungradable"):
        _read(_rewrite(tmp_path, header_edit=_declare("55:17")))
