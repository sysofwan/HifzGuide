"""The driver's command paths, its counted failure modes and its committed identification facts.

Not part of the locked acceptance set (``test_tlog_label_run*.py``): these pin the edges the
self-check found and the commands themselves, which the locked files only inspect structurally.
Every test here is CPU-only -- the decoder, the shards and the commands' lazily imported
collaborators are stubbed -- so the gate command's import graph and dispatch run in the suite.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tadabur import tlog_fresh, tlog_pool, tlog_schedule
from tadabur.tlog_index import sha256_file
from training import tlog_label_run as run
from training import tlog_label_run_fixtures as fx
from training import tlog_labels
from training.decoding import DecodeFingerprint

CONFIG = run.RunConfig(unsure_margin=1.0, max_sukun_frames=2, hop_samples=fx.HOP,
                       d_max_seconds=fx.D_MAX)


class Fingerprinted:
    """The one decoder method the gate's identity block reads."""

    def fingerprint(self, mode):
        return DecodeFingerprint(model="muaalem-base", mode=mode, weights_dtype="bf16",
                                 batch_size=1, device_type="cuda", autocast=False)


# --- the whole pass, like every window pass, is a counted skip -----------------------------------


class BrokenWholeTeacher(fx.FakeTeacher):
    """``FakeTeacher`` whose whole-clip posteriors carry one NaN row; windows are intact."""

    def span_log_posteriors(self, spans):
        spans = list(spans)
        rows = super().span_log_posteriors(spans)
        for span, row in zip(spans, rows):
            if len(span) != fx.WINDOW_SAMPLES:
                row[3] = np.nan
        return rows


def test_a_whole_pass_with_a_nan_row_is_the_declared_skip_not_a_raise():
    clip = fx.good()
    row = {"split": "clean", "shard_file": "clean-00000-of-00411", "row": 0,
           "audio_sha256": "ab" * 32, "duration_s": clip.samples / 16_000}

    record = run.label_clip(
        row, clip.audio(), decoder=BrokenWholeTeacher({0: clip}),
        identify=fx.FakeIdentify({tlog_pool.row_key(row): clip}),
        reference_of=fx.reference_of, config=CONFIG,
    )

    assert (record["status"], record["skip_reason"]) == ("skipped", "broken_window_pass")
    tlog_labels.validate_record(record)


# --- the resume unit covers the phonetizer that made the references -----------------------------


def test_a_group_written_under_another_phonetizer_version_is_refused_before_any_download(tmp_path):
    world = fx.World()
    run.run_labels(**world.kwargs(tmp_path, CONFIG))
    world.stream.opened.clear()

    with pytest.raises(ValueError, match="phonetizer version"):
        run.run_labels(**{**world.kwargs(tmp_path, CONFIG), "out_dir": tmp_path / "labels-again",
                          "phonetizer_version": "1.0.1"})

    assert world.stream.opened == []


# --- the trainer/labeller window parity shares one class space -----------------------------------


def test_the_trainer_pass_folds_the_ghunna_classes_before_its_argmax():
    logits = np.full((2, 43), -20.0, dtype=np.float64)
    logits[0, 39] = 20.0  # ں (ghunna noon) folds onto ن (25)
    logits[1, 40] = 20.0  # ۾ (ghunna meem) folds onto م (24)

    assert run._folded_argmax(logits).tolist() == [25, 24]


# --- the identification facts are published beside the set --------------------------------------


def test_the_ident_rows_are_written_beside_the_set_and_recompute_the_digest(tmp_path):
    world = fx.World()
    manifest_path = run.run_labels(**world.kwargs(tmp_path, CONFIG))
    manifest = tlog_labels.read_label_manifest(manifest_path)

    ident_path = manifest_path.parent / run.IDENT_NAME
    entries = [json.loads(line) for line in
               gzip.decompress(ident_path.read_bytes()).decode("utf-8").splitlines()]
    expected_keys = [tlog_pool.row_key(row) for row in world.prefix
                     if tlog_pool.row_key(row) in world.identify.answers]
    lines = "".join(json.dumps(entry["facts"], sort_keys=True, ensure_ascii=False) + "\n"
                    for entry in entries)

    assert [tuple(entry["key"]) for entry in entries] == expected_keys
    assert manifest["inputs"]["identification_path"] == run.IDENT_NAME
    assert manifest["inputs"]["identification_sha256"] == hashlib.sha256(
        lines.encode("utf-8")).hexdigest()


# --- the commands ---------------------------------------------------------------------------------


def _look_row():
    return {"split": "clean", "shard_file": "clean-00000-of-00411", "row": 0,
            "assigned_label": "112:1", "word_from": 1, "word_to": 2, "straddles": False,
            "id_floor_ok": True, "label_source": "both"}


def _patch_gate(monkeypatch, tmp_path, report=None):
    """Stub the gate's model, shards and trainer; the lazy imports themselves still execute."""
    from training import confidence_dial_fresh

    rows = [_look_row()]
    monkeypatch.setattr(confidence_dial_fresh, "read_look_rows", lambda path: rows)
    monkeypatch.setattr(tlog_pool, "decoder", lambda: (Fingerprinted(), None, None))
    monkeypatch.setattr(run, "_identifier", lambda: (lambda row, text: {**fx.GOOD_IDENT}))
    monkeypatch.setattr(run, "_iter_streamed_clips", lambda *args, **kwargs: iter(()))
    monkeypatch.setattr(run, "_trainer_pass", lambda: (lambda window: np.zeros(0, dtype=int)))
    monkeypatch.setattr(run, "_phonetizer_version", lambda: "pinned-1.0")
    if report is not None:
        monkeypatch.setattr(run, "gate_report", lambda *args, **kwargs: dict(report))
    return rows


def test_the_gate_command_runs_its_import_graph_and_records_its_inputs(tmp_path, monkeypatch):
    look = tmp_path / "look.jsonl"
    look.write_text(json.dumps(_look_row()) + "\n", encoding="utf-8")
    _patch_gate(monkeypatch, tmp_path)
    out = tmp_path / "gate.json"

    code = run.main(["gate", "--look", str(look), "--cache-dir", str(tmp_path / "cache"),
                     "--d-max-seconds", str(fx.D_MAX), "--out", str(out)])

    report = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0
    assert report["parameters"] == dataclasses.asdict(CONFIG)
    assert report["sample"] == {"requested": run.GATE_SIZE, "clips": 1, "salt": run.GATE_SALT,
                                "look": str(look), "look_sha256": sha256_file(look)}
    assert report["inputs"]["phonetizer_version"] == "pinned-1.0"
    assert report["inputs"]["posteriors"] == Fingerprinted().fingerprint("whole-spans").as_dict()
    assert report["identify_parity"] == {"fields": 0, "mismatched_fields": 0,
                                         "informational": True}


def test_the_gate_command_exits_non_zero_when_a_rail_trips(tmp_path, monkeypatch):
    look = tmp_path / "look.jsonl"
    look.write_text(json.dumps(_look_row()) + "\n", encoding="utf-8")
    _patch_gate(monkeypatch, tmp_path, report={"stop_reasons": ["flip_rate"]})
    out = tmp_path / "gate.json"

    code = run.main(["gate", "--look", str(look), "--cache-dir", str(tmp_path / "cache"),
                     "--d-max-seconds", str(fx.D_MAX), "--out", str(out)])

    assert code != 0
    assert json.loads(out.read_text(encoding="utf-8"))["stop_reasons"] == ["flip_rate"]


def test_the_run_command_dispatches_the_prefix_the_config_and_the_pins(tmp_path, monkeypatch):
    monkeypatch.setattr(tlog_fresh, "load_training_v2_rows", lambda: [{"split": "clean"}])
    monkeypatch.setattr(tlog_fresh, "sealed_row_keys", lambda: set())
    monkeypatch.setattr(tlog_schedule, "read_schedule", lambda: "the schedule")
    monkeypatch.setattr(tlog_pool, "decoder", lambda: (Fingerprinted(), None, None))
    monkeypatch.setattr(run, "_identifier", lambda: "identify")
    monkeypatch.setattr(run, "_phonetizer_version", lambda: "pinned-1.0")
    monkeypatch.setattr(run, "_head_commit", lambda: "c" * 40)
    captured = {}

    def fake_run_labels(**kwargs):
        captured.update(kwargs)
        return tmp_path / "manifest.json"

    monkeypatch.setattr(run, "run_labels", fake_run_labels)

    code = run.main(["run", "--rows", "3", "--unsure-margin", "0.5", "--max-sukun-frames", "4",
                     "--d-max-seconds", str(fx.D_MAX), "--out-dir", str(tmp_path / "labels"),
                     "--groups-dir", str(tmp_path / "groups"),
                     "--cache-dir", str(tmp_path / "cache")])

    assert code == 0
    assert captured["n"] == 3
    assert captured["config"] == run.RunConfig(0.5, 4, run.DEFAULT_HOP, fx.D_MAX)
    assert captured["schedule"] == "the schedule"
    assert captured["v2_rows"] == [{"split": "clean"}]
    assert captured["sealed_keys"] == set()
    assert (captured["phonetizer_version"], captured["code_commit"]) == ("pinned-1.0", "c" * 40)


def test_the_launcher_needs_its_numbers_only_to_launch():
    text = Path(__file__).resolve().parents[2].joinpath(
        "scripts", "issue-342-labels.sh").read_text(encoding="utf-8")

    assert "launch)\n    check_numbers" in text
