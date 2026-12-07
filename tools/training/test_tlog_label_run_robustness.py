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

from tadabur import tlog_fresh, tlog_ident, tlog_pool, tlog_schedule
from tadabur.tlog_index import sha256_file
from training import lineage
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


class TrainerStub:
    """The two trainer-path calls the gate and the run take."""

    def log_posteriors(self, windows):
        return []

    def argmax(self, window):
        return np.zeros(0, dtype=int)


def _patch_gate(monkeypatch, tmp_path, report=None):
    """Stub the gate's model, shards, trainer and panel; the lazy imports still execute."""
    from training import confidence_dial_fresh

    rows = [_look_row()]
    monkeypatch.setattr(confidence_dial_fresh, "read_look_rows", lambda path: rows)
    monkeypatch.setattr(tlog_pool, "decoder", lambda: (Fingerprinted(), None, None))
    monkeypatch.setattr(run, "_trainer_teacher", lambda: TrainerStub())
    monkeypatch.setattr(run, "read_panel", lambda sha: run.Panel((), {}))
    monkeypatch.setattr(run, "_look_ident_facts", lambda ident_dir=None: [])
    monkeypatch.setattr(run, "_identifier", lambda: (lambda row, text: {**fx.GOOD_IDENT}))
    monkeypatch.setattr(run, "_iter_streamed_clips", lambda *args, **kwargs: iter(()))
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
    assert report["inputs"]["trainer"]["teacher"] == "obadx/muaalem-model-v3_2"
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
    monkeypatch.setattr(run, "_trainer_teacher", lambda: TrainerStub())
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
    assert captured["window_posteriors"].__name__ == "log_posteriors"
    assert (captured["phonetizer_version"], captured["code_commit"]) == ("pinned-1.0", "c" * 40)


def test_the_launcher_needs_its_numbers_only_to_launch():
    text = Path(__file__).resolve().parents[2].joinpath(
        "scripts", "issue-342-labels.sh").read_text(encoding="utf-8")

    assert "launch)\n    check_numbers" in text


# --- the identifier's input contract (a look row has no duration) --------------------------------


def test_the_real_identifier_adapter_is_handed_a_complete_audio_row(monkeypatch):
    from tadabur import tlog_ident

    clip = fx.good()
    row = {"split": "clean", "shard_file": "clean-00000-of-00411", "row": 0,
           "audio_path": "clip.flac", "audio_sha256": "ab" * 32, "decode_mode": "whole_clip",
           "filename_label": "112:1"}
    identification = tlog_ident.Identification(
        length=10, match=tlog_ident.Match(112, 1, 1, 1, 2, 11201, 0.9), decoy=0.0,
        exhaustive_decoy=None, filename_class=None, filename_score=None, delta=None,
        margin=0.5, margin_class=None, floor_ok=True, overlaps_filename=False,
        label_source="both", assigned_label="112:1",
    )
    monkeypatch.setattr(tlog_ident, "load_identifier", lambda: (None, None, 0))
    monkeypatch.setattr(tlog_pool, "identify", lambda spans, **kwargs: identification)
    identify = run._identifier()
    seen = []

    def spy(row, text):
        seen.append(dict(row))
        return identify(row, text)

    record = run.label_clip(row, clip.audio(), decoder=fx.FakeTeacher({0: clip}),
                            identify=spy, reference_of=fx.reference_of, config=CONFIG)

    assert record["status"] == "labelled"
    assert seen == [{"split": "clean", "shard_file": "clean-00000-of-00411", "row": 0,
                     "audio_path": "clip.flac", "audio_sha256": "ab" * 32,
                     "decode_mode": "whole_clip", "filename_label": "112:1",
                     "duration_s": clip.samples / 16_000}]


# --- the window pass is the trainer's own teacher input ------------------------------------------


def test_the_window_posteriors_are_the_trainers_padded_maskless_forward():
    import torch

    features = torch.arange(250 * 160, dtype=torch.float32).reshape(250, 160)
    seen = {}

    class Extractor:
        def extract(self, waveform):
            seen["waveform"] = waveform
            return features

    class Teacher:
        def __call__(self, inputs, **kwargs):
            seen["inputs"], seen["kwargs"] = inputs, kwargs
            return {"logits": {"phonemes": torch.zeros(1, 125, 43)}}

    teacher = run._TrainerTeacher(Teacher(), Extractor(), torch.device("cpu"))
    rows = teacher.log_posteriors([np.zeros(fx.WINDOW_SAMPLES, dtype=np.float32)])

    assert seen["inputs"].shape == (1, 250, 160)
    assert torch.equal(seen["inputs"][0], features)
    assert "attention_mask" not in seen["kwargs"]
    assert rows[0].shape == (125, 43)


def test_the_analysis_reads_windows_through_the_producer_it_is_given():
    clip = fx.good()
    row = {"split": "clean", "shard_file": "clean-00000-of-00411", "row": 0,
           "audio_sha256": "ab" * 32, "duration_s": clip.samples / 16_000}
    teacher = fx.FakeTeacher({0: clip})
    asked = []

    def windows(spans):
        asked.append(list(spans))
        return [np.zeros((fx.WINDOW_ROWS, 43)) for _ in spans]

    record = run.label_clip(row, clip.audio(), decoder=teacher,
                            identify=fx.FakeIdentify({tlog_pool.row_key(row): clip}),
                            reference_of=fx.reference_of, config=CONFIG,
                            window_posteriors=windows)

    assert record["status"] == "labelled"
    assert len(asked) == 1 and len(asked[0]) == 2
    assert teacher.window_calls == []


# --- publication is atomic with the identification artifact --------------------------------------


def test_a_failed_identification_write_leaves_no_published_set_and_a_rerun_finishes(
        tmp_path, monkeypatch):
    import training.tlog_labels as labels_module

    world = fx.World()
    original = labels_module.write_bytes

    def flaky(path, data):
        if Path(path).name == run.IDENT_NAME:
            raise OSError("the disk filled")
        return original(path, data)

    monkeypatch.setattr(labels_module, "write_bytes", flaky)
    with pytest.raises(OSError, match="disk filled"):
        run.run_labels(**world.kwargs(tmp_path, CONFIG))

    published = tmp_path / "labels"
    assert not (published / tlog_labels.MANIFEST_NAME).exists()
    assert not (published / lineage.FILENAME).exists()
    assert not (published / run.IDENT_NAME).exists()

    monkeypatch.setattr(labels_module, "write_bytes", original)
    manifest = run.run_labels(**world.kwargs(tmp_path, CONFIG))

    assert (manifest.parent / run.IDENT_NAME).is_file()


# --- identification parity joins #337's tree, placement included --------------------------------


def _ident_row(key, **overrides):
    return {"split": key[0], "shard_file": key[1], "row": key[2],
            "assigned_label": "112:1", "word_from": 1, "word_to": 2, "straddles": False,
            "id_floor_ok": True, "label_source": "both", **overrides}


def test_identification_parity_counts_a_moved_word_span_against_the_ident_tree():
    key = ("clean", "clean-00000-of-00411", 0)
    committed = [_ident_row(key)]
    answers = {key: _ident_row(key, word_from=1000, word_to=2000)}

    assert run._identify_parity(answers, committed) == {"fields": 6, "mismatched_fields": 2}


def test_identification_parity_refuses_a_row_absent_from_the_ident_tree():
    committed = [_ident_row(("clean", "clean-00000-of-00411", 0))]

    with pytest.raises(ValueError, match="absent from #337"):
        run._identify_parity({("clean", "clean-00000-of-00411", 9): {}}, committed)


def test_the_look_ident_tree_is_read_only_under_its_committed_digest(tmp_path):
    ident = tmp_path / "ident"
    tree = ident / "fresh.look"
    tree.mkdir(parents=True)
    path = tree / "clean.jsonl.gz"
    row = _ident_row(("clean", "clean-00000-of-00411", 0))
    path.write_bytes(gzip.compress((json.dumps(row) + "\n").encode("utf-8"), mtime=0))
    record = {
        "kind": "label",
        "source": "tlog",
        "parents": [{"name": "muaalem-base", "path": "obadx/muaalem-model-v3_2",
                     "hub_revision": tlog_ident.BASE_REVISION}],
        "label_files": [{"path": str(path), "sha256": sha256_file(path)}],
    }
    (ident / "provenance.json").write_text(json.dumps(record), encoding="utf-8")

    assert [tlog_pool.row_key(fact) for fact in run._look_ident_facts(ident)] == [
        ("clean", "clean-00000-of-00411", 0)]

    path.write_bytes(gzip.compress(b'{"split":"clean"}\n', mtime=0))
    with pytest.raises(ValueError, match="not the digest"):
        run._look_ident_facts(ident)


# --- measure (d): the owner verdicts split the measured margins ----------------------------------


def _panel_analysis(margin: float, reference: str) -> run._Analysis:
    record = {"status": "labelled", "key": {"split": "clean", "shard_file": "s", "row": 0},
              "words": [{"margin": margin}]}
    return run._Analysis(
        record=record, comparison=None, facts=None, windows=(), window_classes=(),
        starts=(), whole=None, reference=reference, offsets=(0, len(reference)),
        flipped=(), all_agree=None, frame_count=2,
    )


def test_opposite_verdicts_place_the_same_measured_word_in_different_groups():
    from tadabur.truth_sites import HARAKA_CHARS

    fatha, damma = HARAKA_CHARS["fatha"], HARAKA_CHARS["damma"]
    frame = {"kind": "site", "teacher": "ب" + fatha, "reference": "ب" + fatha,
             "word_offsets": [0, 2], "reference_index": 0, "prescribed": "fatha"}

    right = run._verdict_group(frame, "fatha")
    wrong = run._verdict_group(frame, "damma")
    assert (right, wrong) == ("teacher_right", "teacher_wrong")

    analysis = _panel_analysis(0.5, frame["reference"])
    items = [run.PanelItem(key=("clean", "s", 0), target_word=0,
                           reference=frame["reference"], verdict_group=group)
             for group in (right, wrong)]
    report = run.panel_margins([(item, analysis) for item in items], inputs={"items": 2})

    assert report["clips"]["measured"] == 2
    assert report["margins"]["teacher_right"]["words"] == 1
    assert report["margins"]["teacher_wrong"]["words"] == 1
    assert (report["margins"]["teacher_right"]["quantiles"]
            == report["margins"]["teacher_wrong"]["quantiles"] == {"min": 0.5, "p10": 0.5,
                                                                   "median": 0.5, "p90": 0.5,
                                                                   "max": 0.5})


def test_a_panel_clip_whose_reference_moved_is_counted_not_measured():
    item = run.PanelItem(key=("clean", "s", 0), target_word=0, reference="بَ",
                         verdict_group="teacher_right")

    report = run.panel_margins([(item, _panel_analysis(0.5, "بُ"))], inputs={})

    assert report["clips"]["reference_mismatch"] == 1
    assert report["margins"]["teacher_right"] == {"words": 0, "quantiles": None}


class WindowTeacher:
    """The trainer path over ``FakeTeacher``: the windows' posteriors and their folded argmax."""

    def __init__(self, teacher):
        self.teacher = teacher

    def log_posteriors(self, windows):
        return self.teacher.span_log_posteriors(list(windows))

    def argmax(self, window):
        return run._folded_argmax(self.teacher.span_log_posteriors([window])[0])


def test_panel_only_clips_move_panel_margins_but_not_the_sample_or_its_rails(
        tmp_path, monkeypatch):
    """The gate's measures and rails are the seeded sample's, never the decoded union's.

    A panel clip that would lose a substitution is decoded with the sample (one pass), but a
    deliberately stratified -- even unclean -- panel clip must leave every sample number and
    the stop decision unchanged; it may only move ``panel_margins`` (and the union cost).
    """
    from tadabur import truth_panel
    from training import confidence_dial_fresh

    sample_clip = fx.substitution(window_hears_spike=True)
    panel_clip = fx.substitution(window_hears_spike=False)
    sample_clip.clip_id, panel_clip.clip_id = 0, 1
    clips = {0: sample_clip, 1: panel_clip}
    sample_row = {**_look_row(), "assigned_label": "sub:1", "audio_sha256": "ab" * 32}
    panel_row = {**_look_row(), "row": 1, "split": "unclean", "assigned_label": "sub:1",
                 "audio_sha256": "ab" * 32}
    rows = [sample_row, panel_row]
    by_key = {tlog_pool.row_key(row): clips[row["row"]] for row in rows}
    item = run.PanelItem(key=tlog_pool.row_key(panel_row), target_word=0,
                         reference=fx.SUBSTITUTION_REFERENCE, verdict_group="teacher_right")
    look = tmp_path / "look.jsonl"
    look.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    monkeypatch.setattr(confidence_dial_fresh, "read_look_rows", lambda path: rows)
    monkeypatch.setattr(truth_panel, "reference_from_ident", fx.reference_of)
    monkeypatch.setattr(tlog_pool, "decoder", lambda: (fx.FakeTeacher(clips), None, None))
    monkeypatch.setattr(run, "_trainer_teacher", lambda: WindowTeacher(fx.FakeTeacher(clips)))
    monkeypatch.setattr(run, "_identifier", lambda: fx.FakeIdentify(by_key))
    monkeypatch.setattr(run, "_iter_streamed_clips",
                        lambda picked, **kwargs: [(row, clips[row["row"]].audio())
                                                   for row in picked])
    monkeypatch.setattr(run, "_phonetizer_version", lambda: "pinned-1.0")
    monkeypatch.setattr(run, "_look_ident_facts", lambda ident_dir=None: [
        {**clip.ident, "split": key[0], "shard_file": key[1], "row": key[2]}
        for key, clip in by_key.items()])

    def gate(panel, name):
        monkeypatch.setattr(run, "read_panel", lambda sha: panel)
        out = tmp_path / f"{name}.json"
        code = run.main(["gate", "--look", str(look), "--cache-dir", str(tmp_path / "cache"),
                         "--d-max-seconds", str(fx.D_MAX), "--out", str(out)])
        return code, json.loads(out.read_text(encoding="utf-8"))

    sample_only = gate(run.Panel((), {}), "sample")
    joined = gate(run.Panel((item,), {}), "joined")

    assert sample_only[0] == joined[0] == 0
    for measure in ("sample", "clips", "rule_counts", "short_clips", "sukun", "blank", "flip",
                    "sub", "parity", "margins", "gap_lengths", "stop_reasons"):
        assert joined[1][measure] == sample_only[1][measure], measure
    assert joined[1]["sub"] == {"ops": 1, "no_window_spike": 0, "share": 0.0}
    assert sample_only[1]["panel_margins"]["clips"] == {}
    assert joined[1]["panel_margins"]["clips"]["measured"] == 1
    assert joined[1]["panel_margins"]["margins"]["teacher_right"]["words"] == 1
    assert (sample_only[1]["cost"]["decoded_clips"],
            joined[1]["cost"]["decoded_clips"]) == (1, 2)


# --- a short clip enters no window-agreement share ------------------------------------------------


class Gate:
    """``gate_report`` over synthetic clips with no trainer (measure (i) sees no frames)."""

    def __init__(self, *clips):
        self.clips, self.rows, by_key = {}, [], {}
        for index, clip in enumerate(clips):
            clip.clip_id = index
            self.clips[index] = clip
            row = {"split": "clean", "shard_file": "clean-00000-of-00411", "row": index,
                   "audio_sha256": "ab" * 32, "duration_s": clip.samples / 16_000}
            self.rows.append(row)
            by_key[tlog_pool.row_key(row)] = clip
        self.teacher = fx.FakeTeacher(self.clips)
        self.identify = fx.FakeIdentify(by_key)

    def report(self):
        return run.gate_report(
            [(row, self.clips[row["row"]].audio()) for row in self.rows],
            decoder=self.teacher, identify=self.identify, reference_of=fx.reference_of,
            config=CONFIG, trainer_pass=lambda window: np.zeros(0, dtype=int),
        )


def test_a_substitution_in_a_short_clip_enters_no_sub_share():
    windowed = fx.substitution(window_hears_spike=True)
    short = fx.substitution(window_hears_spike=True)
    short.samples, short.at = fx.SHORT, 2

    report = Gate(windowed, short).report()

    assert report["short_clips"]["clips"] == 1
    assert report["sub"] == {"ops": 1, "no_window_spike": 0, "share": 0.0}
    assert "sub_lost_share" not in report["stop_reasons"]
