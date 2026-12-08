"""The run's (h2) sub-op diagnostics: shard heads, the run summary, and the mapping-loss stop.

Unlocked; adds to the locked ``test_tlog_label_run.py`` without editing it. The counts use the
gate's own definition (:func:`training.tlog_label_run._sub_op_counts`), so the run's stop can
never drift from measure (h2). The diagnostics live in the group heads and the summary file;
the label records and the manifest are not touched.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tadabur import tlog_pool, tlog_schedule
from tadabur.phoneme_vocab import PHONEME_CHAR_TO_ID, PHONEME_PAD_ID
from tadabur.tlog_index import sha256_file
from training import tlog_label_run as run
from training import tlog_label_run_fixtures as fx
from training import tlog_labeller as tl

FATHA, DAMMA = "َ", "ُ"
FATHA_ID = PHONEME_CHAR_TO_ID[FATHA]
DAMMA_ID = PHONEME_CHAR_TO_ID[DAMMA]
B_ID = PHONEME_CHAR_TO_ID["ب"]
CONFIG = run.RunConfig(unsure_margin=1.0, max_sukun_frames=2, hop_samples=fx.HOP,
                       d_max_seconds=fx.D_MAX)


def _run(world, tmp_path, **overrides):
    return run.run_labels(**{**world.kwargs(tmp_path, CONFIG),
                             "subops_report": tmp_path / "subops.json", **overrides})


def _outcomes(window_sets):
    """One word's one ``sub_haraka`` op, its candidate frames read through ``window_sets``."""
    return tl.sub_op_outcomes(
        [["sub_haraka", 0, FATHA, DAMMA]], (0, 10), [(4, 4)], {0: 0}, window_sets)


def _heads(groups):
    return [json.loads(Path(path).read_text(encoding="utf-8").splitlines()[0])
            for path in sorted(Path(groups).glob("*.group.jsonl"))]


# --- the counts are the gate's own ---------------------------------------------------------------


def test_the_counts_split_every_lost_op_by_its_kind_and_cause():
    counts = run._sub_op_counts([
        *_outcomes([frozenset({DAMMA_ID})] * 10),          # kept
        *_outcomes([frozenset({PHONEME_PAD_ID})] * 10),    # blank
        *_outcomes([frozenset({B_ID})] * 10),              # third class
        *_outcomes([frozenset()] * 10),                    # uncovered
    ])

    assert counts == {
        "ops": 4,
        "no_window_spike": 3,
        "by_kind": {"sub_haraka": {"ops": 4, "no_window_spike": 3}},
        "by_cause": {"blank": 1, "third_class": 1, "uncovered": 1, "neighbour": 0},
    }


def test_mapping_loss_is_uncovered_plus_neighbour_and_nothing_else():
    blank = run._sub_op_counts(_outcomes([frozenset({PHONEME_PAD_ID})] * 10))
    third = run._sub_op_counts(_outcomes([frozenset({B_ID})] * 10))
    uncovered = run._sub_op_counts(_outcomes([frozenset()] * 10))
    # Two ops on one anchor span: the earlier owns the frame, so the later is a neighbour loss.
    neighbour = run._sub_op_counts(tl.sub_op_outcomes(
        [["sub_haraka", 0, FATHA, DAMMA], ["sub_haraka", 1, FATHA, DAMMA]],
        (0, 10), [(4, 4), (4, 4)], {0: 0, 1: 1}, [frozenset({FATHA_ID})] * 10))

    assert run._mapping_loss(blank) == run._mapping_loss(third) == 0
    assert run._mapping_loss(uncovered) == run._mapping_loss(neighbour) == 1
    assert run._subops_summary(uncovered)["mapping_loss"] == 1


# --- per-shard persistence and the run summary ---------------------------------------------------

#: The split-pair substitution's counts: one `sub_haraka` op, lost to a window hearing blank.
SUBSTITUTION_COUNTS = {
    "ops": 1,
    "no_window_spike": 1,
    "by_kind": {"sub_haraka": {"ops": 1, "no_window_spike": 1}},
    "by_cause": {"blank": 1, "third_class": 0, "uncovered": 0, "neighbour": 0},
}


def _world_with_a_substitution():
    """``fx.World`` whose first prefix clip is the substitution, so the run has one lost op.

    Without it every fixture word is ``agree`` and the persistence tests would pass with
    ``collect_sub_ops`` deleted from the producer -- the R9 defect they exist to catch.
    """
    world = fx.World()
    row = world.prefix[0]
    position = world.order.index(row)
    clip = fx.substitution(window_hears_spike=False)
    clip.clip_id = position
    world.clips[position] = clip
    world.clips_by_key[tlog_pool.row_key(row)] = clip
    world.by_audio[fx.audio_bytes(row)] = clip
    return world


def test_a_shard_with_a_substitution_persists_its_non_zero_counts(tmp_path):
    _run(_world_with_a_substitution(), tmp_path)

    heads = _heads(tmp_path / "groups")
    nonzero = [head["sub_ops"] for head in heads if head["sub_ops"]["ops"]]

    assert len(heads) == len(fx.SHARDS)
    assert all(set(head["sub_ops"]) == {"ops", "no_window_spike", "by_kind", "by_cause"}
               for head in heads)
    assert nonzero == [SUBSTITUTION_COUNTS]


def test_the_run_summary_sums_the_non_zero_group_counts(tmp_path):
    _run(_world_with_a_substitution(), tmp_path)

    summary = json.loads((tmp_path / "subops.json").read_text(encoding="utf-8"))
    heads = _heads(tmp_path / "groups")

    assert summary["ops"] == sum(head["sub_ops"]["ops"] for head in heads) == 1
    assert summary["by_cause"]["blank"] == 1
    assert summary["mapping_loss"] == (summary["by_cause"]["uncovered"]
                                       + summary["by_cause"]["neighbour"]) == 0
    assert sum(summary["by_cause"].values()) == summary["no_window_spike"]


def test_a_resumed_run_reuses_the_shard_counts_without_decoding(tmp_path):
    world = _world_with_a_substitution()
    manifest = _run(world, tmp_path)
    summary = json.loads((tmp_path / "subops.json").read_text(encoding="utf-8"))
    world.teacher.whole_calls.clear()
    world.teacher.window_calls.clear()

    again = _run(world, tmp_path, out_dir=tmp_path / "labels-again")

    assert summary["ops"] == 1
    assert world.teacher.whole_calls == [] and world.teacher.window_calls == []
    assert json.loads((tmp_path / "subops.json").read_text(encoding="utf-8")) == summary
    assert sha256_file(again) == sha256_file(manifest)


class _StubAnalysis:
    def __init__(self, record, outcomes):
        self.record = record
        self.sub_ops = outcomes
        self.facts = None


def test_the_shard_producer_asks_for_and_persists_the_sub_ops(monkeypatch, tmp_path):
    world = fx.World()
    row = world.prefix[0]
    outcome = _outcomes([frozenset()] * 10)[0]  # uncovered: a mapping loss
    calls = {}

    def fake_analyse(*args, **kwargs):
        calls.update(kwargs)
        return _StubAnalysis({"key": {"split": row["split"]}}, (outcome,))

    monkeypatch.setattr(run, "_analyse", fake_analyse)
    group = run._produce_shard(
        tlog_schedule.shard_of(row), [row], stamp={}, config=CONFIG,
        decoder=world.teacher, identify=world.identify, reference_of=fx.reference_of,
        stream=world.stream, load_audio=world.load_audio, cache_dir=tmp_path / "cache")
    path = tmp_path / "shard.group.jsonl"
    run._write_group(group, path)
    head = json.loads(path.read_text(encoding="utf-8").splitlines()[0])

    assert calls["collect_sub_ops"] is True
    assert head["sub_ops"] == group["sub_ops"] == {
        "ops": 1,
        "no_window_spike": 1,
        "by_kind": {"sub_haraka": {"ops": 1, "no_window_spike": 1}},
        "by_cause": {"blank": 0, "third_class": 0, "uncovered": 1, "neighbour": 0},
    }


def test_the_label_manifest_does_not_carry_the_diagnostics(tmp_path):
    manifest = json.loads(Path(_run(fx.World(), tmp_path)).read_text(encoding="utf-8"))

    assert "sub_ops" not in manifest["statistics"]


def test_the_summary_is_written_before_a_failed_publication(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("the label set could not be published")

    monkeypatch.setattr(run.tlog_labels, "write_label_set", fail)

    with pytest.raises(RuntimeError):
        _run(fx.World(), tmp_path)

    assert (tmp_path / "subops.json").is_file()


# --- the finished run's mapping-loss stop --------------------------------------------------------


class _Fingerprint:
    def as_dict(self):
        return {"model": "stub"}


class _Decoder:
    def fingerprint(self, spans):
        return _Fingerprint()


class _Teacher:
    def log_posteriors(self, windows):
        return []


def _cli_ready(monkeypatch, tmp_path, mapping_loss):
    from tadabur import tlog_fresh, tlog_pool, tlog_schedule

    monkeypatch.setattr(tlog_fresh, "load_training_v2_rows", lambda: [])
    monkeypatch.setattr(tlog_fresh, "sealed_row_keys", lambda: set())
    monkeypatch.setattr(tlog_schedule, "read_schedule", lambda: object())
    monkeypatch.setattr(tlog_pool, "decoder", lambda: (_Decoder(), None, None))
    monkeypatch.setattr(run, "_trainer_teacher", lambda: _Teacher())
    monkeypatch.setattr(run, "_identifier", lambda: lambda row, text: {})
    monkeypatch.setattr(run, "_phonetizer_version", lambda: "pinned-1.0")
    monkeypatch.setattr(run, "_head_commit", lambda: "c" * 40)
    report = tmp_path / "subops.json"
    summary = {
        "ops": 2, "no_window_spike": mapping_loss,
        "by_kind": {"sub_haraka": {"ops": 2, "no_window_spike": mapping_loss}},
        "by_cause": {"blank": 0, "third_class": 0, "uncovered": mapping_loss, "neighbour": 0},
        "mapping_loss": mapping_loss,
    }

    def fake_run_labels(**kwargs):
        assert kwargs["subops_report"] == report
        report.write_text(json.dumps(summary), encoding="utf-8")
        return tmp_path / "manifest.json"

    monkeypatch.setattr(run, "run_labels", fake_run_labels)
    return report


def _cli_args(tmp_path, report):
    return ["run", "--rows", "3", "--unsure-margin", "0.5", "--max-sukun-frames", "4",
            "--d-max-seconds", str(fx.D_MAX), "--out-dir", str(tmp_path / "labels"),
            "--groups-dir", str(tmp_path / "groups"), "--cache-dir", str(tmp_path / "cache"),
            "--subops-report", str(report)]


def test_the_finished_run_exits_two_on_mapping_loss(tmp_path, monkeypatch, capsys):
    report = _cli_ready(monkeypatch, tmp_path, mapping_loss=1)

    code = run.main(_cli_args(tmp_path, report))

    assert code == 2
    assert "FAIL mapping loss 1" in capsys.readouterr().out


def test_a_finished_run_with_no_mapping_loss_exits_zero(tmp_path, monkeypatch, capsys):
    report = _cli_ready(monkeypatch, tmp_path, mapping_loss=0)

    code = run.main(_cli_args(tmp_path, report))

    assert code == 0
    assert "FAIL" not in capsys.readouterr().out
