"""The training and labelling entry points write a provenance manifest beside their outputs, and
refuse excluded lineage before they write anything else (#334, docs/adr/0014-*.md).

Training: ``distill_train.write_run_config`` is the one place a run records its warm start, so it
writes ``provenance.json`` next to ``run_config.json``. Labelling: the two merges that produce
tlog labels, ``tlog_mining.merge.merge_mined_decodes`` and ``tlog_eval_decode.merge_decodes``,
write it next to the label files they pool. The contract of the manifest itself is in
``test_lineage.py``. GPU-free: the checkpoints here are a few bytes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tadabur import tlog_eval_decode as ted
from tadabur.test_tlog_eval_decode import _manifest, _manifest_row, _parts
from tadabur.test_tlog_mining_phase_b import _merge_inputs, _write_parts
from tadabur.tlog_mining.merge import merge_mined_decodes
from training import lineage

torch = pytest.importorskip("torch")

from training import distill_train as dt  # noqa: E402

H448_SHA = "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a"
C95_SHA = "8490b63d0664827d5a2e2e3121eb4af7b22069273db39268c7638cc7d8839cd6"
MUAALEM_REVISION = "01a1ef9fbe40d144ef845101e89ff924aed3fef5"
MODELS = ("base", "h448")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _provenance(directory: Path) -> dict:
    return json.loads((directory / lineage.FILENAME).read_text(encoding="utf-8"))


def _checkpoint(tmp_path: Path, *parts: str) -> Path:
    path = tmp_path.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not really a checkpoint")
    return path


def _train_config(out_dir: Path, **overrides) -> dt.TrainConfig:
    return dt.TrainConfig(preset="h448", audio_root="clips", out_dir=str(out_dir), **overrides)


# --- training ---------------------------------------------------------------------------------


def test_a_training_run_writes_its_parents_and_data_beside_its_run_config(tmp_path):
    init = _checkpoint(tmp_path, "h448_stream", "checkpoint.pt")
    out = tmp_path / "run"
    out.mkdir()
    config = _train_config(out, stream_shards="21-23", teacher_revision=MUAALEM_REVISION)
    dt.write_run_config(out, config, init, True)
    assert (out / dt.CONFIG_FILENAME).is_file()
    manifest = _provenance(out)
    assert manifest["kind"] == "train"
    parents = manifest["parents"]
    assert {"sha256": _sha256(init)} .items() <= next(
        p for p in parents if p.get("sha256")).items()
    assert any(p.get("hub_revision") == MUAALEM_REVISION for p in parents), "the KL teacher"
    assert "21-23" in json.dumps(manifest["data_slices"])


def test_a_training_run_from_scratch_still_records_its_teacher(tmp_path):
    config = _train_config(tmp_path, teacher_revision=MUAALEM_REVISION)
    dt.write_run_config(tmp_path, config, None, False)
    assert any(p.get("hub_revision") == MUAALEM_REVISION
               for p in _provenance(tmp_path)["parents"])


def test_a_warm_start_from_a_forbidden_path_is_refused_before_anything_is_written(tmp_path):
    init = _checkpoint(tmp_path, "issue-252", "runs", "consonant3_candidate", "checkpoint.pt")
    out = tmp_path / "run"
    out.mkdir()
    with pytest.raises(SystemExit):
        dt.write_run_config(out, _train_config(out), init, True)
    assert not (out / lineage.FILENAME).exists()


def test_a_warm_start_whose_bytes_hash_to_a_forbidden_sha_is_refused(tmp_path, monkeypatch):
    # a renamed copy of an excluded checkpoint is still that checkpoint
    init = _checkpoint(tmp_path, "innocent_name", "checkpoint.pt")
    monkeypatch.setitem(lineage.FORBIDDEN_SHA256, _sha256(init), "stand-in")
    out = tmp_path / "run"
    out.mkdir()
    with pytest.raises(SystemExit) as refusal:
        dt.write_run_config(out, _train_config(out), init, True)
    assert _sha256(init) in str(refusal.value)
    assert not (out / lineage.FILENAME).exists()


# --- labelling --------------------------------------------------------------------------------


def _merge_mined(tmp_path: Path) -> Path:
    rows, listed = _merge_inputs(tmp_path)
    _write_parts(tmp_path / "parts", rows, models=MODELS)
    (tmp_path / "parts" / "h448.identity.json").write_text(
        json.dumps({"identity": {"checkpoint_sha256": H448_SHA, "model_ref": "h448"}}),
        encoding="utf-8")
    out = tmp_path / "out"
    merge_mined_decodes(tmp_path / "parts", out, rows=rows, unphonetizable=listed,
                        provenance={"code_sha": "abc"}, models=MODELS)
    return out


def test_the_mined_merge_writes_a_label_manifest_hashing_every_label_file(tmp_path):
    out = _merge_mined(tmp_path)
    manifest = _provenance(out)
    assert manifest["kind"] == "label"
    label_files = {Path(item["path"]).name: item["sha256"] for item in manifest["label_files"]}
    assert label_files == {f"tlog.mined.{model}.jsonl.gz": _sha256(out / f"tlog.mined.{model}.jsonl.gz")
                           for model in MODELS}
    assert any(p.get("sha256") == H448_SHA for p in manifest["parents"])


def test_the_mined_merge_refuses_labels_decoded_by_forbidden_weights(tmp_path):
    rows, listed = _merge_inputs(tmp_path)
    _write_parts(tmp_path / "parts", rows, models=MODELS)
    (tmp_path / "parts" / "h448.identity.json").write_text(
        json.dumps({"identity": {"checkpoint_sha256": C95_SHA, "model_ref": "h448"}}),
        encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as refusal:
        merge_mined_decodes(tmp_path / "parts", out, rows=rows, unphonetizable=listed,
                            provenance={"code_sha": "abc"}, models=MODELS)
    assert C95_SHA in str(refusal.value)
    assert not out.exists() or not list(out.iterdir()), "no tainted label file is left behind"


def test_the_look_merge_writes_a_label_manifest_hashing_every_label_file(tmp_path):
    rows = [_manifest_row(index) for index in (4, 1, 3)]
    out = tmp_path / "decodes"
    ted.merge_decodes(_parts(tmp_path, rows), out, manifest_path=_manifest(tmp_path, rows),
                      provenance={"code_sha": "c" * 40}, models=MODELS)
    manifest = _provenance(out)
    assert manifest["kind"] == "label"
    assert [parent["name"] for parent in manifest["parents"]] == list(MODELS)
    label_files = {Path(item["path"]).name: item["sha256"] for item in manifest["label_files"]}
    assert label_files == {f"tlog.look.{model}.jsonl.gz": _sha256(out / f"tlog.look.{model}.jsonl.gz")
                           for model in MODELS}
