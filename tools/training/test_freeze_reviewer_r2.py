"""Reviewer r2 regressions for the freeze record schema and the guard (#348, PR 1).

Covers the signed-constant table, G1's one canonical power, non-finite values anywhere
including input extensions, arm-file path binding, and legacy checkpoint arm identification.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tadabur.muaalem")

from training import decoding as dc  # noqa: E402
from training import distill_student as ds  # noqa: E402
from training import freeze_fixtures as fixtures  # noqa: E402
from training import freeze_record  # noqa: E402

CPU = torch.device("cpu")
TINY = "freeze-r2-tiny"
SPEC = ds.StudentSpec(TINY, hidden_size=32, intermediate_size=64, num_attention_heads=2,
                      num_hidden_layers=2)
REFUSED = (SystemExit, RuntimeError, ValueError)


def _set(record: dict, dotted: str, value) -> dict:
    *parents, leaf = dotted.split(".")
    holder = record
    for key in parents:
        holder = holder[key]
    holder[leaf] = value
    return record


# --- R2.2: every signed constant in one table -------------------------------------------------


def _changed(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 0.1
    if isinstance(value, list):
        return [_changed(item) for item in value]
    if isinstance(value, str):
        if re.fullmatch(r"[0-9a-f]{64}", value):
            return "0" * 64 if value != "0" * 64 else "1" * 64
        return value + "-changed"
    raise TypeError(value)


@pytest.mark.parametrize("dotted, expected, source", freeze_record.SIGNED_CONSTANTS,
                         ids=[entry[0] for entry in freeze_record.SIGNED_CONSTANTS])
def test_changing_any_signed_constant_is_refused(dotted, expected, source):
    record = _set(copy.deepcopy(fixtures.valid_record()), dotted, _changed(expected))

    with pytest.raises(ValueError, match=re.escape(dotted)):
        freeze_record.validate(record)


# --- R1.5: G1's canonical power, and no non-finite number anywhere ----------------------------


def test_an_amended_g1_margin_keeps_its_explicit_probability_under_the_gate():
    record = fixtures.valid_record()
    record["g1"].update(p_10=0.5, p_15=0.6, margin_pts=-20,
                        owner_amendment={"date": "2026-12-24", "margin_pts": -20,
                                         "reason": "power fell short at -15"})
    record["power"]["per_bar"]["G1"] = 0.5

    with pytest.raises(ValueError, match=r"power\.per_bar\.G1"):
        freeze_record.validate(record)

    record["remedies"] = [{"kind": "owner_amendment", "bar": "G1", "commit": "a" * 40,
                           "date": "2026-12-24"}]
    assert freeze_record.validate(record) is None


def test_a_nan_in_an_input_extension_is_refused():
    record = fixtures.valid_record()
    record["inputs"]["fresh_meta"]["extension"] = float("nan")

    with pytest.raises(ValueError, match=r"inputs\.fresh_meta\.extension"):
        freeze_record.validate(record)


def test_a_non_finite_value_in_an_additional_input_entry_is_refused():
    record = fixtures.valid_record()
    record["inputs"]["look_mistake_extension"] = {
        "path": "data/look_mistake_extension.json", "sha256": "a" * 64,
        "count": float("inf")}

    with pytest.raises(ValueError, match=r"inputs\.look_mistake_extension\.count"):
        freeze_record.validate(record)


def test_an_additional_input_entry_has_the_same_shape_as_the_required_ones():
    record = fixtures.valid_record()
    record["inputs"]["look_mistake_extension"] = {"path": "data/extension.json"}

    with pytest.raises(ValueError, match=r"inputs\.look_mistake_extension\.sha256"):
        freeze_record.validate(record)


# --- R1.6: the arm-file path is bound to the committed file ------------------------------------


def _arms_checkout(tmp_path, monkeypatch, *, steps: int = fixtures.ARM_STEPS) -> Path:
    root = tmp_path / "arms-checkout"
    arms = root / "tools" / "training" / "arms"
    arms.mkdir(parents=True)
    for arm in ("control", "labels_sukun"):
        (arms / f"{arm}.json").write_text(
            json.dumps({"arm": arm, "steps": steps, "ema_decay": 0.999}, sort_keys=True) + "\n",
            encoding="utf-8")
    git = ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=t@example.com",
           "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q"], check=True, capture_output=True)
    subprocess.run([*git, "add", "."], check=True, capture_output=True)
    subprocess.run([*git, "commit", "-qm", "arms"], check=True, capture_output=True)
    monkeypatch.setattr(freeze_record, "ARMS_DIR", arms)
    return arms


def _bound_record(arms: Path) -> dict:
    record = fixtures.valid_record()
    for arm in ("control", "labels_sukun"):
        blob = subprocess.run(
            ["git", "-C", str(arms.parents[2]), "show",
             f"HEAD:tools/training/arms/{arm}.json"],
            check=True, capture_output=True).stdout
        record["inputs"][f"arm_file_{arm}"]["sha256"] = hashlib.sha256(blob).hexdigest()
    return record


def test_an_arm_file_path_naming_another_arms_file_is_refused(tmp_path, monkeypatch):
    arms = _arms_checkout(tmp_path, monkeypatch)
    record = _bound_record(arms)
    record["inputs"]["arm_file_control"]["path"] = "tools/training/arms/labels_sukun.json"

    with pytest.raises(ValueError, match=r"inputs\.arm_file_control\.path"):
        freeze_record.validate(record)


# --- R2.1: a legacy-encoding checkpoint is still identified as an arm --------------------------


@pytest.fixture
def legacy_arm_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setitem(ds.PRESETS, TINY, SPEC)
    torch.manual_seed(0)
    state = {k: v.clone() for k, v in ds.build_student(SPEC).state_dict().items()}
    path = tmp_path / "legacy-arm.pt"
    torch.save({"config": {"preset": TINY, "arm": "control"}, "student": state, "step": 5},
               path, _use_new_zipfile_serialization=False)
    return path


def test_a_legacy_encoding_arm_checkpoint_is_identified_as_an_arm(legacy_arm_checkpoint):
    from training import freeze_guard

    assert freeze_guard._identity(legacy_arm_checkpoint) == "arm:control"


def test_a_legacy_encoding_arm_is_refused_with_no_evaluation_set(
        legacy_arm_checkpoint, monkeypatch):
    def loaded(*args, **kwargs):
        raise AssertionError("weights were loaded before the guard refused")

    monkeypatch.setattr(dc, "load_student_from_checkpoint", loaded)

    with pytest.raises(REFUSED, match="refusing"):
        dc.Decoder.load(legacy_arm_checkpoint, CPU, weights_dtype="fp32")
