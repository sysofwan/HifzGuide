"""The guard allows a ``labels_sukun`` arm only at the signed ``tau_s`` schedule.

Principal r11 §2 edit (b) and reviewer r1 R1.3: prereg §3 makes tau_s untunable, 0.5 with 0.1 and
0.9 reported. The schema (``freeze_record.validate``) fixes exactly that schedule, so a record
cannot move it; the guard allows those three values on an evaluation set and refuses any other
before any weight is loaded.
"""

from __future__ import annotations

import hashlib
import json
import subprocess

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tadabur.muaalem")

from training import decoding as dc  # noqa: E402
from training import distill_student as ds  # noqa: E402
from training import external_decode as ed  # noqa: E402
from training import freeze_fixtures as fixtures  # noqa: E402

CPU = torch.device("cpu")
TINY = "freeze-tau-tiny"
SPEC = ds.StudentSpec(TINY, hidden_size=32, intermediate_size=64, num_attention_heads=2,
                      num_hidden_layers=2)
FREEZE_NAME = "clean-tlog-freeze.md"
RECORD_NAME = "clean-tlog-freeze.json"
REFUSED = (SystemExit, RuntimeError, ValueError)


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=test", "-c",
                    "user.email=test@example.com", "-c", "commit.gpgsign=false", *args],
                   check=True, capture_output=True)


def _commit_file(root, name: str, text: str) -> None:
    path = root / "docs" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    _git(root, "add", f"docs/{name}")
    _git(root, "commit", "-qm", f"add {name}")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    from training import freeze_guard

    root = tmp_path / "checkout"
    (root / "docs").mkdir(parents=True)
    (root / "README.md").write_text("repo\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "README.md")
    _git(root, "commit", "-qm", "init")
    monkeypatch.setattr(freeze_guard, "REPO_ROOT", root)
    monkeypatch.setattr(freeze_guard, "FREEZE_DOC", root / "docs" / FREEZE_NAME)
    monkeypatch.setattr(freeze_guard, "FREEZE_RECORD", root / "docs" / RECORD_NAME)
    return root


@pytest.fixture
def keeper(tmp_path, monkeypatch):
    monkeypatch.setitem(ds.PRESETS, TINY, SPEC)
    torch.manual_seed(0)
    state = {k: v.clone() for k, v in ds.build_student(SPEC).state_dict().items()}
    payload = {
        "config": {"preset": TINY, "arm": "labels_sukun"},
        "student": state,
        "step": 5,
        "ema_state": {"decay": 0.9, "step": 1, "shadow": {
            name: value + 1.0 for name, value in state.items() if value.is_floating_point()}},
    }
    path = tmp_path / "keeper.pt"
    torch.save(payload, path)
    return path


def _publish_freeze(repo, keeper, *, tau_s: dict | None = None) -> None:
    record = fixtures.valid_record(
        labels_sukun_sha256=hashlib.sha256(keeper.read_bytes()).hexdigest())
    if tau_s is not None:
        record["tau_s"] = tau_s
    text = json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    _commit_file(repo, RECORD_NAME, text)
    _commit_file(repo, FREEZE_NAME,
                 f"# Freeze\n\nRecord: docs/{RECORD_NAME}, SHA-256 {sha}\n")


class Reached(Exception):
    """The guard let the decode reach the weight loader."""


@pytest.fixture
def weights_reached(monkeypatch):
    def reached(*args, **kwargs):
        raise Reached
    monkeypatch.setattr(dc, "load_student_from_checkpoint", reached)


@pytest.fixture
def weights_must_not_load(monkeypatch):
    def loaded(*args, **kwargs):
        raise AssertionError("weights were loaded before the guard refused")
    monkeypatch.setattr(dc, "load_student_from_checkpoint", loaded)


def _load(keeper, tau_s, evaluation_set="qdat"):
    return dc.Decoder.load(keeper, CPU, weights_dtype="fp32", use_ema=True, tau_s=tau_s,
                           evaluation_set=evaluation_set)


@pytest.mark.parametrize("tau_s", [0.1, 0.5, 0.9])
def test_a_labels_sukun_decode_at_the_records_tau_s_values_reaches_the_loader(
        repo, keeper, weights_reached, tau_s):
    _publish_freeze(repo, keeper)

    with pytest.raises(Reached):
        _load(keeper, tau_s)


@pytest.mark.parametrize("tau_s", [0.7, 0.0, 1.0])
def test_a_labels_sukun_decode_at_another_tau_s_is_refused_before_weights_load(
        repo, keeper, weights_must_not_load, tau_s):
    _publish_freeze(repo, keeper)

    with pytest.raises(REFUSED, match="tau_s") as refusal:
        _load(keeper, tau_s)
    assert FREEZE_NAME in str(refusal.value)


@pytest.mark.parametrize("tau_s", [0.1, 0.2, 0.5, 0.7, 0.8, 0.9])
@pytest.mark.parametrize("record_tau_s", [
    {"value": 0.7, "reported": [0.1, 0.9]},
    {"value": 0.5, "reported": [0.2, 0.8]},
    {"value": 0.5, "reported": [0.1, 0.9, 0.7]},
], ids=["another value", "other reported thresholds", "an extra reported threshold"])
def test_a_record_cannot_authorise_a_threshold_the_signed_schedule_does_not_have(
        repo, keeper, weights_must_not_load, record_tau_s, tau_s):
    """Prereg §3 fixes tau_s 0.5 and reports 0.1 and 0.9: the schema refuses any other
    schedule, so the freeze is invalid and nothing decodes under it, at any threshold."""
    _publish_freeze(repo, keeper, tau_s=record_tau_s)

    with pytest.raises(REFUSED, match="tau_s"):
        _load(keeper, tau_s)


def test_load_decoders_forwards_and_checks_a_specs_tau_s(repo, keeper, weights_must_not_load):
    _publish_freeze(repo, keeper)
    spec = ed.ModelSpec(str(keeper), use_ema=True, tau_s=0.7)

    with pytest.raises(REFUSED, match="tau_s"):
        ed.load_decoders(lambda name: repo / f"{name}.identity.json", {"arm": spec},
                         evaluation_set="qdat")


def test_a_control_arm_is_not_bound_to_the_labels_sukun_tau_s_values(
        repo, tmp_path, monkeypatch, weights_reached):
    from training import freeze_fixtures

    monkeypatch.setitem(ds.PRESETS, TINY, SPEC)
    torch.manual_seed(0)
    state = {k: v.clone() for k, v in ds.build_student(SPEC).state_dict().items()}
    control = tmp_path / "control.pt"
    torch.save({"config": {"preset": TINY, "arm": "control"}, "student": state, "step": 5,
                "ema_state": {"decay": 0.9, "step": 1, "shadow": {
                    name: value + 1.0 for name, value in state.items()
                    if value.is_floating_point()}}}, control)
    record = freeze_fixtures.valid_record(
        control_sha256=hashlib.sha256(control.read_bytes()).hexdigest(),
        labels_sukun_sha256=hashlib.sha256(control.read_bytes()).hexdigest())
    text = json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    _commit_file(repo, RECORD_NAME, text)
    _commit_file(repo, FREEZE_NAME,
                 f"# Freeze\n\nRecord: docs/{RECORD_NAME}, SHA-256 {sha}\n")

    with pytest.raises(Reached):
        dc.Decoder.load(control, CPU, weights_dtype="fp32", use_ema=True, tau_s=0.7,
                        evaluation_set="qdat")


# --- reviewer r1 R1.7: a threshold-bearing spec goes through identity writing ---------------------


class _GatedDecoder:
    """A decoder at ``tau_s`` whose fingerprint is the frozen protocol's, as a real one's would be."""

    def __init__(self, ref: str, tau_s: float):
        self.ref, self.tau_s = ref, tau_s

    def fingerprint(self, mode: str):
        from training import truth_baseline as tb
        from training.decoding import DecodeFingerprint

        return DecodeFingerprint(
            model=self.ref, mode=mode, weights_dtype=tb.WEIGHTS_DTYPE, batch_size=tb.BATCH_SIZE,
            device_type=tb.DEVICE_TYPE, autocast=tb.DEVICE_TYPE == "cuda",
            policy=tb.INFERENCE_POLICY, tau_s=self.tau_s)


def _fake_loader(monkeypatch, decoded_at: float):
    monkeypatch.setattr(dc.Decoder, "load", classmethod(
        lambda cls, model_ref, device, **kw: _GatedDecoder(model_ref, decoded_at)))


def test_load_decoders_writes_the_identity_of_a_decoder_at_the_specs_tau_s(
        tmp_path, keeper, monkeypatch):
    _fake_loader(monkeypatch, 0.5)
    identity = tmp_path / "arm.identity.json"

    decoders = ed.load_decoders(lambda name: identity,
                                {"arm": ed.ModelSpec(str(keeper), use_ema=True, tau_s=0.5)})

    assert decoders["arm"].tau_s == 0.5
    record = json.loads(identity.read_text(encoding="utf-8"))
    assert {fingerprint["tau_s"] for fingerprint in record["fingerprints"].values()} == {0.5}
    assert record["identity"]["weights"] == "ema"


def test_load_decoders_refuses_a_decoder_whose_gate_is_not_the_specs(
        tmp_path, keeper, monkeypatch):
    _fake_loader(monkeypatch, 0.7)
    identity = tmp_path / "arm.identity.json"

    with pytest.raises(ValueError):
        ed.load_decoders(lambda name: identity,
                         {"arm": ed.ModelSpec(str(keeper), use_ema=True, tau_s=0.5)})

    assert not identity.exists()


def test_a_spec_with_no_tau_s_keeps_the_pre_arm_fingerprint(tmp_path, keeper, monkeypatch):
    """A 43-class decoder has no gate: its fingerprint has no ``tau_s`` key and still matches."""
    from training import truth_baseline as tb
    from training.decoding import DecodeFingerprint

    class Ungated:
        def fingerprint(self, mode):
            return DecodeFingerprint(
                model=str(keeper), mode=mode, weights_dtype=tb.WEIGHTS_DTYPE,
                batch_size=tb.BATCH_SIZE, device_type=tb.DEVICE_TYPE,
                autocast=tb.DEVICE_TYPE == "cuda", policy=tb.INFERENCE_POLICY)

    monkeypatch.setattr(dc.Decoder, "load", classmethod(lambda cls, model_ref, device, **kw: Ungated()))
    identity = tmp_path / "arm.identity.json"

    ed.load_decoders(lambda name: identity, {"arm": ed.ModelSpec(str(keeper))})

    record = json.loads(identity.read_text(encoding="utf-8"))
    assert all("tau_s" not in fingerprint for fingerprint in record["fingerprints"].values())
