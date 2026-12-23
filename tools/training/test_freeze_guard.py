"""No #346 arm is decoded on an evaluation set before ``docs/clean-tlog-freeze.md`` is committed
(#348 guard slice; #345 pre-registration §6), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* ``training.freeze_guard`` is the one shared check. ``EVALUATION_SETS`` names the #345
  evaluation sets (at least ``fresh.look``, ``fresh.confirm.1``, ``fresh.confirm.2``,
  ``truth_panel``, ``look_mistakes``, ``deliberate_takes``, ``qdat``, ``probe_pairs``).
  ``require_frozen(model_ref, evaluation_set)`` returns ``None`` when the model may be decoded on
  that set and otherwise raises ``SystemExit`` (or a ``RuntimeError``/``ValueError``) whose message
  says why. It has no bypass parameter, flag or environment switch.
* The freeze is ``FREEZE_DOC`` (``docs/clean-tlog-freeze.md`` under ``REPO_ROOT``). Both are module
  attributes read **at call time** (a test points them at a throwaway git repo), and the freeze
  counts only when it is tracked, matches the index and matches HEAD
  (``tadabur.tlog_index.require_committed``). Every refusal names ``clean-tlog-freeze.md``.
* A checkpoint file is an arm when its own recorded config says so (``config["arm"]`` is
  ``control`` or ``labels_sukun``); its path or directory name never decides. Snapshots and raw or
  EMA weights are the same file, so they are all arms. A pinned baseline is the base Muaalem hub id
  ``obadx/muaalem-model-v3_2`` or a checkpoint whose SHA-256 is ``freeze_guard.H448_SHA256``
  (read at call time). Anything else -- a checkpoint with no arm in its config, an unreadable file,
  a saved model directory (an export), another hub id -- has an unknown identity: refused on an
  evaluation set before and after the freeze, with a message that says "identity" and names the
  freeze doc too.
* ``Decoder.load(..., evaluation_set=None)`` and ``external_decode.load_decoders(...,
  evaluation_set=None)`` take the new keyword, default ``None``, and ``None`` behaves exactly as
  before. With a name, the check runs **before any weight is loaded**. An unknown name is refused
  for every model (a typo cannot skip the guard).
"""

from __future__ import annotations

import hashlib
import inspect
import subprocess

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tadabur.muaalem")

from training import decoding as dc  # noqa: E402
from training import distill_student as ds  # noqa: E402
from training import external_decode as ed  # noqa: E402

CPU = torch.device("cpu")
TINY = "freeze-tiny"
SPEC = ds.StudentSpec(TINY, hidden_size=32, intermediate_size=64, num_attention_heads=2,
                      num_hidden_layers=2)
BASE_MODEL = "obadx/muaalem-model-v3_2"
FREEZE_NAME = "clean-tlog-freeze.md"
ARMS = ("control", "labels_sukun")
SETS = ("fresh.look", "fresh.confirm.1", "fresh.confirm.2", "truth_panel", "look_mistakes",
        "deliberate_takes", "qdat", "probe_pairs")
#: What a refusal may raise; the message is what each test pins.
REFUSED = (SystemExit, RuntimeError, ValueError)


@pytest.fixture(autouse=True)
def tiny_preset(monkeypatch):
    monkeypatch.setitem(ds.PRESETS, TINY, SPEC)


@pytest.fixture(scope="module")
def extractor_dir(tmp_path_factory):
    """The feature extractor a checkpoint load fetches, saved locally so nothing downloads."""
    from transformers import SeamlessM4TFeatureExtractor

    directory = tmp_path_factory.mktemp("extractor")
    SeamlessM4TFeatureExtractor().save_pretrained(directory)
    return directory


@pytest.fixture(autouse=True)
def offline_extractor(monkeypatch, extractor_dir):
    monkeypatch.setattr(dc, "STUDENT_FEATURE_EXTRACTOR", str(extractor_dir))


@pytest.fixture
def weights_must_not_load(monkeypatch):
    """A refusal comes before any weight is read: loading one fails the test with another error."""
    def loaded(*args, **kwargs):
        raise AssertionError("weights were loaded before the guard refused")

    monkeypatch.setattr(dc, "load_student_from_checkpoint", loaded)
    monkeypatch.setattr(dc, "load_hf_model", loaded)


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=test", "-c",
                    "user.email=test@example.com", "-c", "commit.gpgsign=false", *args],
                   check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A throwaway git repo standing in for the checkout, with no freeze doc in it."""
    from training import freeze_guard

    root = tmp_path / "checkout"
    (root / "docs").mkdir(parents=True)
    (root / "README.md").write_text("repo\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "README.md")
    _git(root, "commit", "-qm", "init")
    monkeypatch.setattr(freeze_guard, "REPO_ROOT", root)
    monkeypatch.setattr(freeze_guard, "FREEZE_DOC", root / "docs" / FREEZE_NAME)
    return root


def _freeze(root, state: str) -> None:
    """Put the freeze doc in ``state``: only ``committed`` is a freeze."""
    doc = root / "docs" / FREEZE_NAME
    if state == "missing":
        return
    doc.write_text("frozen\n", encoding="utf-8")
    if state == "untracked":
        return
    _git(root, "add", f"docs/{FREEZE_NAME}")
    if state == "staged":
        return
    _git(root, "commit", "-qm", "freeze")
    if state == "modified":
        doc.write_text("edited after the freeze\n", encoding="utf-8")
    elif state == "staged_edit":
        doc.write_text("edited after the freeze\n", encoding="utf-8")
        _git(root, "add", f"docs/{FREEZE_NAME}")
    elif state == "deleted":
        doc.unlink()
    else:
        assert state == "committed", state


NOT_FROZEN = ("missing", "untracked", "staged", "modified", "staged_edit", "deleted")


def _checkpoint(path, *, arm: str | None = None, ema: bool = False, **config):
    """A tiny student checkpoint at ``path`` whose own config records ``arm`` (when given)."""
    torch.manual_seed(0)
    state = {k: v.clone() for k, v in ds.build_student(SPEC).state_dict().items()}
    payload = {"config": {"preset": TINY, **({} if arm is None else {"arm": arm}), **config},
               "student": state, "step": 5}
    if ema:
        payload["ema_state"] = {"decay": 0.9, "step": 1, "shadow": {
            name: value + 1.0 for name, value in state.items() if value.is_floating_point()}}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def _load(ref, evaluation_set, **kwargs):
    return dc.Decoder.load(ref, CPU, weights_dtype="fp32", evaluation_set=evaluation_set,
                           **kwargs)


# --- an arm is refused until the freeze is committed ------------------------------------------


@pytest.mark.parametrize("state", NOT_FROZEN)
@pytest.mark.parametrize("arm", ARMS)
def test_an_arm_is_refused_on_an_evaluation_set_until_the_freeze_is_committed_and_unmodified(
        tmp_path, repo, weights_must_not_load, arm, state):
    checkpoint = _checkpoint(tmp_path / "run" / "checkpoint.pt", arm=arm)
    _freeze(repo, state)

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(checkpoint, "fresh.look")


@pytest.mark.parametrize("evaluation_set", SETS)
def test_an_arm_is_refused_on_every_evaluation_set_before_the_freeze(
        tmp_path, repo, weights_must_not_load, evaluation_set):
    checkpoint = _checkpoint(tmp_path / "checkpoint.pt", arm="control")

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(checkpoint, evaluation_set)


@pytest.mark.parametrize("use_ema", [False, True])
def test_a_snapshot_of_an_arm_is_refused_raw_or_averaged(
        tmp_path, repo, weights_must_not_load, use_ema):
    snapshot = _checkpoint(tmp_path / "run" / "checkpoint.step0001000.pt", arm="labels_sukun",
                           ema=True)

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(snapshot, "qdat", use_ema=use_ema)


@pytest.mark.parametrize("evaluation_set", SETS)
@pytest.mark.parametrize("arm", ARMS)
def test_an_arm_decodes_on_every_evaluation_set_once_the_freeze_is_committed(
        tmp_path, repo, arm, evaluation_set):
    checkpoint = _checkpoint(tmp_path / "checkpoint.pt", arm=arm)
    _freeze(repo, "committed")

    decoder = _load(checkpoint, evaluation_set)

    assert decoder.model_ref == str(checkpoint)


@pytest.mark.parametrize("use_ema", [False, True])
def test_a_frozen_arm_snapshot_decodes_raw_or_averaged(tmp_path, repo, use_ema):
    snapshot = _checkpoint(tmp_path / "run" / "checkpoint.step0002000.pt", arm="control",
                           ema=True)
    _freeze(repo, "committed")

    assert _load(snapshot, "truth_panel", use_ema=use_ema).model_ref == str(snapshot)


def test_editing_the_freeze_after_it_was_committed_closes_the_guard_again(tmp_path, repo):
    checkpoint = _checkpoint(tmp_path / "checkpoint.pt", arm="control")
    _freeze(repo, "committed")
    assert _load(checkpoint, "fresh.look")

    (repo / "docs" / FREEZE_NAME).write_text("moved the bars\n", encoding="utf-8")

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(checkpoint, "fresh.look")


# --- an arm is what its own record says, not what its path says -------------------------------


@pytest.mark.parametrize("state", ["missing", "committed"])
@pytest.mark.parametrize("directory", ["control", "labels_sukun", "runs/labels_sukun_final"])
def test_a_checkpoint_in_an_arm_directory_with_no_arm_in_its_config_has_an_unknown_identity(
        tmp_path, repo, weights_must_not_load, directory, state):
    checkpoint = _checkpoint(tmp_path / directory / "checkpoint.pt")
    _freeze(repo, state)

    with pytest.raises(REFUSED, match="identity") as refusal:
        _load(checkpoint, "fresh.look")
    assert FREEZE_NAME in str(refusal.value)


@pytest.mark.parametrize("directory", ["h448_stream", "base", "baselines/h448"])
def test_an_arm_in_a_baseline_directory_is_still_an_arm(
        tmp_path, repo, weights_must_not_load, directory):
    checkpoint = _checkpoint(tmp_path / directory / "checkpoint.pt", arm="control")

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(checkpoint, "fresh.look")


@pytest.mark.parametrize("state", ["missing", "committed"])
def test_a_config_naming_an_arm_that_is_not_one_has_an_unknown_identity(
        tmp_path, repo, weights_must_not_load, state):
    checkpoint = _checkpoint(tmp_path / "checkpoint.pt", arm="not_an_arm")
    _freeze(repo, state)

    with pytest.raises(REFUSED, match="identity"):
        _load(checkpoint, "qdat")


@pytest.mark.parametrize("state", ["missing", "committed"])
def test_an_unreadable_checkpoint_has_an_unknown_identity_not_a_crash(
        tmp_path, repo, weights_must_not_load, state):
    garbage = tmp_path / "checkpoint.pt"
    garbage.write_bytes(b"not a checkpoint at all")
    _freeze(repo, state)

    with pytest.raises(REFUSED, match="identity"):
        _load(garbage, "qdat")


@pytest.mark.parametrize("state", ["missing", "committed"])
def test_an_export_of_an_arm_has_an_unknown_identity_before_and_after_the_freeze(
        tmp_path, repo, weights_must_not_load, state):
    """A saved model directory (``publish_hf``'s stage) carries no config: no arm record."""
    export = tmp_path / "export"
    torch.manual_seed(0)
    ds.build_student(SPEC).eval().save_pretrained(export)
    _freeze(repo, state)

    with pytest.raises(REFUSED, match="identity") as refusal:
        _load(export, "fresh.confirm.1")
    assert FREEZE_NAME in str(refusal.value)


@pytest.mark.parametrize("state", ["missing", "committed"])
def test_another_hub_model_has_an_unknown_identity(repo, state):
    from training import freeze_guard

    _freeze(repo, state)

    with pytest.raises(REFUSED, match="identity"):
        freeze_guard.require_frozen("someone-else/another-model", "fresh.look")


# --- baselines decode as before ---------------------------------------------------------------


@pytest.mark.parametrize("evaluation_set", SETS)
def test_the_base_muaalem_needs_no_freeze_on_any_evaluation_set(repo, evaluation_set):
    from training import freeze_guard

    assert freeze_guard.require_frozen(BASE_MODEL, evaluation_set) is None


def test_the_h448_checkpoint_is_pinned_by_its_committed_digest():
    from training import freeze_guard

    assert freeze_guard.H448_SHA256 == (
        "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a")


@pytest.mark.parametrize("use_ema", [False, True])
@pytest.mark.parametrize("evaluation_set", SETS)
def test_h448_decodes_on_every_evaluation_set_with_no_freeze(
        tmp_path, repo, monkeypatch, evaluation_set, use_ema):
    from training import freeze_guard

    h448 = _checkpoint(tmp_path / "anywhere" / "checkpoint.pt", ema=True)
    monkeypatch.setattr(freeze_guard, "H448_SHA256", hashlib.sha256(h448.read_bytes()).hexdigest())
    assert not (repo / "docs" / FREEZE_NAME).exists()

    assert _load(h448, evaluation_set, use_ema=use_ema).model_ref == str(h448)


def test_a_checkpoint_that_is_not_h448_is_not_a_baseline_whatever_its_path_says(
        tmp_path, repo, weights_must_not_load):
    lookalike = _checkpoint(tmp_path / "h448_stream" / "checkpoint.pt")

    with pytest.raises(REFUSED, match="identity"):
        _load(lookalike, "fresh.look")


# --- unknown evaluation sets, and the unguarded default ---------------------------------------


@pytest.mark.parametrize("name", ["fresh_look", "FRESH.LOOK", "", "confirm", "train"])
def test_an_unknown_evaluation_set_is_refused_for_every_model(tmp_path, repo, name):
    from training import freeze_guard

    _freeze(repo, "committed")
    arm = _checkpoint(tmp_path / "checkpoint.pt", arm="control")

    for model in (BASE_MODEL, arm):
        with pytest.raises(REFUSED, match="evaluation set"):
            freeze_guard.require_frozen(model, name)


def test_the_guard_names_every_evaluation_set_the_preregistration_lists():
    from training import freeze_guard

    assert set(SETS) <= set(freeze_guard.EVALUATION_SETS)


@pytest.mark.parametrize("arm", [*ARMS, None])
def test_with_no_evaluation_set_the_load_is_what_it_always_was(tmp_path, arm):
    """Training-time metrics and offline validation load arms and unknown files freely, with no
    freeze doc anywhere: this is the real checkout, which has none."""
    checkpoint = _checkpoint(tmp_path / "checkpoint.pt", arm=arm)

    assert _load(checkpoint, None).model_ref == str(checkpoint)
    assert dc.Decoder.load(checkpoint, CPU, weights_dtype="fp32").model_ref == str(checkpoint)


def test_the_guard_takes_no_bypass():
    from training import freeze_guard

    assert list(inspect.signature(freeze_guard.require_frozen).parameters) == [
        "model_ref", "evaluation_set"]
    load = inspect.signature(dc.Decoder.load).parameters
    assert load["evaluation_set"].default is None
    assert set(load) == {"model_ref", "device", "weights_dtype", "batch_size", "use_ema",
                         "revision", "tau_s", "evaluation_set"}
    decoders = inspect.signature(ed.load_decoders).parameters
    assert decoders["evaluation_set"].default is None
    assert set(decoders) == {"identity_path", "models", "evaluation_set"}


# --- the funnel the corpora's decodes share ----------------------------------------------------


@pytest.mark.parametrize("evaluation_set", ["qdat", "fresh.look"])
def test_load_decoders_refuses_an_arm_before_the_freeze_and_before_any_identity_is_written(
        tmp_path, repo, weights_must_not_load, evaluation_set):
    checkpoint = _checkpoint(tmp_path / "checkpoint.pt", arm="labels_sukun")
    identity = tmp_path / "arm.identity.json"

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        ed.load_decoders(lambda name: identity, {"arm": ed.ModelSpec(str(checkpoint))},
                         evaluation_set=evaluation_set)

    assert not identity.exists()


# --- reviewer r1 regressions ------------------------------------------------------------------


@pytest.mark.parametrize("head", ["missing", "committed"])
def test_a_symlinked_freeze_doc_is_not_a_freeze(tmp_path, repo, weights_must_not_load, head):
    checkpoint = _checkpoint(tmp_path / "checkpoint.pt", arm="control")
    if head == "committed":
        _freeze(repo, "committed")
        (repo / "docs" / FREEZE_NAME).unlink()
    (repo / "docs" / FREEZE_NAME).symlink_to(repo / "README.md")

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(checkpoint, "fresh.look")


@pytest.mark.parametrize("kind", ["directory", "symlink"])
def test_a_local_path_named_like_the_base_hub_model_is_not_a_baseline(
        tmp_path, repo, monkeypatch, kind):
    from training import freeze_guard

    export = tmp_path / "export"
    torch.manual_seed(0)
    ds.build_student(SPEC).eval().save_pretrained(export)
    local = tmp_path / BASE_MODEL
    local.parent.mkdir(parents=True, exist_ok=True)
    if kind == "directory":
        export.rename(local)
    else:
        local.symlink_to(export)
    monkeypatch.chdir(tmp_path)
    _freeze(repo, "committed")

    with pytest.raises(REFUSED, match="identity") as refusal:
        freeze_guard.require_frozen(BASE_MODEL, "fresh.look")
    assert FREEZE_NAME in str(refusal.value)


@pytest.mark.parametrize("pin", [{"step": 5}, {"recipe": "aug94-mixture-v2"}])
def test_load_decoders_guards_an_unknown_export_before_checking_pins(
        tmp_path, repo, weights_must_not_load, pin):
    export = tmp_path / "export"
    torch.manual_seed(0)
    ds.build_student(SPEC).eval().save_pretrained(export)
    _freeze(repo, "missing")
    identity = tmp_path / "arm.identity.json"

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        ed.load_decoders(lambda name: identity,
                         {"arm": ed.ModelSpec(str(export), **pin)},
                         evaluation_set="qdat")
    assert not identity.exists()


def test_an_assume_unchanged_freeze_file_edited_locally_is_refused(
        tmp_path, repo, weights_must_not_load):
    checkpoint = _checkpoint(tmp_path / "checkpoint.pt", arm="control")
    _freeze(repo, "committed")
    _git(repo, "update-index", "--assume-unchanged", f"docs/{FREEZE_NAME}")
    (repo / "docs" / FREEZE_NAME).write_text("moved the bars\n", encoding="utf-8")

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(checkpoint, "fresh.look")


def test_a_checkpoint_whose_config_module_is_unavailable_has_an_unknown_identity(
        tmp_path, repo, weights_must_not_load, monkeypatch):
    import sys
    import types

    module_name = "producer_only_freeze_config"
    module = types.ModuleType(module_name)

    class ProducerConfig(dict):
        pass

    ProducerConfig.__module__ = module_name
    ProducerConfig.__qualname__ = "ProducerConfig"
    module.ProducerConfig = ProducerConfig
    monkeypatch.setitem(sys.modules, module_name, module)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.manual_seed(0)
    state = {k: v.clone() for k, v in ds.build_student(SPEC).state_dict().items()}
    torch.save({"config": ProducerConfig(preset=TINY), "student": state, "step": 5}, checkpoint)
    monkeypatch.delitem(sys.modules, module_name)

    with pytest.raises(REFUSED, match="identity") as refusal:
        _load(checkpoint, "qdat")
    assert FREEZE_NAME in str(refusal.value)
