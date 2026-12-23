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
import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tadabur.muaalem")

from training import decoding as dc  # noqa: E402
from training import distill_student as ds  # noqa: E402
from training import external_decode as ed  # noqa: E402
from training import freeze_fixtures as fixtures  # noqa: E402

CPU = torch.device("cpu")
TINY = "freeze-tiny"
SPEC = ds.StudentSpec(TINY, hidden_size=32, intermediate_size=64, num_attention_heads=2,
                      num_hidden_layers=2)
BASE_MODEL = "obadx/muaalem-model-v3_2"
FREEZE_NAME = "clean-tlog-freeze.md"
RECORD_NAME = "clean-tlog-freeze.json"
ARMS = ("control", "labels_sukun")
SETS = ("fresh.look", "fresh.confirm.1", "fresh.confirm.2", "truth_panel", "look_mistakes",
        "deliberate_takes", "qdat", "probe_pairs")
HELD_SETS = ("fresh.confirm.2", "fresh.confirm.3", "fresh.confirm.4")
#: ``ship_a_clips`` is the Ship A worklist's 526 clips (A8); it is an evaluation set too.
#: ``OPEN_SETS`` are the sets an arm decodes once a valid freeze names its keeper;
#: ``fresh.confirm.2``-``.4`` are never opened, by anyone.
OPEN_SETS = (*(name for name in SETS if name not in HELD_SETS), "ship_a_clips")
#: A baseline decodes these before the freeze; ``fresh.confirm.1`` is sealed for every model
#: until a valid freeze exists.
BASELINE_SETS = tuple(name for name in OPEN_SETS if name != "fresh.confirm.1")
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
    monkeypatch.setattr(freeze_guard, "FREEZE_RECORD", root / "docs" / RECORD_NAME,
                        raising=False)
    return root


def _stub_freeze(root, state: str) -> None:
    """The retired stub: a lone ``.md`` reading ``frozen``, with no record. It is never a freeze."""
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


# --- a freeze is the committed ``.md`` and ``.json`` pair, naming each arm's keeper -------------


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record_text(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _put(root, name: str, text: str, state: str) -> None:
    """Put ``docs/<name>`` in ``state`` (the states of :func:`_freeze`): only ``committed``
    is a committed, clean file."""
    path = root / "docs" / name
    if state == "missing":
        return
    path.write_text(text, encoding="utf-8")
    if state == "untracked":
        return
    _git(root, "add", f"docs/{name}")
    if state == "staged":
        return
    # Commit this file alone: a record left staged must stay staged when the .md is committed.
    _git(root, "commit", "-qm", f"add {name}", "--", f"docs/{name}")
    if state == "modified":
        path.write_text("edited after the freeze\n", encoding="utf-8")
    elif state == "staged_edit":
        path.write_text("edited after the freeze\n", encoding="utf-8")
        _git(root, "add", f"docs/{name}")
    elif state == "deleted":
        path.unlink()
    else:
        assert state == "committed", state


NOTE = "# Freeze\n\nRecord: docs/{name}, SHA-256 {sha}\n"


def _publish(root, record_text: str, *, md="committed", record="committed", note=NOTE,
             claimed_sha=None) -> None:
    """Write the freeze's ``.json`` (``record_text``) and its ``.md``, whose ``Record:`` line
    names the JSON's real SHA-256 unless ``claimed_sha`` says another."""
    sha = claimed_sha or hashlib.sha256(record_text.encode("utf-8")).hexdigest()
    _put(root, RECORD_NAME, record_text, record)
    _put(root, FREEZE_NAME, note.format(name=RECORD_NAME, sha=sha), md)


def _freeze(root, state: str) -> None:
    """Put a complete, valid freeze pair in place, with the ``.md`` in ``state``: only
    ``committed`` is a freeze. Its keepers are placeholders, so it is for tests whose model is
    refused for another reason (an unknown identity, an unknown set); a test that asks whether
    an arm is let through uses ``keepers`` and :func:`_publish`."""
    if state == "missing":
        return
    _publish(root, _record_text(fixtures.valid_record()), md=state)


@pytest.fixture
def keepers(tmp_path):
    """Each arm's keeper: a checkpoint with EMA weights, as the freeze names it."""
    return SimpleNamespace(**{
        arm: _checkpoint(tmp_path / "keepers" / f"{arm}.pt", arm=arm, ema=True) for arm in ARMS})


def _record(keepers, **overrides) -> dict:
    record = fixtures.valid_record(control_sha256=_sha256(keepers.control),
                                   labels_sukun_sha256=_sha256(keepers.labels_sukun))
    record.update(overrides)
    return record


@pytest.fixture
def frozen(repo, keepers):
    """The checkout after a valid freeze is committed."""
    _publish(repo, _record_text(_record(keepers)))
    return keepers


def _h448(tmp_path, monkeypatch):
    """A checkpoint standing in for h448: its digest is pinned as the baseline's."""
    from training import freeze_guard

    h448 = _checkpoint(tmp_path / "h448" / "checkpoint.pt", ema=True)
    monkeypatch.setattr(freeze_guard, "H448_SHA256", _sha256(h448))
    return h448


# --- an arm is refused until the freeze is committed ------------------------------------------


@pytest.mark.parametrize("state", NOT_FROZEN)
@pytest.mark.parametrize("arm", ARMS)
def test_an_arm_is_refused_on_an_evaluation_set_until_the_freeze_is_committed_and_unmodified(
        repo, keepers, weights_must_not_load, arm, state):
    """The keeper and its EMA weights are what a valid freeze admits, so only the ``.md``'s
    state can be the reason."""
    _publish(repo, _record_text(_record(keepers)), md=state)

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(getattr(keepers, arm), "fresh.look", use_ema=True)


@pytest.mark.parametrize("evaluation_set", SETS)
def test_an_arm_is_refused_on_every_evaluation_set_before_the_freeze(
        tmp_path, repo, weights_must_not_load, evaluation_set):
    checkpoint = _checkpoint(tmp_path / "checkpoint.pt", arm="control", ema=True)

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(checkpoint, evaluation_set, use_ema=True)


@pytest.mark.parametrize("use_ema", [False, True])
def test_a_snapshot_of_an_arm_is_refused_raw_or_averaged(
        tmp_path, repo, weights_must_not_load, use_ema):
    snapshot = _checkpoint(tmp_path / "run" / "checkpoint.step0001000.pt", arm="labels_sukun",
                           ema=True)

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(snapshot, "qdat", use_ema=use_ema)


@pytest.mark.parametrize("evaluation_set", OPEN_SETS)
@pytest.mark.parametrize("arm", ARMS)
def test_an_arm_decodes_on_every_open_evaluation_set_once_a_valid_freeze_names_its_keeper(
        frozen, arm, evaluation_set):
    keeper = getattr(frozen, arm)

    decoder = _load(keeper, evaluation_set, use_ema=True)

    assert decoder.model_ref == str(keeper)


def test_editing_the_freeze_after_it_was_committed_closes_the_guard_again(repo, frozen):
    assert _load(frozen.control, "fresh.look", use_ema=True)

    (repo / "docs" / FREEZE_NAME).write_text("moved the bars\n", encoding="utf-8")

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(frozen.control, "fresh.look", use_ema=True)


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
    checkpoint = _checkpoint(tmp_path / directory / "checkpoint.pt", arm="control", ema=True)

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(checkpoint, "fresh.look", use_ema=True)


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


@pytest.mark.parametrize("evaluation_set", BASELINE_SETS)
def test_the_base_muaalem_needs_no_freeze_on_any_set_but_confirm_1(repo, evaluation_set):
    from training import freeze_guard

    assert freeze_guard.require_frozen(BASE_MODEL, evaluation_set) is None


def test_the_h448_checkpoint_is_pinned_by_its_committed_digest():
    from training import freeze_guard

    assert freeze_guard.H448_SHA256 == (
        "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a")


@pytest.mark.parametrize("use_ema", [False, True])
@pytest.mark.parametrize("evaluation_set", BASELINE_SETS)
def test_h448_decodes_on_every_set_but_confirm_1_with_no_freeze(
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
def test_an_unknown_evaluation_set_is_refused_for_every_model(repo, frozen, name):
    """Under a valid freeze, with EMA weights: the keeper would pass on any real set."""
    from training import freeze_guard

    for model in (BASE_MODEL, frozen.control):
        with pytest.raises(REFUSED, match="evaluation set"):
            freeze_guard.require_frozen(model, name, use_ema=True)


def test_the_guard_names_every_evaluation_set_the_preregistration_lists():
    from training import freeze_guard

    assert set(SETS) <= set(freeze_guard.EVALUATION_SETS)


def test_with_no_evaluation_set_the_load_of_a_file_that_is_no_arm_is_what_it_always_was(tmp_path):
    """Offline validation loads unknown files freely, with no freeze doc anywhere: this is the
    real checkout, which has none. (A #346 arm no longer does: principal r11 §1, below.)"""
    checkpoint = _checkpoint(tmp_path / "checkpoint.pt")

    assert _load(checkpoint, None).model_ref == str(checkpoint)
    assert dc.Decoder.load(checkpoint, CPU, weights_dtype="fp32").model_ref == str(checkpoint)


def test_the_guard_takes_no_bypass():
    from training import freeze_guard

    parameters = inspect.signature(freeze_guard.require_frozen).parameters
    assert list(parameters) == ["model_ref", "evaluation_set", "use_ema"]
    assert parameters["use_ema"].default is False
    load = inspect.signature(dc.Decoder.load).parameters
    assert load["evaluation_set"].default is None
    assert set(load) == {"model_ref", "device", "weights_dtype", "batch_size", "use_ema",
                         "revision", "tau_s", "reported_tau_s", "evaluation_set"}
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


@pytest.mark.parametrize("head", ["never committed", "committed then swapped"])
def test_a_symlinked_freeze_doc_is_not_a_freeze(repo, keepers, weights_must_not_load, head):
    """The link points at a copy with the right ``Record:`` line, and the keeper asks for its EMA
    weights under a valid record: only the link can be the reason."""
    text = _record_text(_record(keepers))
    _publish(repo, text, md="committed" if head == "committed then swapped" else "missing")
    note = NOTE.format(name=RECORD_NAME, sha=hashlib.sha256(text.encode("utf-8")).hexdigest())
    copy = repo / "note-copy.md"
    copy.write_text(note, encoding="utf-8")
    (repo / "docs" / FREEZE_NAME).unlink(missing_ok=True)
    (repo / "docs" / FREEZE_NAME).symlink_to(copy)

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(keepers.control, "fresh.look", use_ema=True)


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


@pytest.mark.parametrize("name", [FREEZE_NAME, RECORD_NAME])
def test_an_assume_unchanged_freeze_file_edited_locally_is_refused(
        repo, keepers, weights_must_not_load, name):
    _publish(repo, _record_text(_record(keepers)))
    _git(repo, "update-index", "--assume-unchanged", f"docs/{name}")
    (repo / "docs" / name).write_text("moved the bars\n", encoding="utf-8")

    with pytest.raises(REFUSED, match=FREEZE_NAME) as refusal:
        _load(keepers.control, "fresh.look", use_ema=True)
    message = str(refusal.value)
    assert "uncommitted changes" in message
    assert f"docs/{name}" in message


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


# =================================================================================================
# #348 PR 1: the freeze is a validated record, the keeper is the only arm checkpoint that decodes,
# and the sets nobody may open stay shut. Locked: later turns may add tests, never weaken these.
#
# Contract this section pins
# --------------------------
# * ``freeze_guard.FREEZE_RECORD`` (``docs/clean-tlog-freeze.json`` under ``REPO_ROOT``) is read at
#   call time like ``FREEZE_DOC``. For an arm on any evaluation set, and for **every** model on
#   ``fresh.confirm.1``, the guard requires: the ``.md`` and the ``.json`` each committed at HEAD,
#   unmodified and not a symlink; the ``.md``'s ``Record: docs/clean-tlog-freeze.json, SHA-256
#   <64 hex>`` line naming the JSON's real digest; ``freeze_record.validate`` passing.
# * An arm additionally: the checkpoint file's SHA-256 equals ``keepers[<its arm>].sha256``
#   (refusal says "keeper"), and the weights loaded are the EMA ones (``require_frozen(...,
#   use_ema=True)``; refusal says "EMA"). ``use_ema`` defaults to ``False``.
# * ``fresh.confirm.2``-``.4`` are refused for every model, with or without a freeze; the
#   refusal names the set and the freeze doc.
# * ``ship_a_clips`` is an evaluation set; baselines decode it before the freeze.
# * Every refusal still names ``clean-tlog-freeze.md`` and comes before any weight is loaded.
# =================================================================================================


BROKEN_RECORDS = {
    "draft status": lambda record: record.update(status="draft"),
    "another schema": lambda record: record.update(schema="clean-tlog-freeze/2"),
    "a missing key": lambda record: record.pop("g1"),
    "a wrong pre-registration pin": lambda record: record["documents"].update(
        preregistration_sha256="0" * 64),
    "keepers not on EMA weights": lambda record: record["keepers"]["control"].update(
        weights="raw"),
}


@pytest.mark.parametrize("name", sorted(BROKEN_RECORDS))
def test_an_arm_is_refused_when_the_record_is_not_valid(repo, keepers, name):
    record = _record(keepers)
    BROKEN_RECORDS[name](record)
    _publish(repo, _record_text(record))

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(keepers.labels_sukun, "qdat", use_ema=True)


@pytest.mark.parametrize("text", ["{not json", "[]", "null", ""])
def test_an_arm_is_refused_when_the_record_is_not_a_json_object(repo, keepers, text):
    _publish(repo, text)

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(keepers.control, "qdat", use_ema=True)


@pytest.mark.parametrize("state", NOT_FROZEN)
@pytest.mark.parametrize("broken", ["md", "record"])
def test_an_arm_needs_both_files_committed_and_unmodified(
        repo, keepers, weights_must_not_load, broken, state):
    _publish(repo, _record_text(_record(keepers)), **{broken: state})

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(keepers.control, "fresh.look", use_ema=True)


def _publish_in_one_commit(root, record_text: str) -> None:
    """The freeze as the generator may land it: the ``.json`` and the ``.md`` in one commit."""
    sha = hashlib.sha256(record_text.encode("utf-8")).hexdigest()
    (root / "docs" / RECORD_NAME).write_text(record_text, encoding="utf-8")
    (root / "docs" / FREEZE_NAME).write_text(NOTE.format(name=RECORD_NAME, sha=sha),
                                             encoding="utf-8")
    _git(root, "add", f"docs/{RECORD_NAME}", f"docs/{FREEZE_NAME}")
    _git(root, "commit", "-qm", "freeze: the record and its document together")


@pytest.mark.parametrize("arm", ARMS)
def test_a_freeze_whose_md_and_json_land_in_one_commit_decodes_its_keeper(repo, keepers, arm):
    _publish_in_one_commit(repo, _record_text(_record(keepers)))

    decoder = _load(getattr(keepers, arm), "qdat", use_ema=True)

    assert decoder.model_ref == str(getattr(keepers, arm))


def test_a_freeze_whose_md_and_json_land_in_one_commit_opens_confirm_1_to_a_baseline(
        repo, keepers):
    from training import freeze_guard

    _publish_in_one_commit(repo, _record_text(_record(keepers)))

    assert freeze_guard.require_frozen(BASE_MODEL, "fresh.confirm.1") is None


def test_a_record_staged_but_uncommitted_leaves_the_committed_md_without_a_freeze(
        repo, keepers):
    """The setup the staged cases rely on: only the ``.md`` is in HEAD, the record is in the index."""
    _publish(repo, _record_text(_record(keepers)), record="staged")

    tracked = subprocess.run(["git", "-C", str(repo), "ls-tree", "--name-only", "HEAD", "docs/"],
                             capture_output=True, text=True, check=True).stdout.split()
    staged = subprocess.run(["git", "-C", str(repo), "diff", "--cached", "--name-only"],
                            capture_output=True, text=True, check=True).stdout.split()
    assert tracked == [f"docs/{FREEZE_NAME}"]
    assert staged == [f"docs/{RECORD_NAME}"]


def test_an_arm_is_refused_when_only_the_md_is_committed(repo, keepers, weights_must_not_load):
    """The stub ``.md`` the guard used to accept no longer unblocks a decode."""
    _stub_freeze(repo, "committed")

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(keepers.control, "fresh.look", use_ema=True)


def test_a_symlinked_record_is_not_a_freeze(repo, keepers, weights_must_not_load):
    _publish(repo, _record_text(_record(keepers)))
    record = repo / "docs" / RECORD_NAME
    copy = repo / "record-copy.json"
    shutil.copy(record, copy)
    record.unlink()
    record.symlink_to(copy)

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(keepers.control, "fresh.look", use_ema=True)


@pytest.mark.parametrize("note", [
    "# Freeze\n\nno record line here\n",
    "# Freeze\n\nRecord: docs/other.json, SHA-256 {sha}\n",
    "# Freeze\n\nRecord: docs/{name}, SHA-256 {sha}0\n",
], ids=["no Record line", "another file", "a 65-digit hash"])
def test_an_arm_is_refused_when_the_md_does_not_name_the_json_and_its_digest(
        repo, keepers, weights_must_not_load, note):
    _publish(repo, _record_text(_record(keepers)), note=note)

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(keepers.control, "fresh.look", use_ema=True)


@pytest.mark.parametrize("claimed", ["0" * 64, "a" * 64], ids=["zeros", "another digest"])
def test_an_arm_is_refused_when_the_md_names_a_digest_the_json_does_not_have(
        repo, keepers, weights_must_not_load, claimed):
    _publish(repo, _record_text(_record(keepers)), claimed_sha=claimed)

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(keepers.control, "fresh.look", use_ema=True)


def test_a_record_rewritten_after_the_md_named_it_is_refused(repo, keepers, weights_must_not_load):
    """The md pins the JSON it was rendered from: a later commit of the JSON alone is not it."""
    record = _record(keepers)
    _publish(repo, _record_text(record))
    record["frozen_on"] = "2026-12-31"
    (repo / "docs" / RECORD_NAME).write_text(_record_text(record), encoding="utf-8")
    _git(repo, "add", f"docs/{RECORD_NAME}")
    _git(repo, "commit", "-qm", "rewrite the record")

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(keepers.control, "fresh.look", use_ema=True)


# --- an arm decodes only its keeper, with its EMA weights --------------------------------------


@pytest.mark.parametrize("arm", ARMS)
def test_a_snapshot_of_a_frozen_arm_that_is_not_its_keeper_is_refused(
        tmp_path, frozen, weights_must_not_load, arm):
    snapshot = _checkpoint(tmp_path / "run" / "checkpoint.step0002000.pt", arm=arm, ema=True,
                           snapshot="step2000")
    assert _sha256(snapshot) != _sha256(getattr(frozen, arm))

    with pytest.raises(REFUSED, match="keeper") as refusal:
        _load(snapshot, "truth_panel", use_ema=True)
    assert FREEZE_NAME in str(refusal.value)


@pytest.mark.parametrize("arm", ARMS)
def test_the_keeper_is_known_by_its_content_not_its_path(tmp_path, frozen, arm):
    moved = tmp_path / "somewhere" / "else" / "anything.pt"
    moved.parent.mkdir(parents=True)
    shutil.copy(getattr(frozen, arm), moved)

    assert _load(moved, "qdat", use_ema=True).model_ref == str(moved)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("evaluation_set", ["fresh.look", "qdat", "ship_a_clips"])
def test_an_arm_with_live_weights_is_refused_even_as_the_keeper(
        frozen, weights_must_not_load, arm, evaluation_set):
    with pytest.raises(REFUSED, match=r"(?i)\bEMA\b") as refusal:
        _load(getattr(frozen, arm), evaluation_set, use_ema=False)
    assert FREEZE_NAME in str(refusal.value)


def test_use_ema_defaults_to_the_live_weights_which_an_arm_may_not_use(frozen):
    from training import freeze_guard

    with pytest.raises(REFUSED, match=r"(?i)\bEMA\b"):
        freeze_guard.require_frozen(frozen.control, "qdat")
    assert freeze_guard.require_frozen(frozen.control, "qdat", use_ema=True) is None


def test_each_arm_is_checked_against_its_own_keeper(repo, keepers, weights_must_not_load):
    swapped = fixtures.valid_record(control_sha256=_sha256(keepers.labels_sukun),
                                    labels_sukun_sha256=_sha256(keepers.control))
    _publish(repo, _record_text(swapped))

    for arm in ARMS:
        with pytest.raises(REFUSED, match="keeper"):
            _load(getattr(keepers, arm), "qdat", use_ema=True)


def test_a_freeze_naming_one_keeper_frees_only_that_arm(repo, keepers, weights_must_not_load):
    other = _record(keepers)
    other["keepers"]["labels_sukun"]["sha256"] = "e" * 64
    _publish(repo, _record_text(other))

    with pytest.raises(REFUSED, match="keeper"):
        _load(keepers.labels_sukun, "qdat", use_ema=True)


def test_a_freeze_naming_one_keeper_decodes_that_arm(repo, keepers):
    other = _record(keepers)
    other["keepers"]["labels_sukun"]["sha256"] = "e" * 64
    _publish(repo, _record_text(other))

    assert _load(keepers.control, "qdat", use_ema=True).model_ref == str(keepers.control)


# --- fresh.confirm.1 is sealed for every model until a valid freeze exists ---------------------


def _pre_freeze_states(repo, keepers, name: str) -> None:
    """The ways a freeze can be absent or not valid, by ``name`` (a baseline sees them all)."""
    if name == "nothing":
        return
    if name == "stub md only":
        _stub_freeze(repo, "committed")
    elif name == "json only":
        _put(repo, RECORD_NAME, _record_text(_record(keepers)), "committed")
    elif name == "md claiming another digest":
        _publish(repo, _record_text(_record(keepers)), claimed_sha="0" * 64)
    elif name == "uncommitted pair":
        _publish(repo, _record_text(_record(keepers)), md="untracked", record="untracked")
    else:
        record = _record(keepers)
        BROKEN_RECORDS[name](record)
        _publish(repo, _record_text(record))


PRE_FREEZE = ("nothing", "stub md only", "json only", "md claiming another digest",
              "uncommitted pair", *sorted(BROKEN_RECORDS))


@pytest.mark.parametrize("name", PRE_FREEZE)
def test_the_base_muaalem_is_refused_on_confirm_1_until_a_valid_freeze_exists(
        repo, keepers, name):
    from training import freeze_guard

    _pre_freeze_states(repo, keepers, name)

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        freeze_guard.require_frozen(BASE_MODEL, "fresh.confirm.1")


@pytest.mark.parametrize("name", PRE_FREEZE)
def test_h448_is_refused_on_confirm_1_until_a_valid_freeze_exists(
        tmp_path, repo, keepers, monkeypatch, weights_must_not_load, name):
    h448 = _h448(tmp_path, monkeypatch)
    _pre_freeze_states(repo, keepers, name)

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(h448, "fresh.confirm.1")


def test_a_baseline_decodes_confirm_1_once_a_valid_freeze_is_committed(
        tmp_path, frozen, monkeypatch):
    from training import freeze_guard

    h448 = _h448(tmp_path, monkeypatch)

    assert freeze_guard.require_frozen(BASE_MODEL, "fresh.confirm.1") is None
    assert _load(h448, "fresh.confirm.1").model_ref == str(h448)
    assert _load(h448, "fresh.confirm.1", use_ema=True).model_ref == str(h448)


@pytest.mark.parametrize("state", NOT_FROZEN)
@pytest.mark.parametrize("broken", ["md", "record"])
def test_a_baseline_is_refused_on_confirm_1_when_either_file_is_not_committed_and_clean(
        repo, keepers, broken, state):
    from training import freeze_guard

    _publish(repo, _record_text(_record(keepers)), **{broken: state})

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        freeze_guard.require_frozen(BASE_MODEL, "fresh.confirm.1")


def test_an_unknown_model_is_still_refused_on_confirm_1_after_the_freeze(tmp_path, frozen):
    unknown = _checkpoint(tmp_path / "unknown.pt")

    with pytest.raises(REFUSED, match="identity"):
        _load(unknown, "fresh.confirm.1")


# --- fresh.confirm.2-.4 are never opened -------------------------------------------------------


@pytest.mark.parametrize("held", HELD_SETS)
@pytest.mark.parametrize("freeze", ["none", "valid"])
def test_a_held_confirm_set_is_refused_for_the_base_muaalem(repo, keepers, held, freeze):
    from training import freeze_guard

    if freeze == "valid":
        _publish(repo, _record_text(_record(keepers)))

    with pytest.raises(REFUSED, match=held) as refusal:
        freeze_guard.require_frozen(BASE_MODEL, held)
    assert FREEZE_NAME in str(refusal.value)


@pytest.mark.parametrize("held", HELD_SETS)
@pytest.mark.parametrize("freeze", ["none", "valid"])
def test_a_held_confirm_set_is_refused_for_h448(
        tmp_path, repo, keepers, monkeypatch, weights_must_not_load, held, freeze):
    h448 = _h448(tmp_path, monkeypatch)
    if freeze == "valid":
        _publish(repo, _record_text(_record(keepers)))

    with pytest.raises(REFUSED, match=held) as refusal:
        _load(h448, held)
    assert FREEZE_NAME in str(refusal.value)


@pytest.mark.parametrize("held", HELD_SETS)
@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("freeze", ["none", "valid"])
def test_a_held_confirm_set_is_refused_for_an_arm_even_as_its_keeper(
        repo, keepers, weights_must_not_load, held, arm, freeze):
    if freeze == "valid":
        _publish(repo, _record_text(_record(keepers)))

    with pytest.raises(REFUSED, match=held) as refusal:
        _load(getattr(keepers, arm), held, use_ema=True)
    assert FREEZE_NAME in str(refusal.value)


# --- ship_a_clips: the 526 clips of the Ship A worklist ----------------------------------------


def test_ship_a_clips_is_an_evaluation_set():
    from training import freeze_guard

    assert "ship_a_clips" in freeze_guard.EVALUATION_SETS
    assert set(HELD_SETS) <= set(freeze_guard.EVALUATION_SETS)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("state", ["missing", "stub md only"])
def test_an_arm_is_refused_on_ship_a_clips_before_a_valid_freeze(
        repo, keepers, weights_must_not_load, arm, state):
    if state != "missing":
        _stub_freeze(repo, "committed")

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(getattr(keepers, arm), "ship_a_clips", use_ema=True)


def test_an_unknown_checkpoint_is_refused_on_ship_a_clips(tmp_path, repo, weights_must_not_load):
    with pytest.raises(REFUSED, match="identity"):
        _load(_checkpoint(tmp_path / "unknown.pt"), "ship_a_clips")


# --- the funnel the corpora's decodes share ----------------------------------------------------


def test_load_decoders_refuses_an_arm_on_live_weights_and_writes_no_identity(
        tmp_path, frozen, weights_must_not_load):
    identity = tmp_path / "arm.identity.json"

    with pytest.raises(REFUSED, match=r"(?i)\bEMA\b"):
        ed.load_decoders(lambda name: identity, {"arm": ed.ModelSpec(str(frozen.control), step=5)},
                         evaluation_set="qdat")

    assert not identity.exists()


def test_load_decoders_lets_a_keeper_with_ema_weights_through_the_guard(
        tmp_path, frozen, monkeypatch):
    """The spec's ``use_ema`` reaches the guard on the step-pinned path, not only the load."""
    class Reached(Exception):
        pass

    def reached(cls, *args, **kwargs):
        raise Reached

    monkeypatch.setattr(dc.Decoder, "load", classmethod(reached))

    with pytest.raises(Reached):
        ed.load_decoders(lambda name: tmp_path / "arm.identity.json",
                         {"arm": ed.ModelSpec(str(frozen.control), use_ema=True, step=5)},
                         evaluation_set="qdat")


# --- the two Ship A decoders -------------------------------------------------------------------


def test_pool_stream_refuses_an_arm_before_the_freeze_and_loads_no_weights(
        tmp_path, repo, keepers, weights_must_not_load):
    from tadabur import pool_stream

    with pytest.raises(REFUSED, match=FREEZE_NAME):
        pool_stream.stream_record([], {}, keepers.control, tmp_path, device="cpu")


def test_pool_stream_refuses_a_checkpoint_of_unknown_identity(
        tmp_path, repo, weights_must_not_load):
    from tadabur import pool_stream

    unknown = _checkpoint(tmp_path / "unknown.pt")

    with pytest.raises(REFUSED, match="identity"):
        pool_stream.stream_record([], {}, unknown, tmp_path, device="cpu")


def test_pool_stream_still_decodes_with_h448_and_no_freeze(tmp_path, repo, monkeypatch):
    from tadabur import pool_stream

    h448 = _h448(tmp_path, monkeypatch)

    record = pool_stream.stream_record([], {}, h448, tmp_path, device="cpu")

    assert record["checkpoint_sha256"] == _sha256(h448)
    assert record["decodes"] == {}


def _mining_argv(command: str, checkpoint, tmp_path) -> list[str]:
    inputs = ["--checkpoint", str(checkpoint), "--device", "cpu"]
    if command == "stream":
        return ["ship_a_mining", "stream", *inputs, "--audio-dir", str(tmp_path / "clips")]
    return ["ship_a_mining", "scan", *inputs, "--index", str(tmp_path / "missing-index"),
            "--evalset-manifest", str(tmp_path / "missing-evalset.json"),
            "--shard-cache", str(tmp_path / "cache"), "--max-hours", "1",
            "--stage-dir", str(tmp_path / "stage")]


@pytest.mark.parametrize("command", ["scan", "stream"])
@pytest.mark.parametrize("kind", ["an arm before the freeze", "a frozen arm's keeper",
                                  "a checkpoint of unknown identity"])
def test_ship_a_mining_refuses_every_non_baseline_checkpoint_before_reading_anything(
        tmp_path, repo, keepers, weights_must_not_load, monkeypatch, command, kind):
    """A mining tool: not even a frozen keeper decodes through it. The refusal is a message
    (``SystemExit`` with text, not argparse's code 2) and comes before any shard or clip is read."""
    from tadabur import ship_a_mining

    if kind == "a frozen arm's keeper":
        _publish(repo, _record_text(_record(keepers)))
    checkpoint = (_checkpoint(tmp_path / "unknown.pt") if "unknown" in kind
                  else keepers.control)
    monkeypatch.setattr("sys.argv", _mining_argv(command, checkpoint, tmp_path))

    with pytest.raises(SystemExit) as refusal:
        ship_a_mining.main()

    assert isinstance(refusal.value.code, str) and "refusing" in refusal.value.code


def test_ship_a_mining_scan_does_not_refuse_the_h448_baseline(
        tmp_path, repo, monkeypatch, weights_must_not_load):
    """The baseline gets past the check: it goes on to read the (here missing) shard index."""
    from tadabur import ship_a_mining

    h448 = _h448(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.argv", _mining_argv("scan", h448, tmp_path))

    with pytest.raises(FileNotFoundError):
        ship_a_mining.main()


# =================================================================================================
# Principal r11 §1 and reviewer r1 R1.2: the loader refuses an arm by default, with no exception.
# The guard was opt-in (``evaluation_set=None`` skipped it), so a tool that never named a set could
# decode an arm's intermediate step or live weights on evaluation audio. Now ``Decoder.load``
# refuses a #346 arm (read from the checkpoint's own config, as the guard does) whenever it is
# given no ``evaluation_set``: before and after the freeze, for a keeper or a snapshot, live or
# EMA. There is no ``non_evaluation`` parameter or any other way round it; a future caller that
# needs one is a new, reviewed change. The refusal says "refusing", names ``evaluation_set`` and
# comes before any weight is loaded. A file that is no arm (unknown, h448, a hub id) loads as before.
# =================================================================================================


@pytest.mark.parametrize("use_ema", [False, True])
@pytest.mark.parametrize("arm", ARMS)
def test_an_arm_is_refused_when_no_evaluation_set_is_given(
        tmp_path, repo, weights_must_not_load, arm, use_ema):
    checkpoint = _checkpoint(tmp_path / "checkpoint.pt", arm=arm, ema=True)

    with pytest.raises(REFUSED, match="refusing") as refusal:
        dc.Decoder.load(checkpoint, CPU, weights_dtype="fp32", use_ema=use_ema)
    assert "evaluation_set" in str(refusal.value)


@pytest.mark.parametrize("arm", ARMS)
def test_a_frozen_keeper_is_still_refused_with_no_evaluation_set(frozen, weights_must_not_load, arm):
    with pytest.raises(REFUSED, match="refusing"):
        dc.Decoder.load(getattr(frozen, arm), CPU, weights_dtype="fp32", use_ema=True)


@pytest.mark.parametrize("reason", ["training-time gate on held-out validation clips", "", "x"])
@pytest.mark.parametrize("arm", ARMS)
def test_there_is_no_way_to_name_a_non_evaluation_reason(
        tmp_path, repo, weights_must_not_load, arm, reason):
    """The loader takes no such keyword: it is a ``TypeError``, whoever passes it."""
    checkpoint = _checkpoint(tmp_path / "checkpoint.pt", arm=arm, ema=True)

    with pytest.raises(TypeError):
        dc.Decoder.load(checkpoint, CPU, weights_dtype="fp32", non_evaluation=reason)


def test_the_loader_has_no_non_evaluation_parameter_or_kwargs_to_smuggle_one():
    parameters = inspect.signature(dc.Decoder.load).parameters
    assert "non_evaluation" not in parameters
    assert not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())


def test_a_file_that_is_no_arm_loads_with_no_evaluation_set(tmp_path):
    checkpoint = _checkpoint(tmp_path / "unknown.pt")

    assert dc.Decoder.load(checkpoint, CPU, weights_dtype="fp32").model_ref == str(checkpoint)


def test_a_non_evaluation_reason_does_not_unlock_an_evaluation_set_for_an_arm(
        tmp_path, repo, keepers, weights_must_not_load):
    """The reason is only for a load that names no set; a set always runs the guard."""
    with pytest.raises(REFUSED, match=FREEZE_NAME):
        _load(keepers.control, "qdat", use_ema=True)


def test_load_decoders_refuses_an_arm_given_no_evaluation_set(
        tmp_path, repo, keepers, weights_must_not_load):
    identity = tmp_path / "arm.identity.json"

    with pytest.raises(REFUSED, match="refusing"):
        ed.load_decoders(lambda name: identity, {"arm": ed.ModelSpec(str(keepers.control))})

    assert not identity.exists()


# --- truth_baseline and haraka_gap reach the Ship A clips with a caller-chosen model -----------
# Both decode clips of the A8 lists. Whatever they do instead (pass ``ship_a_clips``, or check the
# identity themselves), a non-baseline must be refused before any weight is loaded, and the h448
# baseline must still reach the loader.


class Reached(Exception):
    """The checkpoint loader was reached: the tool let the model through its own check."""


@pytest.fixture
def weights_reached(monkeypatch):
    def reached(*args, **kwargs):
        raise Reached

    monkeypatch.setattr(dc, "load_student_from_checkpoint", reached)


def _truth_baseline_decode(model_ref, tmp_path, **kwargs):
    from training import truth_baseline as tb

    store = tb.Store(tmp_path / "cache", {"spans": tb.SPANS}, lambda decoder, span: {})
    items = {"site": SimpleNamespace(audio_sha256="0" * 64)}
    kwargs.setdefault("use_ema", True)
    return tb.update_cache(store, "model", str(model_ref), items, {}, tmp_path, **kwargs)


def _haraka_gap_decode(model_ref, tmp_path):
    from training import haraka_gap

    return haraka_gap.decode_model("model", str(model_ref), [], tmp_path, tmp_path / "cache",
                                   "cuda")


DECODERS = {"truth_baseline": _truth_baseline_decode,
            "haraka_gap": lambda ref, tmp_path, **_: _haraka_gap_decode(ref, tmp_path)}


@pytest.mark.parametrize("tool", DECODERS)
@pytest.mark.parametrize("arm", ARMS)
def test_a_tool_that_reaches_the_ship_a_clips_refuses_an_arm_before_the_freeze(
        tmp_path, repo, keepers, weights_must_not_load, tool, arm):
    with pytest.raises(REFUSED, match="refusing"):
        DECODERS[tool](getattr(keepers, arm), tmp_path)


@pytest.mark.parametrize("tool", DECODERS)
def test_a_tool_that_reaches_the_ship_a_clips_refuses_an_arm_on_a_live_weights_request(
        tmp_path, repo, keepers, weights_must_not_load, tool):
    """Neither a missing freeze nor a ``use_ema`` flag unlocks it before the freeze."""
    kwargs = {"use_ema": True} if tool == "truth_baseline" else {}
    with pytest.raises(REFUSED, match="refusing"):
        DECODERS[tool](keepers.control, tmp_path, **kwargs)


@pytest.mark.parametrize("tool", DECODERS)
def test_a_tool_that_reaches_the_ship_a_clips_refuses_a_checkpoint_of_unknown_identity(
        tmp_path, repo, weights_must_not_load, tool):
    unknown = _checkpoint(tmp_path / "unknown.pt")

    with pytest.raises(REFUSED, match="refusing"):
        DECODERS[tool](unknown, tmp_path)


@pytest.mark.parametrize("tool", DECODERS)
def test_a_tool_that_reaches_the_ship_a_clips_still_decodes_with_h448(
        tmp_path, repo, monkeypatch, weights_reached, tool):
    h448 = _h448(tmp_path, monkeypatch)

    with pytest.raises(Reached):
        DECODERS[tool](h448, tmp_path)


def test_truth_baseline_lets_a_frozen_keeper_with_ema_weights_reach_the_loader(
        tmp_path, frozen, weights_reached):
    """So its refusal before the freeze (above) is the freeze's, not the EMA flag's."""
    with pytest.raises(Reached):
        _truth_baseline_decode(frozen.control, tmp_path)


def test_truth_baseline_refuses_a_frozen_keeper_on_live_weights(
        tmp_path, frozen, weights_must_not_load):
    with pytest.raises(REFUSED, match=r"(?i)\bEMA\b"):
        _truth_baseline_decode(frozen.control, tmp_path, use_ema=False)
