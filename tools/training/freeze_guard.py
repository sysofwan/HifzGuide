"""Refuse to decode a clean-tlog arm on an evaluation set before the freeze (#348).

#345 (§6) and amendment 1 require the committed freeze pair before a trained arm is decoded on
an evaluation set. This module is the one check every decode entry point calls:

* ``docs/clean-tlog-freeze.md`` and ``docs/clean-tlog-freeze.json`` must each be a committed,
  unmodified regular file; the ``.md``'s ``Record:`` line must name the JSON's real SHA-256, and
  :func:`training.freeze_record.validate` must accept the record;
* a #346 arm -- a checkpoint whose own recorded config names one of the committed arms -- decodes
  only its freeze-recorded keeper checkpoint (by SHA-256), with its EMA weights
  (``use_ema=True``; the default is refused); ``labels_sukun`` also decodes only the ``tau_s``
  values the record names;
* a pinned baseline -- the base Muaalem hub id or a checkpoint whose SHA-256 is
  :data:`H448_SHA256` -- decodes every evaluation set except ``fresh.confirm.1``, which is sealed
  for every model until a valid freeze exists;
* ``fresh.confirm.2``-``.4`` are held for every model, freeze or not;
* anything else (an unknown checkpoint, an export of an arm, another hub model) has an
  unestablished identity and is refused on an evaluation set before and after the freeze.

Identity is read from the checkpoint's recorded config, never its path or directory name.
There is no bypass flag, argument or environment switch.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import re
import subprocess
import zipfile
from pathlib import Path

#: The checkout whose HEAD and index the freeze is checked against.
REPO_ROOT = Path(__file__).resolve().parents[2]
#: The freeze document #345 commits before any arm is decoded on an evaluation set.
FREEZE_DOC = REPO_ROOT / "docs" / "clean-tlog-freeze.md"
#: The machine-readable freeze record the ``.md`` names with its SHA-256 (#348, PR 1).
FREEZE_RECORD = REPO_ROOT / "docs" / "clean-tlog-freeze.json"
#: h448's checkpoint digest, from #345 (§1): a checkpoint with this SHA-256 is a baseline.
H448_SHA256 = "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a"
#: The base Muaalem model #345 names as a baseline.
BASE_MODEL = "obadx/muaalem-model-v3_2"
#: The committed #346 arms (``tools/training/arms/*.json``).
ARMS_DIR = Path(__file__).parent / "arms"
#: The #345 evaluation sets (plus A8's Ship A clips, all 526 of the worklist).
EVALUATION_SETS = frozenset({
    "fresh.look",
    "fresh.confirm.1",
    "fresh.confirm.2",
    "fresh.confirm.3",
    "fresh.confirm.4",
    "truth_panel",
    "look_mistakes",
    "deliberate_takes",
    "qdat",
    "probe_pairs",
    "ship_a_clips",
})
#: Sets no freeze opens: releasing one needs a dated owner amendment and a code change.
HELD_SETS = frozenset({"fresh.confirm.2", "fresh.confirm.3", "fresh.confirm.4"})
#: Sealed for every model, baselines included, until a valid freeze exists.
SEALED_UNTIL_FREEZE = "fresh.confirm.1"

_READ_SIZE = 1 << 20


def _arm_names() -> frozenset[str]:
    return frozenset(path.stem for path in ARMS_DIR.glob("*.json"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_READ_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(model_ref) -> str:
    """``baseline:base``, ``baseline:h448``, ``arm:<name>`` or ``unknown``.

    A file is identified from its own ``config["arm"]`` when it carries one; its path never
    decides. Only a file with no arm in its config is hashed, to match h448's pinned digest.
    """
    path = Path(model_ref)
    if path.is_file():
        try:
            import torch

            state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            config = state.get("config") if isinstance(state, dict) else None
            arm = config.get("arm") if isinstance(config, dict) else None
        except (OSError, RuntimeError, ValueError, EOFError, ImportError, AttributeError,
                pickle.UnpicklingError, zipfile.BadZipFile):
            return "unknown"
        if arm is not None:
            return f"arm:{arm}" if isinstance(arm, str) and arm in _arm_names() else "unknown"
        try:
            digest = _sha256_file(path)
        except OSError:
            return "unknown"
        return "baseline:h448" if digest == H448_SHA256 else "unknown"
    base = Path(BASE_MODEL)
    if str(model_ref) == BASE_MODEL and not (base.exists() or base.is_symlink()):
        return "baseline:base"
    return "unknown"


def _require_committed_document(document_path: Path) -> bytes:
    """Return the bytes of ``document_path`` once it is a committed, unmodified regular file.

    ``tadabur.tlog_index.require_committed`` resolves its path before checking Git, so an
    untracked or substituted symlink to an unchanged file would validate that target instead.
    Check the literal path here without following symlinks.
    """
    root = Path(os.path.abspath(REPO_ROOT))
    document = Path(os.path.abspath(document_path))
    try:
        relative = document.relative_to(root).as_posix()
    except ValueError as error:
        raise RuntimeError(f"{document_path} is outside {root}") from error
    current = root
    for part in Path(relative).parts:
        current = current / part
        if current.is_symlink():
            raise RuntimeError(f"{relative} is a symlink, not a committed regular file")
    if not current.is_file():
        raise RuntimeError(f"{relative} is not a committed regular file")
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify",
                           f"HEAD:{relative}"], capture_output=True, text=True)
    if head.returncode != 0:
        raise RuntimeError(f"{relative} is not committed at HEAD")
    head_oid = head.stdout.strip()
    staged = subprocess.run(["git", "-C", str(root), "ls-files", "--stage", "--", relative],
                            capture_output=True, text=True)
    entries = [line for line in staged.stdout.splitlines() if line]
    if len(entries) != 1:
        raise RuntimeError(f"{relative} is not committed in the index")
    fields = entries[0].split()
    if not fields[0].startswith("100") or fields[1] != head_oid or fields[2] != "0":
        raise RuntimeError(f"{relative} has uncommitted changes in the index")
    blob = subprocess.run(["git", "-C", str(root), "cat-file", "blob", head_oid],
                          capture_output=True)
    if blob.returncode != 0:
        raise RuntimeError(f"{relative} cannot be read from HEAD")
    if current.read_bytes() != blob.stdout:
        raise RuntimeError(f"{relative} has uncommitted changes")
    return current.read_bytes()


def _defuse(message: str) -> SystemExit:
    return SystemExit(f"{message}; see {FREEZE_DOC.name} ({FREEZE_DOC})")


def _validated_freeze() -> dict:
    """The committed freeze record, after checking its pair, digest and schema; else SystemExit.

    The ``.md`` and ``.json`` are each committed at HEAD and clean by the literal-path checks.
    The ``.md``'s ``Record:`` line names the ``.json`` with its real SHA-256, and
    :func:`training.freeze_record.validate` accepts the parsed object.
    """
    from training import freeze_record

    try:
        md_bytes = _require_committed_document(FREEZE_DOC)
    except RuntimeError as error:
        raise _defuse(f"refusing to decode: the freeze document is not a committed, "
                      f"unmodified regular file ({error})")
    try:
        record_bytes = _require_committed_document(FREEZE_RECORD)
    except RuntimeError as error:
        raise _defuse(f"refusing to decode: the freeze record is not a committed, "
                      f"unmodified regular file ({error})")
    try:
        root = Path(os.path.abspath(REPO_ROOT))
        record_relative = Path(os.path.abspath(FREEZE_RECORD)).relative_to(root).as_posix()
    except ValueError as error:
        raise _defuse(f"refusing to decode: the freeze record is outside {root}") from error
    parent = subprocess.run(["git", "-C", str(root), "cat-file", "-e",
                             f"HEAD~1:{record_relative}"], capture_output=True)
    if parent.returncode != 0:
        raise _defuse(
            f"refusing to decode: the freeze record must be committed before the document "
            f"that names its SHA-256 ({record_relative})"
        )
    record_bytes_sha = hashlib.sha256(record_bytes).hexdigest()
    pattern = re.compile(
        rf"Record: {re.escape(record_relative)}, SHA-256 ([0-9a-f]{{64}})"
    )
    matches = [pattern.fullmatch(line.strip())
               for line in md_bytes.decode("utf-8", errors="replace").splitlines()]
    matches = [match for match in matches if match is not None]
    if len(matches) != 1:
        raise _defuse(
            f"refusing to decode: {FREEZE_DOC.name} must carry one line "
            f"'Record: {record_relative}, SHA-256 <64 hex>'"
        )
    if matches[0].group(1) != record_bytes_sha:
        raise _defuse(
            f"refusing to decode: {FREEZE_DOC.name} names a SHA-256 the freeze record "
            f"does not have ({matches[0].group(1)} != {record_bytes_sha})"
        )
    try:
        record = json.loads(record_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise _defuse(f"refusing to decode: the freeze record is not valid JSON ({error})") from error
    try:
        freeze_record.validate(record)
    except ValueError as error:
        raise _defuse(f"refusing to decode: the freeze record is not valid ({error})") from error
    return record


def require_frozen(model_ref, evaluation_set: str, use_ema: bool = False) -> None:
    """Refuse a model that may not be decoded on ``evaluation_set``; return ``None`` when allowed.

    Raises ``ValueError`` for an evaluation-set name this guard does not know (a typo cannot
    skip the guard) and ``SystemExit`` with the reason for a refusal. Every refusal names
    ``clean-tlog-freeze.md``. ``use_ema`` defaults to ``False``: a caller that forgets the
    selector is refused rather than silently decoding an arm's live weights.
    """
    if evaluation_set not in EVALUATION_SETS:
        raise ValueError(
            f"{evaluation_set!r} is not a clean-tlog evaluation set; expected one of "
            f"{sorted(EVALUATION_SETS)}"
        )
    if evaluation_set in HELD_SETS:
        raise _defuse(
            f"refusing to decode {model_ref} on held evaluation set {evaluation_set}: "
            f"fresh.confirm.2-4 stay sealed for every model"
        )
    identity = _identity(model_ref)
    if identity == "unknown":
        raise _defuse(
            f"refusing to decode {model_ref} on evaluation set {evaluation_set}: its identity "
            f"cannot be established from recorded provenance (not a pinned baseline and no #346 "
            f"arm in its config); only base Muaalem, h448 and frozen #346 arms may decode an "
            f"evaluation set"
        )
    if identity.startswith("arm:"):
        arm = identity.removeprefix("arm:")
        record = _validated_freeze()
        if not use_ema:
            raise _defuse(
                f"refusing to decode #346 arm {arm} ({model_ref}) on evaluation set "
                f"{evaluation_set}: an arm loads its EMA weights (use_ema=True), not live weights"
            )
        keeper_sha256 = record["keepers"][arm]["sha256"]
        actual = _sha256_file(Path(model_ref))
        if actual != keeper_sha256:
            raise _defuse(
                f"refusing to decode #346 arm {arm} ({model_ref}) on evaluation set "
                f"{evaluation_set}: the checkpoint is not the freeze's keeper "
                f"(sha256 {actual} != keeper {keeper_sha256})"
            )
        return None
    # A pinned baseline: everything but the sealed fresh.confirm.1 decodes without a freeze.
    if evaluation_set == SEALED_UNTIL_FREEZE:
        _validated_freeze()
    return None


def require_tau_s(model_ref, evaluation_set: str, tau_s: float | None) -> None:
    """Refuse a ``labels_sukun`` arm decoded at a ``tau_s`` outside the freeze record.

    Prereg §3 makes tau_s not tunable: the record's ``tau_s.value`` and ``tau_s.reported`` are
    the only values a ``labels_sukun`` decode may use. Called after :func:`require_frozen`; it
    does not change that function's signature (the guard's pinned parameters).
    """
    if tau_s is None or evaluation_set not in EVALUATION_SETS:
        return
    if _identity(model_ref) != "arm:labels_sukun":
        return
    record = _validated_freeze()
    allowed = [record["tau_s"]["value"], *record["tau_s"]["reported"]]
    if isinstance(tau_s, bool) or not isinstance(tau_s, (int, float)) or not any(
        math.isclose(float(tau_s), float(value), rel_tol=1e-9, abs_tol=1e-12)
        for value in allowed
    ):
        raise _defuse(
            f"refusing to decode #346 arm labels_sukun ({model_ref}) on evaluation set "
            f"{evaluation_set} at tau_s={tau_s}: the freeze records only tau_s {allowed}"
        )
