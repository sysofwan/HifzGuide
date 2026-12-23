"""Refuse to decode a clean-tlog arm on an evaluation set before the freeze (#348).

#345 (§6) requires ``docs/clean-tlog-freeze.md`` to be committed before any trained arm is
decoded on an evaluation set. This module is the one check every decode entry point calls:

* a pinned baseline -- the base Muaalem hub id or a checkpoint whose SHA-256 is
  :data:`H448_SHA256` -- may always decode an evaluation set;
* a #346 arm -- a checkpoint whose own recorded config names one of the committed arms -- is
  refused unless the freeze doc is committed at HEAD and has no staged or unstaged change;
* anything else (an unknown checkpoint, an export of an arm, another hub model) has an
  unestablished identity and is refused on an evaluation set before and after the freeze.

Identity is read from the checkpoint's recorded config, never its path or directory name.
There is no bypass flag, argument or environment switch.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import subprocess
import zipfile
from pathlib import Path

#: The checkout whose HEAD and index the freeze is checked against.
REPO_ROOT = Path(__file__).resolve().parents[2]
#: The freeze document #345 commits before any arm is decoded on an evaluation set.
FREEZE_DOC = REPO_ROOT / "docs" / "clean-tlog-freeze.md"
#: h448's checkpoint digest, from #345 (§1): a checkpoint with this SHA-256 is a baseline.
H448_SHA256 = "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a"
#: The base Muaalem model #345 names as a baseline.
BASE_MODEL = "obadx/muaalem-model-v3_2"
#: The committed #346 arms (``tools/training/arms/*.json``).
ARMS_DIR = Path(__file__).parent / "arms"
#: The #345 evaluation sets: no arm may be decoded on any of these before the freeze.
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
})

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


def _require_committed_freeze() -> None:
    """Refuse unless the literal freeze path is a committed, unmodified regular file.

    ``tadabur.tlog_index.require_committed`` resolves its path before checking Git, so an
    untracked or substituted symlink to an unchanged file would validate that target instead.
    Check the literal path here without following symlinks.
    """
    root = Path(os.path.abspath(REPO_ROOT))
    document = Path(os.path.abspath(FREEZE_DOC))
    try:
        relative = document.relative_to(root).as_posix()
    except ValueError as error:
        raise RuntimeError(f"{FREEZE_DOC} is outside {root}") from error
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


def require_frozen(model_ref, evaluation_set: str) -> None:
    """Refuse a model that may not be decoded on ``evaluation_set``; return ``None`` when allowed.

    Raises ``ValueError`` for an evaluation-set name this guard does not know (a typo cannot
    skip the guard) and ``SystemExit`` with the reason for a refusal. Every refusal names
    ``clean-tlog-freeze.md``.
    """
    if evaluation_set not in EVALUATION_SETS:
        raise ValueError(
            f"{evaluation_set!r} is not a clean-tlog evaluation set; expected one of "
            f"{sorted(EVALUATION_SETS)}"
        )
    identity = _identity(model_ref)
    if identity.startswith("baseline:"):
        return None
    if identity.startswith("arm:"):
        arm = identity.removeprefix("arm:")
        try:
            _require_committed_freeze()
        except RuntimeError as error:
            raise SystemExit(
                f"refusing to decode #346 arm {arm} ({model_ref}) on evaluation set "
                f"{evaluation_set}: {FREEZE_DOC.name} ({FREEZE_DOC}) must be committed at HEAD "
                f"and unmodified ({error})"
            ) from error
        return None
    raise SystemExit(
        f"refusing to decode {model_ref} on evaluation set {evaluation_set}: its identity "
        f"cannot be established from recorded provenance (not a pinned baseline and no #346 arm "
        f"in its config); only base Muaalem, h448 and frozen #346 arms may decode an evaluation "
        f"set, and an arm requires {FREEZE_DOC.name} ({FREEZE_DOC}) committed at HEAD"
    )
