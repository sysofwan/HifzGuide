"""Scan committed artifacts for an arm decode before the clean-tlog freeze (A5; r26 §8).

The A5 attestation and the guard are the enforcement; this scan is a second check over the
files git tracks. It reads only committed objects, never the working tree, and for item 4
(the sealed ``fresh.confirm.1`` manifest) it uses git history only, never opening or hashing
the manifest.
"""

from __future__ import annotations

import gzip
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

#: The commit that cut the fresh slices (#337/#366). Its sealed files may not be re-cut later.
SLICE_COMMIT = "3e3a520b4b1c9e3528b692c91da60ec067e83c8e"
SEALED_MANIFEST = "tools/tadabur/tlog/fresh/confirm.1.jsonl"
SLICE_PROVENANCE = "tools/tadabur/tlog/fresh/provenance.json"
FREEZE_RECORD = "docs/clean-tlog-freeze.json"
SEALED_PATHS = (SEALED_MANIFEST, SLICE_PROVENANCE)


@dataclass(frozen=True)
class Hit:
    """One committed artifact that names an arm decode or a sealed-file re-cut."""

    path: str
    reason: str


def _git(repo: Path, *args: str, binary: bool = False):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=not binary,
    )


def _tracked_files(repo: Path, rev: str) -> list[str]:
    result = _git(repo, "ls-tree", "-r", "--name-only", rev)
    if not isinstance(result.stdout, str) or result.returncode != 0:
        return []
    return [line for line in result.stdout.splitlines() if line]


def _show(repo: Path, rev: str, path: str) -> bytes | None:
    result = _git(repo, "show", f"{rev}:{path}", binary=True)
    if result.returncode != 0:
        return None
    return result.stdout


def _load_record(repo: Path, rev: str, path: str):
    data = _show(repo, rev, path)
    if data is None:
        return None
    try:
        if path.endswith(".gz"):
            data = gzip.decompress(data)
        return json.loads(data.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None


def _record_reasons(record: dict, keeper_sha256: frozenset[str]) -> list[str]:
    reasons: list[str] = []
    producer = record.get("producer")
    if isinstance(producer, dict) and isinstance(producer.get("identity"), dict):
        identity = producer["identity"]
        if "config_arm" in identity:
            reasons.append(f"decode manifest names arm {identity['config_arm']!r}")
        elif identity.get("checkpoint_sha256") in keeper_sha256:
            reasons.append("decode manifest names a keeper checkpoint")

    kind = record.get("kind")
    if isinstance(kind, str):
        if kind != "train":
            for parent in record.get("parents", []) or []:
                if not isinstance(parent, dict):
                    continue
                if "config_arm" in parent:
                    reasons.append(f"{kind} record names arm parent {parent['config_arm']!r}")
                    break
                if parent.get("sha256") in keeper_sha256:
                    reasons.append(f"{kind} record names a keeper parent checkpoint")
                    break
        if kind == "eval":
            for entry in record.get("data_slices", []) or []:
                if not isinstance(entry, dict):
                    continue
                role = entry.get("role")
                if isinstance(role, str) and role.startswith("fresh.confirm."):
                    reasons.append(f"decode record reads {role}")
                    break
    return reasons


def _sealed_recut_reasons(repo: Path, rev: str, slice_commit: str) -> dict[str, list[str]]:
    reasons: dict[str, list[str]] = {}
    if not slice_commit:
        return reasons
    present = _git(repo, "rev-parse", "--verify", "--quiet", f"{slice_commit}^{{commit}}")
    if present.returncode != 0:
        return reasons
    for path in SEALED_PATHS:
        touched = _git(repo, "rev-list", f"{slice_commit}..{rev}", "--", path)
        if touched.returncode == 0 and touched.stdout.strip():
            reasons.setdefault(path, []).append(
                f"sealed file was touched after the slice commit {slice_commit[:8]}")
    return reasons


def scan_committed_artifacts(repo, *, keeper_sha256=(), rev=None,
                             slice_commit: str = SLICE_COMMIT) -> list[Hit]:
    """Every tracked JSON record that names an arm decode, plus any sealed re-cut."""
    repo = Path(repo)
    target = rev or "HEAD"
    keepers = frozenset(keeper_sha256)
    reasons: dict[str, list[str]] = {}

    for path in _tracked_files(repo, target):
        if not (path.endswith(".json") or path.endswith(".json.gz")):
            continue
        record = _load_record(repo, target, path)
        if not isinstance(record, dict):
            continue
        found = _record_reasons(record, keepers)
        if found:
            reasons.setdefault(path, []).extend(found)

    for path, found in _sealed_recut_reasons(repo, target, slice_commit).items():
        reasons.setdefault(path, []).extend(found)

    return [Hit(path=path, reason="; ".join(found))
            for path, found in sorted(reasons.items())]


def slice_commit_available(repo, slice_commit: str = SLICE_COMMIT) -> bool:
    """True when ``slice_commit`` is a commit of this repository."""
    result = _git(Path(repo), "rev-parse", "--verify", "--quiet", f"{slice_commit}^{{commit}}")
    return result.returncode == 0


def _commit_id(repo: Path, ref: str) -> str | None:
    result = _git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    if result.returncode != 0:
        return None
    text = result.stdout.strip()
    return text or None


def head_commit(repo) -> str | None:
    """The full commit id of HEAD, or ``None`` on an unborn checkout."""
    return _commit_id(Path(repo), "HEAD")


def keeper_digests_at(repo, rev: str, paths) -> frozenset[str]:
    """The checkpoint digests of the committed keeper completion logs at ``rev``."""
    digests: set[str] = set()
    for path in paths:
        data = _show(Path(repo), rev, path)
        if data is None:
            continue
        try:
            record = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            continue
        if not isinstance(record, dict):
            continue
        digest = record.get("checkpoint_sha256")
        if isinstance(digest, str) and digest:
            digests.add(digest)
    return frozenset(digests)


def freeze_committed(repo, *, rev: str | None = None) -> bool:
    """Whether the freeze record is tracked at ``rev`` (HEAD by default)."""
    repo = Path(repo)
    target = rev or head_commit(repo) or "HEAD"
    return FREEZE_RECORD in _tracked_files(repo, target)


def scan_revision(repo, *, head: str | None = None) -> str:
    """Full commit the pre-freeze scan reads: HEAD's commit before the freeze, else generator."""
    repo = Path(repo)
    if head is None:
        head = head_commit(repo)
    if head is None:
        return "HEAD"
    tracked = _tracked_files(repo, head)
    if FREEZE_RECORD not in tracked:
        return head
    data = _show(repo, head, FREEZE_RECORD)
    try:
        record = json.loads(data.decode("utf-8")) if data is not None else {}
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"the committed {FREEZE_RECORD} is not valid JSON: {error}") from error
    commit = (record.get("generator") or {}).get("git_commit")
    if not isinstance(commit, str) or not commit:
        raise ValueError("the freeze record names no generator.git_commit")
    resolved = _commit_id(repo, commit)
    if resolved is None:
        raise ValueError(
            f"the freeze record's generator.git_commit {commit!r} is not a commit of this repository")
    return resolved


def scan_before_freeze(repo, *, keeper_sha256=(), slice_commit: str = SLICE_COMMIT) -> list[Hit]:
    """Scan HEAD before the freeze, or the tree at the freeze record's generator commit after."""
    return scan_committed_artifacts(
        Path(repo), keeper_sha256=keeper_sha256, rev=scan_revision(repo),
        slice_commit=slice_commit)
