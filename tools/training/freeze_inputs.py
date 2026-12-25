"""Input loading, refusal and readiness for the clean-tlog freeze generator (#409).

Prereg §6 records every input by SHA-256; the brief requires the generator to refuse while a
required input is missing, uncommitted, or has bytes other than the digest the signed text
fixes. A commitment is checked by git; besides status and the index, each ordinary input's
worktree bytes are hashed and compared with its committed blob at ``HEAD``.

``fresh.confirm.1``'s manifest is sealed: its digest is the one recorded in the committed
``tools/tadabur/tlog/fresh/provenance.json`` (``label_files``), and its own bytes are never
opened or hashed here.
"""

from __future__ import annotations

import hashlib
import json
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

from tadabur.panel_seal import SealedPanelError
from tadabur.tlog_index import sha256_file
from training import freeze_record


@dataclass(frozen=True)
class InputSpec:
    """One required input: its record name, repo-relative path, signed digest and shape."""

    name: str
    path: str
    sha256: str | None = None
    directory: bool = False
    #: When set, the digest is the entry recorded for ``path`` in this committed JSON file's
    #: ``label_files`` list; the input's own bytes are never opened or hashed.
    recorded_in: str | None = None


@dataclass(frozen=True)
class Problem:
    """One reason an input cannot be used: missing, uncommitted or wrong_digest."""

    name: str
    path: str
    kind: str


class InputRefusal(ValueError):
    """Raised by :func:`load_inputs` naming every problem input and only those."""


class GitFailure(RuntimeError):
    """A git command needed to verify the freeze inputs failed."""


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True)


def _git_records(repo: Path, *args: str) -> list[bytes] | None:
    """NUL-separated git output, or ``None`` when git refuses the command."""
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if result.returncode != 0:
        return None
    return [record for record in result.stdout.split(b"\0") if record]


def _head_entries(repo: Path, relative: str) -> dict[str, tuple[str, str]] | None:
    """``path -> (mode, object id)`` of the committed tree under ``relative``."""
    records = _git_records(repo, "ls-tree", "-r", "-z", "HEAD", "--", relative)
    if records is None:
        return None
    entries: dict[str, tuple[str, str]] = {}
    for record in records:
        meta, sep, raw_path = record.partition(b"\t")
        parts = meta.split()
        if not sep or len(parts) != 3:
            return None
        entries[raw_path.decode("utf-8")] = (parts[0].decode("ascii"),
                                             parts[2].decode("ascii"))
    return entries


def _index_entries(repo: Path, relative: str) -> dict[str, tuple[str, str]] | None:
    """``path -> (mode, object id)`` of the stage-zero index entries under ``relative``."""
    records = _git_records(repo, "ls-files", "-s", "-z", "--", relative)
    if records is None:
        return None
    entries: dict[str, tuple[str, str]] = {}
    for record in records:
        meta, sep, raw_path = record.partition(b"\t")
        parts = meta.split()
        if not sep or len(parts) != 3 or parts[2] != b"0":
            return None
        path = raw_path.decode("utf-8")
        if path in entries:
            return None
        entries[path] = (parts[0].decode("ascii"), parts[1].decode("ascii"))
    return entries


def _git_failure(action: str, result: subprocess.CompletedProcess) -> GitFailure:
    detail = result.stderr
    if isinstance(detail, bytes):
        detail = detail.decode("utf-8", "replace")
    detail = (detail or "").strip()
    return GitFailure(f"git failed to {action}" + (f": {detail}" if detail else ""))


def _unborn_head(root: Path) -> bool:
    """Whether ``root`` is a git repository whose HEAD has no commits yet."""
    inside = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--git-dir"], capture_output=True)
    if inside.returncode != 0:
        return False
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", "HEAD"],
        capture_output=True)
    return head.returncode != 0


def committed_blob_mismatches(repo: Path, relatives, *, rev: str = "HEAD") -> set[str]:
    """The requested inputs whose worktree bytes are not the committed blob at ``rev``.

    The worktree bytes themselves are hashed (one batched ``hash-object`` call, no filters) and
    compared with the blob ids in ``rev``'s tree (one batched ``ls-tree`` call), whatever
    ``git status`` or the index says.  A path absent from both the worktree and ``rev`` is not a
    mismatch; absence from only one side, or a non-regular worktree entry, is.  A failed git
    command raises :class:`GitFailure` rather than making every input look uncommitted.
    """
    root = Path(repo).resolve()
    requests = sorted({Path(relative).as_posix() for relative in relatives})
    if not requests:
        return set()
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "-z", rev, "--", *requests],
        capture_output=True)
    if listed.returncode != 0:
        if rev == "HEAD" and _unborn_head(root):
            records = []
        else:
            raise _git_failure("read the committed tree", listed)
    else:
        records = [record for record in listed.stdout.split(b"\0") if record]
    committed: dict[str, str] = {}
    for record in records:
        meta, sep, raw_path = record.partition(b"\t")
        parts = meta.split()
        if not sep or len(parts) != 3:
            raise GitFailure("git failed to parse the committed tree")
        path = raw_path.decode("utf-8")
        mode = parts[0].decode("ascii")
        committed[path] = parts[2].decode("ascii") if mode in ("100644", "100755") else ""

    files: set[str] = set()
    nonregular: set[str] = set()
    for relative in requests:
        path = root / relative
        try:
            mode = path.lstat().st_mode
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as error:
            raise OSError(f"cannot inspect {relative}: {error}") from error
        if stat.S_ISREG(mode):
            files.add(relative)
        elif stat.S_ISDIR(mode):
            for child in sorted(path.rglob("*")):
                try:
                    child_mode = child.lstat().st_mode
                except OSError as error:
                    raise OSError(f"cannot inspect {child}: {error}") from error
                if stat.S_ISDIR(child_mode):
                    continue
                child_relative = child.relative_to(root).as_posix()
                if stat.S_ISREG(child_mode):
                    files.add(child_relative)
                else:
                    nonregular.add(child_relative)
        else:
            nonregular.add(relative)

    worktree: dict[str, str] = {}
    names = sorted(files)
    if names:
        result = subprocess.run(
            ["git", "-C", str(root), "hash-object", "--no-filters", "--stdin-paths"],
            input="".join(f"{name}\n" for name in names).encode("utf-8"),
            capture_output=True)
        if result.returncode != 0:
            raise _git_failure("hash the worktree inputs", result)
        ids = result.stdout.decode("ascii").split()
        if len(ids) != len(names):
            raise GitFailure("git failed to hash every requested input")
        worktree = dict(zip(names, ids))

    mismatched = [path for path in set(committed) | files | nonregular
                  if path in nonregular or committed.get(path) != worktree.get(path)]
    return {relative for relative in requests
            if any(path == relative or path.startswith(relative + "/")
                   for path in mismatched)}


def _is_committed_clean(repo: Path, relative: str) -> bool:
    tracked = _git(repo, "ls-files", "--error-unmatch", "--", relative)
    if tracked.returncode != 0:
        return False
    status = _git(repo, "status", "--porcelain", "--", relative)
    return status.returncode == 0 and not status.stdout.strip()


def _safe_relative(spec: InputSpec, repo: Path) -> Path | None:
    raw = Path(spec.path)
    if raw.is_absolute() or ".." in raw.parts or not raw.parts:
        return None
    root = repo.resolve()
    candidate = (repo / raw).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return raw


def _recorded_digest(repo: Path, spec: InputSpec) -> str | None:
    shown = subprocess.run(
        ["git", "-C", str(Path(repo).resolve()), "show", f"HEAD:{spec.recorded_in}"],
        capture_output=True)
    if shown.returncode != 0:
        return None
    try:
        record = json.loads(shown.stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    entries = record.get("label_files", [])
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if entry.get("path") == spec.path and isinstance(entry.get("sha256"), str):
            return entry["sha256"]
    return None


def _digest_directory(entries: list[dict]) -> str:
    body = "\n".join(f"{entry['path']} {entry['sha256']}" for entry in entries)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _inspect(spec: InputSpec, repo: Path,
             mismatches: set[str]) -> tuple[Problem | None, dict | None]:
    """Return the one problem (if any) and the loaded entry for a single input."""
    relative = _safe_relative(spec, repo)
    if relative is None:
        return Problem(spec.name, spec.path, "missing"), None
    path = repo / relative
    if spec.directory:
        if not path.is_dir():
            return Problem(spec.name, spec.path, "missing"), None
        relative_posix = relative.as_posix()
        committed = _head_entries(repo, relative_posix)
        staged = _index_entries(repo, relative_posix)
        if committed is None or staged != committed:
            return Problem(spec.name, spec.path, "uncommitted"), None
        if relative_posix in mismatches:
            return Problem(spec.name, spec.path, "uncommitted"), None
        root = repo.resolve()
        present = {file.resolve().relative_to(root).as_posix(): file
                   for file in path.rglob("*") if file.is_file()}
        if set(present) != set(committed):
            return Problem(spec.name, spec.path, "uncommitted"), None
        entries: list[dict] = []
        for rel in sorted(committed):
            data = present[rel].read_bytes()
            entries.append({"path": rel, "sha256": hashlib.sha256(data).hexdigest()})
        digest = _digest_directory(entries)
        if spec.sha256 is not None and digest != spec.sha256:
            return Problem(spec.name, spec.path, "wrong_digest"), None
        return None, {"path": spec.path, "sha256": digest, "files": entries}

    if not path.is_file():
        return Problem(spec.name, spec.path, "missing"), None

    if spec.recorded_in is not None:
        # The sealed manifest's bytes are never opened or hashed, and no worktree status or
        # diff may name it (git would hash a touched file). Compare the stage-zero index entry
        # with the committed tree entry using git objects only; the provenance file is an
        # ordinary input to the byte check, and the digest comes from its committed blob.
        relative_posix = relative.as_posix()
        committed = _head_entries(repo, relative_posix)
        staged = _index_entries(repo, relative_posix)
        if committed is None or staged != committed or relative_posix not in committed:
            return Problem(spec.name, spec.path, "uncommitted"), None
        provenance_rel = Path(spec.recorded_in)
        if not _is_committed_clean(repo, provenance_rel.as_posix()):
            return Problem(spec.name, spec.path, "uncommitted"), None
        if provenance_rel.as_posix() in mismatches:
            return Problem(spec.name, spec.path, "uncommitted"), None
        digest = _recorded_digest(repo, spec)
        if digest is None or not freeze_record._SHA256_HEX.fullmatch(digest):
            return Problem(spec.name, spec.path, "wrong_digest"), None
        if spec.sha256 is not None and digest != spec.sha256:
            return Problem(spec.name, spec.path, "wrong_digest"), None
        return None, {"path": spec.path, "sha256": digest}

    relative_posix = relative.as_posix()
    if not _is_committed_clean(repo, relative_posix):
        return Problem(spec.name, spec.path, "uncommitted"), None
    if relative_posix in mismatches:
        return Problem(spec.name, spec.path, "uncommitted"), None
    digest = sha256_file(path)
    if spec.sha256 is not None and digest != spec.sha256:
        return Problem(spec.name, spec.path, "wrong_digest"), None
    return None, {"path": spec.path, "sha256": digest}


def _inspect_all(specs, repo: Path) -> tuple[list[Problem], dict]:
    specs = list(specs)
    ordinary = []
    for spec in specs:
        if spec.recorded_in is not None:
            ordinary.append(Path(spec.recorded_in).as_posix())
            continue
        relative = _safe_relative(spec, repo)
        if relative is not None:
            ordinary.append(relative.as_posix())
    mismatches = committed_blob_mismatches(repo, ordinary)
    problems: list[Problem] = []
    loaded: dict[str, dict] = {}
    for spec in specs:
        try:
            problem, entry = _inspect(spec, repo, mismatches)
        except SealedPanelError:
            raise
        except (OSError, ValueError, RuntimeError):
            problem, entry = Problem(spec.name, spec.path, "uncommitted"), None
        if problem is not None:
            problems.append(problem)
        else:
            loaded[spec.name] = entry
    return problems, loaded


def check_inputs(specs, *, repo) -> list[Problem]:
    """Every problem at once, in spec order; never raises and never writes."""
    problems, _ = _inspect_all(specs, Path(repo))
    return problems


def load_inputs(specs, *, repo) -> dict:
    """Load every input's ``{path, sha256}`` (and ``files`` for a directory), or refuse."""
    problems, loaded = _inspect_all(specs, Path(repo))
    if problems:
        detail = "; ".join(f"{problem.name} ({problem.kind}): {problem.path}"
                           for problem in problems)
        raise InputRefusal(f"required freeze inputs are not ready: {detail}")
    return loaded


def _signed_digest(name: str) -> str | None:
    dotted = f"inputs.{name}.sha256"
    for path, value, _ in freeze_record.SIGNED_CONSTANTS:
        if path == dotted:
            return value
    return None


def _spec(name: str, path: str, *, directory: bool = False,
          recorded_in: str | None = None) -> InputSpec:
    return InputSpec(name, path, _signed_digest(name), directory=directory,
                     recorded_in=recorded_in)


FRESH_DIR = "tools/tadabur/tlog/fresh"
LOOK_DIR = "tools/tadabur/look_mistake"
DIAL_DIR = "tools/tadabur/confidence_dial"
DELIBERATE_DIR = "tools/tadabur/deliberate_takes"
TRUTH_DIR = "tools/tadabur/truth_panel"
QDAT_DIR = "tools/tadabur/nonpro_eval/qdat"
SHIP_A_DIR = "tools/tadabur/ship_a"

#: The real table: every ``freeze_record.INPUT_NAMES`` entry plus the #342 seen-ayat list.
INPUT_SPECS: tuple[InputSpec, ...] = (
    _spec("fresh_look_manifest", f"{FRESH_DIR}/look.jsonl"),
    _spec("fresh_meta", f"{FRESH_DIR}/meta.json"),
    _spec("fresh_confirm_1_manifest", f"{FRESH_DIR}/confirm.1.jsonl",
          recorded_in=f"{FRESH_DIR}/provenance.json"),
    _spec("dial_manifest_base_look", f"{DIAL_DIR}/base/manifest.json.gz"),
    _spec("dial_manifest_h448_look", f"{DIAL_DIR}/h448/manifest.json.gz"),
    _spec("substitution_sizing_words", "tools/tadabur/substitution_sizing/words.jsonl.gz"),
    _spec("substitution_sizing_json", "docs/substitution-sizing.json"),
    _spec("look_mistake_key", f"{LOOK_DIR}/key.jsonl"),
    _spec("look_mistake_draw", f"{LOOK_DIR}/draw.json"),
    _spec("look_mistake_allocation", f"{LOOK_DIR}/allocation.json"),
    _spec("look_mistake_order", f"{LOOK_DIR}/order.jsonl"),
    _spec("look_mistake_verdicts", f"{LOOK_DIR}/verdicts.jsonl"),
    _spec("look_mistake_frame", f"{LOOK_DIR}/frame.jsonl.gz"),
    _spec("look_mistake_snips", f"{LOOK_DIR}/snips.jsonl"),
    _spec("look_mistake_worklist", f"{LOOK_DIR}/worklist.jsonl"),
    _spec("deliberate_sites", f"{DELIBERATE_DIR}/sites.jsonl"),
    _spec("deliberate_take_log", f"{DELIBERATE_DIR}/takes.jsonl"),
    _spec("deliberate_take_references", f"{DELIBERATE_DIR}/references.jsonl"),
    _spec("deliberate_takes_provenance", f"{DELIBERATE_DIR}/provenance.json"),
    _spec("deliberate_decodes_base", f"{DELIBERATE_DIR}/decodes/base/manifest.json.gz"),
    _spec("deliberate_decodes_h448", f"{DELIBERATE_DIR}/decodes/h448/manifest.json.gz"),
    _spec("deliberate_decodes_provenance_base",
          f"{DELIBERATE_DIR}/decodes/base/provenance.json"),
    _spec("deliberate_decodes_provenance_h448",
          f"{DELIBERATE_DIR}/decodes/h448/provenance.json"),
    _spec("truth_panel_worklist", f"{TRUTH_DIR}/worklist.jsonl"),
    _spec("truth_panel_draw", f"{TRUTH_DIR}/draw.json"),
    _spec("truth_panel_verdicts", f"{TRUTH_DIR}/verdicts.jsonl"),
    _spec("qdat_worklist", f"{QDAT_DIR}/worklist.jsonl"),
    _spec("qdat_decodes_base", f"{QDAT_DIR}/decodes.base.jsonl.gz"),
    _spec("qdat_decodes_h448", f"{QDAT_DIR}/decodes.h448.jsonl.gz"),
    _spec("qdat_decode_report", "tools/tadabur/nonpro_eval/report.json"),
    _spec("ship_a_worklist", f"{SHIP_A_DIR}/worklist.jsonl"),
    _spec("ship_a_sites", f"{SHIP_A_DIR}/sites.jsonl"),
    _spec("ship_a_waqf_guard", f"{SHIP_A_DIR}/waqf_guard.jsonl"),
    _spec("ship_a_onset_guard", f"{SHIP_A_DIR}/onset_guard.jsonl"),
    _spec("staged_audio_clips", "tools/tadabur/staged_audio/clips.jsonl"),
    _spec("listening_verdicts", "tools/tadabur/listening_session/verdicts.jsonl"),
    _spec("exclusion_verdicts", "tools/tadabur/listening_session/verdicts.jsonl"),
    _spec("exposure_registry", "tools/tadabur/exposure", directory=True),
    _spec("plant_pairs", "tools/tadabur/plant_v2/plants.jsonl"),
    _spec("arm_log_control", "tools/training/arm_runs/control/completion.json"),
    _spec("arm_log_labels_sukun", "tools/training/arm_runs/labels_sukun/completion.json"),
    _spec("keeper_run_config_control",
          "tools/training/arm_runs/control/run_config.json"),
    _spec("keeper_run_config_labels_sukun",
          "tools/training/arm_runs/labels_sukun/run_config.json"),
    _spec("keeper_provenance_control",
          "tools/training/arm_runs/control/provenance.json"),
    _spec("keeper_provenance_labels_sukun",
          "tools/training/arm_runs/labels_sukun/provenance.json"),
    _spec("arm_file_control", "tools/training/arms/control.json"),
    _spec("arm_file_labels_sukun", "tools/training/arms/labels_sukun.json"),
    _spec("substitution_sizing_provenance",
          "tools/tadabur/substitution_sizing/provenance.json"),
    _spec("quran_db", "data/quran.db"),
    _spec("label_set_manifest",
          "tools/training/label_run/2026-12-07-full-r2/labels.manifest.json"),
    _spec("x2_text_prior_references",
          "tools/tadabur/exposure/tlog.training.v2.rows.json"),
    _spec("g1_power_record", f"{LOOK_DIR}/power.json"),
    _spec("label_set_seen_ayat",
          "tools/training/label_run/2026-12-07-full-r2/seen_ayat.json"),
)
