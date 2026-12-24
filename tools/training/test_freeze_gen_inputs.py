"""Input loading, refusal and readiness for the clean-tlog freeze generator (#409, round 1).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
``training.freeze_inputs`` (prereg §6: "every input by SHA-256"; the brief: refuse "while a
required input is missing, uncommitted or has the wrong digest", naming it):

* ``InputSpec(name, path, sha256=None, directory=False)`` -- one required input: its record
  name, its repo-relative path, the digest the signed text fixes (or ``None``) and whether it is
  a directory hashed by listing its files.
* ``Problem`` -- a frozen record with ``name``, ``path`` and ``kind``, where ``kind`` is
  ``"missing"`` (no such file), ``"uncommitted"`` (untracked, or any staged or unstaged change)
  or ``"wrong_digest"`` (committed, but not the bytes the signed text names).
* ``check_inputs(specs, *, repo) -> list[Problem]`` -- never raises, never writes; every problem
  at once, in spec order.
* ``load_inputs(specs, *, repo) -> dict`` -- ``{name: {"path", "sha256"}}`` (a directory adds
  ``"files"``: each file's repo-relative ``path`` and ``sha256``, sorted by path); raises
  ``InputRefusal`` (a ``ValueError``) whose message names **every** problem input.
* ``INPUT_SPECS`` -- the real table: it covers every input name of the schema
  (``freeze_record.INPUT_NAMES``), plus ``label_set_seen_ayat`` (principal r12 §2: the committed
  list of ayat with a labelled sukun site in #342, which does not exist yet), and carries the
  digest the signed text fixes wherever ``freeze_record.SIGNED_CONSTANTS`` names one.

``training.clean_tlog_freeze.main(argv, *, specs=None)``:

* ``--check`` is the readiness mode: it prints every problem and returns/exits non-zero when
  there is one, 0 otherwise, and **writes nothing**. It needs only ``--repo``.
* without ``--check`` it needs ``--repo``, ``--out-dir``, ``--frozen-on``,
  ``--attest-no-arm-decoded`` and ``--attest-confirm-1-sealed``, and refuses (``SystemExit`` whose
  text names every problem input) before writing a byte.
"""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path

import pytest

from training import clean_tlog_freeze, freeze_inputs, freeze_record
from training.freeze_inputs import InputRefusal, InputSpec, check_inputs, load_inputs

PROBLEM_KINDS = {"missing", "uncommitted", "wrong_digest"}


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=test", "-c",
                    "user.email=test@example.com", "-c", "commit.gpgsign=false", *args],
                   check=True, capture_output=True)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "checkout"
    root.mkdir()
    (root / "README.md").write_text("repo\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "README.md")
    _git(root, "commit", "-qm", "init")
    return root


def _put(root: Path, relative: str, text: str, state: str = "committed") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if state == "untracked":
        return
    _git(root, "add", relative)
    if state == "staged":
        return
    _git(root, "commit", "-qm", f"add {relative}")
    if state == "modified":
        path.write_text(text + "edited\n", encoding="utf-8")
    elif state == "modified_and_staged":
        path.write_text(text + "edited\n", encoding="utf-8")
        _git(root, "add", relative)
    else:
        assert state == "committed", state


def _kinds(problems) -> dict[str, str]:
    return {problem.name: problem.kind for problem in problems}


# --- the table ------------------------------------------------------------------------------


def test_the_table_covers_every_input_the_schema_requires_and_the_seen_ayat_list():
    names = [spec.name for spec in freeze_inputs.INPUT_SPECS]

    assert len(names) == len(set(names))
    assert set(freeze_record.INPUT_NAMES) <= set(names)
    assert "label_set_seen_ayat" in names


def test_the_table_carries_every_digest_the_signed_text_fixes():
    by_name = {spec.name: spec for spec in freeze_inputs.INPUT_SPECS}
    signed = {dotted.split(".")[1]: digest
              for dotted, digest, _ in freeze_record.SIGNED_CONSTANTS
              if dotted.startswith("inputs.") and dotted.endswith(".sha256")}

    assert signed                                # look_mistake_key, deliberate_sites, ...
    for name, digest in signed.items():
        assert by_name[name].sha256 == digest, name


def test_every_spec_path_is_repo_relative_and_stays_inside_the_repo():
    for spec in freeze_inputs.INPUT_SPECS:
        path = Path(spec.path)
        assert not path.is_absolute(), spec.name
        assert ".." not in path.parts, spec.name


# --- check_inputs ---------------------------------------------------------------------------


def test_a_committed_clean_input_with_the_right_digest_has_no_problem(repo):
    _put(repo, "data/a.txt", "alpha\n")

    problems = check_inputs([InputSpec("a", "data/a.txt", _sha("alpha\n"))], repo=repo)

    assert problems == []


def test_an_input_with_no_signed_digest_needs_only_to_exist_and_be_committed(repo):
    _put(repo, "data/a.txt", "alpha\n")

    assert check_inputs([InputSpec("a", "data/a.txt")], repo=repo) == []


@pytest.mark.parametrize(("state", "kind"), [
    ("untracked", "uncommitted"),
    ("staged", "uncommitted"),
    ("modified", "uncommitted"),
    ("modified_and_staged", "uncommitted"),
])
def test_an_input_that_is_not_committed_and_clean_is_refused(repo, state, kind):
    _put(repo, "data/a.txt", "alpha\n", state)

    problems = check_inputs([InputSpec("a", "data/a.txt")], repo=repo)

    assert [(p.name, p.kind) for p in problems] == [("a", kind)]


def test_a_missing_input_is_reported_missing(repo):
    problems = check_inputs([InputSpec("a", "data/a.txt")], repo=repo)

    assert [(p.name, p.kind, p.path) for p in problems] == [("a", "missing", "data/a.txt")]


def test_a_committed_input_with_other_bytes_than_the_signed_digest_is_a_wrong_digest(repo):
    _put(repo, "data/a.txt", "alpha\n")

    problems = check_inputs([InputSpec("a", "data/a.txt", _sha("beta\n"))], repo=repo)

    assert [(p.name, p.kind) for p in problems] == [("a", "wrong_digest")]


def test_every_problem_is_listed_at_once_in_spec_order(repo):
    _put(repo, "data/ok.txt", "ok\n")
    _put(repo, "data/dirty.txt", "dirty\n", "modified")
    _put(repo, "data/stale.txt", "stale\n")
    specs = [
        InputSpec("absent", "data/absent.txt"),
        InputSpec("ok", "data/ok.txt", _sha("ok\n")),
        InputSpec("dirty", "data/dirty.txt"),
        InputSpec("stale", "data/stale.txt", _sha("other\n")),
        InputSpec("untracked", "data/untracked.txt"),
    ]
    _put(repo, "data/untracked.txt", "u\n", "untracked")

    problems = check_inputs(specs, repo=repo)

    assert [(p.name, p.kind) for p in problems] == [
        ("absent", "missing"), ("dirty", "uncommitted"), ("stale", "wrong_digest"),
        ("untracked", "uncommitted")]
    assert {p.kind for p in problems} <= PROBLEM_KINDS


def test_checking_changes_nothing_in_the_checkout(repo):
    _put(repo, "data/dirty.txt", "dirty\n", "modified")
    before = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                            capture_output=True, text=True).stdout

    check_inputs([InputSpec("dirty", "data/dirty.txt"), InputSpec("absent", "x")], repo=repo)

    after = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                           capture_output=True, text=True).stdout
    assert before == after


def test_a_path_that_escapes_the_repo_is_refused_not_followed(tmp_path, repo):
    outside = tmp_path / "outside.txt"
    outside.write_text("x\n", encoding="utf-8")

    problems = check_inputs([InputSpec("escape", "../outside.txt")], repo=repo)

    assert [p.name for p in problems] == ["escape"]


def test_a_directory_with_an_uncommitted_file_is_an_uncommitted_input(repo):
    _put(repo, "reg/a.json", "a\n")
    _put(repo, "reg/b.json", "b\n", "untracked")

    problems = check_inputs([InputSpec("registry", "reg", directory=True)], repo=repo)

    assert [(p.name, p.kind) for p in problems] == [("registry", "uncommitted")]


def test_a_missing_directory_is_missing(repo):
    problems = check_inputs([InputSpec("registry", "reg", directory=True)], repo=repo)

    assert [(p.name, p.kind) for p in problems] == [("registry", "missing")]


# --- load_inputs ----------------------------------------------------------------------------


def test_loading_returns_each_inputs_path_and_sha256(repo):
    _put(repo, "data/a.txt", "alpha\n")
    _put(repo, "data/b.txt", "beta\n")

    loaded = load_inputs([InputSpec("a", "data/a.txt", _sha("alpha\n")),
                          InputSpec("b", "data/b.txt")], repo=repo)

    assert loaded == {"a": {"path": "data/a.txt", "sha256": _sha("alpha\n")},
                      "b": {"path": "data/b.txt", "sha256": _sha("beta\n")}}


def test_a_directory_is_hashed_by_listing_the_files_used(repo):
    _put(repo, "reg/b.json", "b\n")
    _put(repo, "reg/a.json", "a\n")

    entry = load_inputs([InputSpec("registry", "reg", directory=True)], repo=repo)["registry"]

    assert entry["path"] == "reg"
    assert entry["files"] == [{"path": "reg/a.json", "sha256": _sha("a\n")},
                              {"path": "reg/b.json", "sha256": _sha("b\n")}]
    assert freeze_record._SHA256_HEX.fullmatch(entry["sha256"])


def test_a_directory_digest_follows_its_files(repo):
    _put(repo, "reg/a.json", "a\n")
    first = load_inputs([InputSpec("registry", "reg", directory=True)], repo=repo)
    _put(repo, "reg/a.json", "changed\n")
    second = load_inputs([InputSpec("registry", "reg", directory=True)], repo=repo)

    assert first["registry"]["sha256"] != second["registry"]["sha256"]


def test_loading_is_reproducible(repo):
    _put(repo, "data/a.txt", "alpha\n")
    specs = [InputSpec("a", "data/a.txt")]

    assert load_inputs(specs, repo=repo) == load_inputs(specs, repo=repo)


def test_loading_refuses_naming_every_problem_input_and_only_those(repo):
    _put(repo, "data/dirty.txt", "dirty\n", "modified")
    _put(repo, "data/stale.txt", "stale\n")
    _put(repo, "data/fine.txt", "fine\n")
    specs = [InputSpec("absent_input", "data/absent.txt"),
             InputSpec("dirty_input", "data/dirty.txt"),
             InputSpec("stale_input", "data/stale.txt", _sha("other\n")),
             InputSpec("fine_input", "data/fine.txt", _sha("fine\n"))]
    assert _kinds(check_inputs(specs, repo=repo)) == {
        "absent_input": "missing", "dirty_input": "uncommitted", "stale_input": "wrong_digest"}

    with pytest.raises(InputRefusal) as refusal:
        load_inputs(specs, repo=repo)

    assert isinstance(refusal.value, ValueError)
    message = str(refusal.value)
    for name in ("absent_input", "dirty_input", "stale_input"):
        assert name in message, name
    assert "fine_input" not in message


# --- readiness on the real table ------------------------------------------------------------


def test_an_empty_checkout_is_missing_every_input_including_the_seen_ayat_list(repo):
    problems = check_inputs(freeze_inputs.INPUT_SPECS, repo=repo)

    assert _kinds(problems) == {spec.name: "missing" for spec in freeze_inputs.INPUT_SPECS}
    assert "label_set_seen_ayat" in _kinds(problems)


# --- the command line -----------------------------------------------------------------------


def _run(argv, specs, capsys) -> tuple[int, str]:
    """The exit code (0 for a normal return) and everything the command said."""
    code = 0
    try:
        returned = clean_tlog_freeze.main(argv, specs=specs)
        code = returned or 0
    except SystemExit as stop:
        code = stop.code if isinstance(stop.code, int) else 1
        said = str(stop.code) if not isinstance(stop.code, int) and stop.code else ""
        captured = capsys.readouterr()
        return code, said + captured.out + captured.err
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and ".git" not in p.parts}


def _problem_specs(repo: Path) -> list[InputSpec]:
    _put(repo, "data/dirty.txt", "dirty\n", "modified")
    _put(repo, "data/stale.txt", "stale\n")
    return [InputSpec("absent_input", "data/absent.txt"),
            InputSpec("dirty_input", "data/dirty.txt"),
            InputSpec("stale_input", "data/stale.txt", _sha("other\n"))]


def test_readiness_lists_every_missing_input_at_once_and_writes_nothing(repo, tmp_path, capsys):
    specs = _problem_specs(repo)
    before = _tree(repo)

    code, said = _run(["--check", "--repo", str(repo)], specs, capsys)

    assert code != 0
    for name in ("absent_input", "dirty_input", "stale_input"):
        assert name in said
    assert _tree(repo) == before
    assert not (repo / "docs").exists()


def test_readiness_on_the_real_table_names_the_seen_ayat_list(repo, capsys):
    code, said = _run(["--check", "--repo", str(repo)], None, capsys)

    assert code != 0
    assert "label_set_seen_ayat" in said
    for name in freeze_record.INPUT_NAMES:
        assert name in said, name


def test_readiness_is_clean_when_every_input_is_ready_and_still_writes_nothing(repo, capsys):
    _put(repo, "data/a.txt", "alpha\n")
    before = _tree(repo)

    code, _ = _run(["--check", "--repo", str(repo)], [InputSpec("a", "data/a.txt")], capsys)

    assert code == 0
    assert _tree(repo) == before


WRITE_FLAGS = ["--frozen-on", "2026-12-24", "--attest-no-arm-decoded",
               "--attest-confirm-1-sealed"]


def test_the_generator_refuses_to_write_naming_every_problem_input(repo, tmp_path, capsys):
    specs = _problem_specs(repo)
    out = tmp_path / "out"

    code, said = _run(["--repo", str(repo), "--out-dir", str(out), *WRITE_FLAGS], specs, capsys)

    assert code != 0
    for name in ("absent_input", "dirty_input", "stale_input"):
        assert name in said
    assert not out.exists() or not any(out.iterdir())


@pytest.mark.parametrize("state", ["untracked", "staged", "modified"])
def test_an_uncommitted_input_stops_the_run_before_any_file_is_written(repo, tmp_path, capsys,
                                                                       state):
    _put(repo, "data/a.txt", "alpha\n", state)
    out = tmp_path / "out"

    code, said = _run(["--repo", str(repo), "--out-dir", str(out), *WRITE_FLAGS],
                      [InputSpec("only_input", "data/a.txt")], capsys)

    assert code != 0
    assert "only_input" in said
    assert not out.exists() or not any(out.iterdir())


# --- the sealed fresh.confirm.1 manifest is never opened or hashed (prereg §6; A5) ----------

REAL_FRESH = Path(__file__).resolve().parents[1] / "tadabur" / "tlog" / "fresh"
FRESH = "tools/tadabur/tlog/fresh"
MANIFEST = f"{FRESH}/confirm.1.jsonl"
#: The digest the slice commit recorded for the manifest: deliberately not the digest of the
#: stand-in manifest's bytes below, so hashing the file would be seen as a different value.
RECORDED = _sha("the digest recorded when the slice was committed\n")
SEALED_SPEC_NAME = "fresh_confirm_1_manifest"


@pytest.fixture
def sealed(repo) -> Path:
    """A synthetic checkout of the fresh slice: the committed ``meta.json`` (copied from the
    real one, which is not the manifest) and ``provenance.json`` (whose ``label_files`` carries
    the recorded digest, in the real file's shape), and a committed manifest whose bytes do not
    hash to that digest. The real manifest is never read."""
    _put(repo, f"{FRESH}/meta.json", (REAL_FRESH / "meta.json").read_text(encoding="utf-8"))
    _put(repo, f"{FRESH}/provenance.json", json.dumps(
        {"kind": "label", "label_files": [{"path": MANIFEST, "sha256": RECORDED}]}) + "\n")
    _put(repo, MANIFEST, "stand-in rows that hash to something else\n")
    assert _sha("stand-in rows that hash to something else\n") != RECORDED
    return repo


@pytest.fixture
def manifest_opens(monkeypatch) -> list[str]:
    """Every attempt, by any Python route, to open a file named ``confirm.1.jsonl``."""
    attempts: list[str] = []

    def guard(real):
        def guarded(file, *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)) and (
                    os.path.basename(os.fsdecode(file)) == "confirm.1.jsonl"):
                attempts.append(os.fsdecode(file))
                raise AssertionError(f"the sealed manifest was opened: {os.fsdecode(file)}")
            return real(file, *args, **kwargs)
        return guarded

    monkeypatch.setattr(builtins, "open", guard(builtins.open))
    monkeypatch.setattr(io, "open", guard(io.open))
    monkeypatch.setattr(os, "open", guard(os.open))
    return attempts


def _sealed_spec() -> InputSpec:
    spec = next(s for s in freeze_inputs.INPUT_SPECS if s.name == SEALED_SPEC_NAME)
    assert spec.path == MANIFEST
    return spec


def test_the_digest_the_table_relies_on_is_recorded_in_the_committed_slice_files():
    provenance = json.loads((REAL_FRESH / "provenance.json").read_text(encoding="utf-8"))

    recorded = {entry["path"]: entry["sha256"] for entry in provenance["label_files"]}

    assert freeze_record._SHA256_HEX.fullmatch(recorded[MANIFEST])


def test_readiness_neither_opens_nor_hashes_the_sealed_manifest(sealed, manifest_opens):
    problems = check_inputs(freeze_inputs.INPUT_SPECS, repo=sealed)

    assert SEALED_SPEC_NAME not in {problem.name for problem in problems}
    assert manifest_opens == []


def test_loading_takes_the_recorded_digest_and_never_the_manifests_own(sealed, manifest_opens):
    loaded = load_inputs([_sealed_spec()], repo=sealed)

    assert loaded[SEALED_SPEC_NAME] == {"path": MANIFEST, "sha256": RECORDED}
    assert manifest_opens == []


def test_the_readiness_command_never_opens_the_sealed_manifest(sealed, manifest_opens, capsys):
    code, said = _run(["--check", "--repo", str(sealed)], None, capsys)

    assert code != 0                        # every other input is missing from this checkout
    assert SEALED_SPEC_NAME not in said
    assert manifest_opens == []


def test_the_write_path_never_opens_the_sealed_manifest(sealed, manifest_opens, tmp_path,
                                                        capsys, monkeypatch):
    # With the sealed manifest the only input and every input ready, the write path loads the
    # inputs and then refuses for want of the rest (no section is collected yet). The refusal
    # must be that one: a SystemExit with a message that is not about an input, reached after the
    # inputs were checked, so an early crash cannot pass for "never opened".
    checked: list[str] = []
    for name in ("check_inputs", "load_inputs"):
        real = getattr(freeze_inputs, name)
        monkeypatch.setattr(freeze_inputs, name,
                            lambda *a, _real=real, _name=name, **k: (
                                checked.append(_name), _real(*a, **k))[1])

    with pytest.raises(SystemExit) as stop:
        clean_tlog_freeze.main(["--repo", str(sealed), "--out-dir", str(tmp_path / "out"),
                                *WRITE_FLAGS], specs=[_sealed_spec()])

    said = stop.value.code
    assert isinstance(said, str) and said.strip()
    assert checked, "the write path refused before it checked the inputs"
    assert SEALED_SPEC_NAME not in said
    assert "not ready" not in said
    assert not (tmp_path / "out").exists()
    assert manifest_opens == []


def test_the_guard_that_watches_for_the_manifest_can_fail(sealed, manifest_opens):
    with pytest.raises(AssertionError, match="sealed manifest"):
        (sealed / MANIFEST).read_bytes()

    assert len(manifest_opens) == 1
