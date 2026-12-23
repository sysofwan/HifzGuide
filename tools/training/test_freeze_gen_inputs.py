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

import hashlib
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


def test_loading_refuses_naming_every_problem_input(repo):
    _put(repo, "data/dirty.txt", "dirty\n", "modified")
    specs = [InputSpec("absent_input", "data/absent.txt"),
             InputSpec("dirty_input", "data/dirty.txt"),
             InputSpec("stale_input", "data/dirty.txt", _sha("other\n"))]

    with pytest.raises(InputRefusal) as refusal:
        load_inputs(specs, repo=repo)

    assert isinstance(refusal.value, ValueError)
    for name in ("absent_input", "dirty_input"):
        assert name in str(refusal.value)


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
