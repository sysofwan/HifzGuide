"""Regression tests for the round-2 self-check findings (S2.1-S2.3, #409)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from training import freeze_calc, freeze_fixtures as fixtures, freeze_render
from training.freeze_inputs import InputRefusal, InputSpec, check_inputs, load_inputs

MANIFEST = "tools/tadabur/tlog/fresh/confirm.1.jsonl"
PROVENANCE = "tools/tadabur/tlog/fresh/provenance.json"


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=test", "-c",
                    "user.email=test@example.com", "-c", "commit.gpgsign=false", *args],
                   check=True, capture_output=True)


def _write(root: Path, relative: str, content: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "checkout"
    root.mkdir()
    (root / "README.md").write_text("repo\n", encoding="utf-8")
    _write(root, "reg/a.json", "a\n")
    _write(root, "reg/b.json", "b\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    return root


@pytest.mark.parametrize("state", ["unstaged", "staged"])
def test_a_tracked_file_deleted_from_a_directory_input_is_uncommitted(repo, state):
    if state == "unstaged":
        (repo / "reg/b.json").unlink()
    else:
        _git(repo, "rm", "-q", "reg/b.json")
    spec = InputSpec("registry", "reg", directory=True)

    problems = check_inputs([spec], repo=repo)

    assert [(p.name, p.kind) for p in problems] == [("registry", "uncommitted")]
    with pytest.raises(InputRefusal, match="registry"):
        load_inputs([spec], repo=repo)


def test_directory_input_checks_never_run_a_git_status_or_diff_that_reads_the_worktree(
        repo, monkeypatch):
    _write(repo, PROVENANCE, json.dumps(
        {"kind": "label", "label_files": [{"path": MANIFEST, "sha256": "5" * 64}]}))
    _write(repo, MANIFEST, "stand-in rows\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "slice")
    # A worktree-reading git command would hash this edited sealed manifest.
    _write(repo, MANIFEST, "edited rows\n")
    commands: list[list[str]] = []

    class Spy(subprocess.Popen):
        def __init__(self, args, *a, **k):
            commands.append([args] if isinstance(args, str) else [str(part) for part in args])
            super().__init__(args, *a, **k)

    monkeypatch.setattr(subprocess, "Popen", Spy)

    assert check_inputs([InputSpec("registry", "reg", directory=True)], repo=repo) == []

    for command in commands:
        if "git" not in Path(command[0]).name or not {"status", "diff"} & set(command):
            continue
        pathspec = command[command.index("--") + 1:] if "--" in command else []
        assert pathspec and not any(p.endswith("confirm.1.jsonl") for p in pathspec), command


def _g3_section(md: str) -> str:
    match = re.search(r"^## G3\n(.*?)(?=^## )", md, re.MULTILINE | re.DOTALL)
    assert match is not None
    return match.group(1)


def test_the_g3_section_names_the_bootstrap_draw_universe():
    md = freeze_render.render_md(freeze_render.serialize(fixtures.valid_record()))
    body = _g3_section(md)

    assert re.search(r"draw universe", body, re.IGNORECASE)
    assert re.search(r"surahs both models grade", body, re.IGNORECASE)


def test_g3_uses_its_own_margin_factor_not_the_sizing_constant(monkeypatch):
    words = [{"surah": surah, "base": (10, 1000), "h448": (20, 1000)}
             for surah in range(1, 6)]
    words += [{"surah": surah, "base": (10, 1000), "h448": (10, 1000)}
              for surah in range(6, 11)]
    monkeypatch.setattr(freeze_calc, "SIZING_MARGIN_FACTOR", 99.0)

    section = freeze_calc.g3_section(words, look_gating=2828, confirm_1_gating=5428)

    assert section["m3_pts"] == pytest.approx(
        section["gap_pts"] + 3.6 * section["se3"], abs=1e-12)
    assert section["m3_pts_both_graded"] == pytest.approx(
        section["gap_pts_both_graded"] + 3.6 * section["se3"], abs=1e-12)
