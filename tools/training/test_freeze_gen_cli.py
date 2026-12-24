"""The generator's documented command line, run as a subprocess (#409, round 2).

Locked: later turns may add tests but never weaken or rewrite these.

``python -m training.clean_tlog_freeze --check --repo ..`` printed nothing and exited 0 because
the module defined ``main()`` and never called it, so every in-process test passed while the
documented command did nothing. These tests run the module the way ``tools/README`` and the
module docstring say (from ``tools/``, ``python -m``), so only a module that runs ``main()``
and exits with its status can pass:

* readiness (``--check``) on a checkout that lacks inputs exits non-zero and names every input
  that is not ready, among them ``label_set_seen_ayat`` (the #342 seen-ayat list that is not
  committed yet), and none that is;
* the same command on a checkout whose inputs are all committed exits 0 and says it is ready;
* the write path on a checkout that lacks an input exits non-zero, names it, and writes nothing;
* a command line argparse refuses (no ``--repo``) exits 2.

The "ready" checkout is a git repository holding the real table's inputs: the files the signed
text pins by digest (and the provenance that records the sealed confirm.1 digest) are copied from
this checkout, every other input is a placeholder, and the sealed ``fresh.confirm.1`` manifest is
never copied. A checkout with nothing committed is the other extreme.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from training.freeze_inputs import INPUT_SPECS

TOOLS = Path(__file__).resolve().parents[1]
REPO = TOOLS.parent
SEEN = next(spec for spec in INPUT_SPECS if spec.name == "label_set_seen_ayat")
OTHERS = tuple(spec.name for spec in INPUT_SPECS if spec.name != SEEN.name)
RECORDED_IN = {spec.recorded_in for spec in INPUT_SPECS if spec.recorded_in}


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e.x",
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


def _run(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "training.clean_tlog_freeze", *arguments],
                          cwd=TOOLS, capture_output=True, text=True, timeout=300)


def _output(result: subprocess.CompletedProcess) -> str:
    return result.stdout + result.stderr


def _place(root: Path, spec) -> None:
    """Put ``spec``'s input in ``root``; two inputs may share a file, so never overwrite one."""
    target = root / spec.path
    if spec.sha256 is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / spec.path, target)
    elif target.exists():
        return
    elif spec.directory:
        target.mkdir(parents=True, exist_ok=True)
        (target / "placeholder.json").write_text("{}\n", encoding="utf-8")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("placeholder\n", encoding="utf-8")


def _build(root: Path, *, with_seen_ayat: bool) -> Path:
    _git(root, "init", "-q")
    for spec in INPUT_SPECS:
        if spec.name != SEEN.name:
            _place(root, spec)
    for path in RECORDED_IN:      # the sealed manifest's digest is recorded here
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / path, root / path)
    if with_seen_ayat:
        (root / SEEN.path).parent.mkdir(parents=True, exist_ok=True)
        (root / SEEN.path).write_text(
            '{"label_set_manifest_sha256": "' + "0" * 64 + '", "ayat": []}\n', encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "inputs")
    return root


@pytest.fixture(scope="module")
def checkout(tmp_path_factory) -> Path:
    """Every input of the real table committed except the seen-ayat list."""
    return _build(tmp_path_factory.mktemp("checkout"), with_seen_ayat=False)


@pytest.fixture(scope="module")
def complete_checkout(tmp_path_factory) -> Path:
    """Every input of the real table committed."""
    return _build(tmp_path_factory.mktemp("complete"), with_seen_ayat=True)


@pytest.fixture(scope="module")
def empty_checkout(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("empty")
    _git(root, "init", "-q")
    return root


# --- readiness --------------------------------------------------------------------------------


def test_readiness_on_a_checkout_without_the_seen_ayat_list_refuses_and_names_it(checkout):
    result = _run("--check", "--repo", str(checkout))

    assert result.returncode != 0
    assert SEEN.name in _output(result)


def test_readiness_names_only_the_inputs_that_are_not_ready(checkout):
    output = _output(_run("--check", "--repo", str(checkout)))

    for name in OTHERS:
        assert name not in output, name


def test_readiness_on_an_empty_checkout_names_every_input(empty_checkout):
    result = _run("--check", "--repo", str(empty_checkout))

    assert result.returncode != 0
    for spec in INPUT_SPECS:
        assert spec.name in _output(result), spec.name


def test_readiness_on_a_complete_checkout_exits_zero(complete_checkout):
    result = _run("--check", "--repo", str(complete_checkout))

    assert (result.returncode, result.stderr) == (0, "")
    assert "ready" in result.stdout
    assert SEEN.name not in result.stdout


# --- refusal on the write path ---------------------------------------------------------------


def test_the_write_path_without_an_input_exits_non_zero_names_it_and_writes_nothing(
        empty_checkout, tmp_path):
    out_dir = tmp_path / "docs"

    result = _run("--repo", str(empty_checkout), "--out-dir", str(out_dir),
                  "--frozen-on", "2026-12-24", "--attest-no-arm-decoded",
                  "--attest-confirm-1-sealed")

    assert result.returncode != 0
    assert SEEN.name in _output(result)
    assert not out_dir.exists() or not any(out_dir.iterdir())


def test_a_command_line_argparse_refuses_exits_2():
    result = _run("--check")

    assert result.returncode == 2
    assert "--repo" in result.stderr
