"""The driver's command line and its cuda-dev launcher (#342 labeller-run, PR b).

Committed before the code and **locked**: later turns may add tests but never weaken or rewrite
these. ``tlog_label_run.build_parser()`` has two subcommands:

* ``gate``: the 500-clip fresh.look gate (``--look``: the look manifest, read through
  :func:`training.confidence_dial_fresh.read_look_rows`, which refuses a confirm path unread);
* ``run``: the labelling run, with ``--rows`` (the walk prefix N), ``--unsure-margin`` and
  ``--max-sukun-frames`` **required with no default** -- the owner approves all three after the gate.

``scripts/issue-342-labels.sh`` stages the branch on cuda-dev and runs both detached, behind
``flock /root/scratch/gpu.lock`` (brief: "launched detached on cuda-dev behind flock"), like
``scripts/issue-338-dial.sh``; it never names a sealed confirm slice.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from training import tlog_label_run as run

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts" / "issue-342-labels.sh"


def _subparser(name):
    parser = run.build_parser()
    action = next(a for a in parser._actions if a.choices and name in a.choices)
    return action.choices[name]


def test_the_driver_has_a_gate_and_a_run_command():
    parser = run.build_parser()
    choices = next(a.choices for a in parser._actions if a.choices)

    assert set(choices) == {"gate", "run"}


@pytest.mark.parametrize("dest", ["rows", "unsure_margin", "max_sukun_frames"])
def test_the_run_command_requires_the_prefix_the_threshold_and_the_cap_with_no_default(dest):
    action = next(a for a in _subparser("run")._actions if a.dest == dest)

    assert action.required is True and action.default is None


def test_the_gate_command_takes_the_look_manifest():
    assert any(a.dest == "look" for a in _subparser("gate")._actions)


def test_a_run_without_a_prefix_is_refused_by_the_parser():
    with pytest.raises(SystemExit):
        run.build_parser().parse_args(["run", "--unsure-margin", "1.0", "--max-sukun-frames", "2"])


def test_the_launcher_exists_is_executable_and_is_valid_bash():
    assert LAUNCHER.is_file() and os.access(LAUNCHER, os.X_OK)

    result = subprocess.run(["bash", "-n", str(LAUNCHER)], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr


def test_the_launcher_holds_the_gpu_lock_runs_detached_and_drives_this_module():
    text = LAUNCHER.read_text(encoding="utf-8")

    assert "flock /root/scratch/gpu.lock" in text
    assert "setsid" in text
    assert "training.tlog_label_run" in text
    assert "gate" in text and "run" in text


def test_the_launcher_never_names_a_sealed_confirm_slice():
    text = LAUNCHER.read_text(encoding="utf-8").lower()

    assert "confirm" not in text
