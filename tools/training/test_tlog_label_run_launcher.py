"""The cuda-dev launcher's finished-run check, executed against a stubbed SSH transport.

Unlocked. ``scripts/issue-342-labels.sh run check`` must not report success just because the
sub-op summary is clean: the summary is written **before** ``write_label_set``, so a runner that
exited nonzero (for example publication raised) has no published label set. The runner's
recorded exit status in ``logs/run.exit`` is authoritative; the mapping-loss exit 2 remains.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[2] / "scripts" / "issue-342-labels.sh"

STUB_SSH = """\
#!/usr/bin/env bash
set -euo pipefail
command=${!#}
case "$command" in
  "test -f "*|"tail -n 3 "*) exit 0 ;;
  *run.done*) cat "$STUB_DIR/done" ;;
  *run.exit*) cat "$STUB_DIR/exit" ;;
  *subops.json*) cat "$STUB_DIR/subops.json" ;;
  *) echo "unexpected stub command: $command" >&2; exit 1 ;;
esac
"""


def _summary(mapping_loss):
    return {
        "ops": 2, "no_window_spike": mapping_loss,
        "by_kind": {"sub_haraka": {"ops": 2, "no_window_spike": mapping_loss}},
        "by_cause": {"blank": 0, "third_class": 0, "uncovered": mapping_loss, "neighbour": 0},
        "mapping_loss": mapping_loss,
    }


def _check(tmp_path, runner_exit, mapping_loss=0):
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "ssh").write_text(STUB_SSH, encoding="utf-8")
    (stub / "ssh").chmod(0o755)
    (stub / "done").write_text(
        f"labels run done 2026-12-08T00:00:00Z exit {runner_exit}\n", encoding="utf-8")
    if runner_exit is not None:
        (stub / "exit").write_text(f"{runner_exit}\n", encoding="utf-8")
    (stub / "subops.json").write_text(json.dumps(_summary(mapping_loss)), encoding="utf-8")

    root = tmp_path / "root"
    (root / "logs").mkdir(parents=True)
    return subprocess.run(
        ["bash", str(LAUNCHER), "run", "check"],
        capture_output=True, text=True,
        env={**os.environ, "PATH": f"{stub}:{os.environ['PATH']}", "HOST": "stub-host",
             "ISSUE_ROOT": str(root), "STUB_DIR": str(stub)},
    )


def test_a_failed_publication_stays_a_failure_however_clean_the_diagnostics(tmp_path):
    result = _check(tmp_path, runner_exit=1, mapping_loss=0)

    assert result.returncode == 1
    assert "FAIL: the runner exited 1; the label set was not published" in result.stderr
    assert "sub ops: uncovered=0 neighbour=0" in result.stdout


def test_a_clean_publication_with_no_mapping_loss_passes(tmp_path):
    result = _check(tmp_path, runner_exit=0)

    assert result.returncode == 0
    assert "FAIL" not in result.stderr + result.stdout


def test_mapping_loss_keeps_its_exit_two(tmp_path):
    result = _check(tmp_path, runner_exit=2, mapping_loss=1)

    assert result.returncode == 2
    assert "FAIL: mapping loss 1" in result.stderr


def test_a_finished_run_without_a_recorded_exit_status_fails(tmp_path):
    result = _check(tmp_path, runner_exit=None, mapping_loss=0)

    assert result.returncode == 1
    assert "logs/run.exit is missing" in result.stderr
