"""Smoke tests for scripts/issue-346-arms.sh against a stubbed local SSH transport.

The remote bodies run locally with real git and Python shims for ``flock`` and ``setsid``.
``flock`` holds a real ``fcntl`` lock and inherits its descriptor into the command unless
``--close`` is passed, so the lock-lifetime test sees a detached runner that keeps the
launch lock open.
"""

from __future__ import annotations

import os
import shlex
import shutil
import signal
import subprocess
import time
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[2] / "scripts" / "issue-346-arms.sh"

SSH = """\
#!/usr/bin/env bash
if [ "${1:-}" = "-n" ]; then shift; fi
shift
exec bash -c "$*"
"""

FLOCK = """\
#!/usr/bin/env python3
import fcntl, os, subprocess, sys

args = sys.argv[1:]
close = False
while args and args[0].startswith("-"):
    flag = args.pop(0)
    if flag in ("-o", "--close"):
        close = True
    else:
        sys.exit(f"unexpected flock flag {flag}")
lock, *command = args
fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o644)
fcntl.flock(fd, fcntl.LOCK_EX)
if close:
    rc = subprocess.call(command)
else:
    os.set_inheritable(fd, True)
    rc = subprocess.call(command, pass_fds=(fd,))
sys.exit(rc)
"""

SETSID = """\
#!/usr/bin/env python3
import os, sys

os.setsid()
os.execvp(sys.argv[1], sys.argv[1:])
"""


def _bin_dir(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, body in (("ssh", SSH), ("flock", FLOCK), ("setsid", SETSID)):
        path = bindir / name
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)
    return bindir


def _run(tmp_path, bindir, body, **extra):
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "HOST": "stub",
        "ISSUE_ROOT": str(tmp_path / "root"),
        "ARM": "control",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "safe.bareRepository",
        "GIT_CONFIG_VALUE_0": "explicit",
        **extra,
    }
    return subprocess.run(
        ["bash", "-c", f'set -- timing launch; source {shlex.quote(str(LAUNCHER))}; {body}'],
        capture_output=True, text=True, env=env, timeout=15,
    )


def _runner(path, gate, marker):
    path.write_text(
        "#!/usr/bin/env bash\n"
        f"while [ ! -f '{gate}' ]; do sleep 0.05; done\n"
        f"touch '{marker}'\n"
        "sleep 5\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def test_stage_repo_initializes_a_cold_mirror_from_the_uploaded_bundle(tmp_path):
    bindir = _bin_dir(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    subprocess.run(["git", "init", "-q", str(src)], check=True)
    (src / "a.txt").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(src), "add", "a.txt"], check=True)
    subprocess.run(
        ["git", "-C", str(src), "-c", "user.name=t", "-c", "user.email=t@t",
         "commit", "-qm", "one"], check=True)
    sha = subprocess.check_output(
        ["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()

    result = _run(tmp_path, bindir, "stage_repo", REPO_DIR=str(src), RUN_ID="run1")

    assert result.returncode == 0, result.stderr
    arm_root = tmp_path / "root" / "control"
    repo = arm_root / "runs" / "run1" / "repo"
    assert subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() == sha
    assert (arm_root / "mirror.git").is_dir()
    assert not (arm_root / "runs" / "run1" / "repo.bundle").exists()


def test_a_detached_runner_does_not_hold_the_launch_lock(tmp_path):
    bindir = _bin_dir(tmp_path)
    arm_root = tmp_path / "root" / "control"
    run1 = arm_root / "runs" / "run1"
    run1.mkdir(parents=True)
    marker1 = run1 / "marker"
    _runner(run1 / "run-timing.sh", run1 / "timing.gate", marker1)

    first = _run(tmp_path, bindir, "start_job", RUN_ID="run1")
    assert first.returncode == 0, first.stderr
    deadline = time.monotonic() + 5
    while not marker1.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert marker1.exists()
    pid = int((run1 / "logs" / "timing.pid").read_text(encoding="utf-8").strip())
    try:
        run2 = arm_root / "runs" / "run2"
        run2.mkdir(parents=True)
        _runner(run2 / "run-timing.sh", run2 / "timing.gate", run2 / "marker")
        started = time.monotonic()
        second = _run(tmp_path, bindir, "start_job", RUN_ID="run2")
        elapsed = time.monotonic() - started

        assert second.returncode != 0
        assert "still alive" in second.stderr
        assert elapsed < 2, "the second launch waited for the first runner to release the lock"
    finally:
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        shutil.rmtree(run1, ignore_errors=True)


def test_a_failed_record_write_kills_the_runner_and_fails(tmp_path):
    bindir = _bin_dir(tmp_path)
    arm_root = tmp_path / "root" / "control"
    run1 = arm_root / "runs" / "run1"
    run1.mkdir(parents=True)
    marker = run1 / "marker"
    _runner(run1 / "run-timing.sh", run1 / "timing.gate", marker)
    jobs = arm_root / "jobs"
    jobs.mkdir(parents=True)
    (jobs / "timing.record.run1.tmp").mkdir()

    result = _run(tmp_path, bindir, "start_job", RUN_ID="run1")

    assert result.returncode != 0
    assert "could not write" in result.stderr
    assert not (jobs / "timing.record").exists()
    assert not (run1 / "timing.gate").exists()
    assert not marker.exists()
    pid = int((run1 / "logs" / "timing.pid").read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        raise AssertionError(f"runner {pid} survived the failed record publication")
