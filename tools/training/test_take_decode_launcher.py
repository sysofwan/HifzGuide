"""Smoke tests for scripts/issue-409-take-decode.sh against a stubbed local SSH box (#409), locked.

The launcher runs the base then h448 take decode (``training.take_decode``) on cuda-dev from a
clean, pinned checkout. These tests run the real script with ``ssh``, ``flock``, ``setsid``,
``timeout``, ``conda`` and ``python`` replaced by shims, so the "box" is a local directory and no
model, GPU or network is touched.

Contract these tests pin (``scripts/issue-409-take-decode.sh launch | check | fetch DIR``)
----------------------------------------------------------------------------------------
* Environment: ``HOST``, ``ISSUE_ROOT`` (the box's scratch root), ``REPO_DIR`` (the local
  checkout), ``AUDIO_DIR`` (the local copy of the owner's WAVs and its ``SHA256SUMS``), ``CONDA``
  and ``ENV_NAME``. The box holds the staged clone at ``$ISSUE_ROOT/repo`` and the audio at
  ``$ISSUE_ROOT/audio``; the recordings never go through git.
* ``launch`` refuses, before anything reaches the box, a checkout with uncommitted changes, an
  unset or missing ``AUDIO_DIR``, and audio that fails its own ``SHA256SUMS``.
* A good ``launch`` stages the checkout's exact ``HEAD``, copies the audio, and detaches a runner
  that holds the GPU lock (``/root/scratch/gpu.lock``) and runs ``python -m training.take_decode
  --audio-dir <box audio>`` from the clone's ``tools`` directory.
* ``fetch DIR`` copies both models' manifests and provenance
  (``tools/tadabur/deliberate_takes/decodes/<model>/``) into ``DIR/<model>/`` byte for byte, prints
  each file's SHA-256, and fails naming the model when an output is absent.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[2] / "scripts" / "issue-409-take-decode.sh"
DECODES = "tools/tadabur/deliberate_takes/decodes"
OUTPUTS = ("manifest.json.gz", "provenance.json")

SHIMS = {
    "ssh": 'if [ "${1:-}" = "-n" ]; then shift; fi\nshift\nexec bash -c "$*"\n',
    "flock": 'echo "flock $1" >> "$SHIM_LOG"\nshift\nexec "$@"\n',
    "setsid": 'exec "$@"\n',
    "timeout": 'shift\nexec "$@"\n',
    "conda": "exit 0\n",
    "python": 'echo "python cwd=$PWD argv=$*" >> "$SHIM_LOG"\n',
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t",
         "-c", "commit.gpgsign=false", *args],
        check=True, capture_output=True, text=True).stdout.strip()


class Box:
    """A local checkout, a local audio directory and the stubbed box's scratch root."""

    def __init__(self, tmp_path: Path):
        self.root = tmp_path / "box"
        self.shim_log = tmp_path / "shim.log"
        self.checkout = tmp_path / "checkout"
        self.checkout.mkdir()
        _git(self.checkout, "init", "-q")
        (self.checkout / "tools").mkdir()
        (self.checkout / "tools" / "marker.txt").write_text("tools\n", encoding="utf-8")
        (self.checkout / "tracked.txt").write_text("one\n", encoding="utf-8")
        _git(self.checkout, "add", "tracked.txt", "tools/marker.txt")
        _git(self.checkout, "commit", "-qm", "one")
        self.sha = _git(self.checkout, "rev-parse", "HEAD")
        self.audio = tmp_path / "audio"
        self.audio.mkdir()
        self.wavs = {"site_a_correct_t01.wav": b"RIFF-a", "site_a_drop_t01.wav": b"RIFF-b"}
        for name, data in self.wavs.items():
            (self.audio / name).write_bytes(data)
        self.write_sums()
        bindir = tmp_path / "bin"
        bindir.mkdir()
        for name, body in SHIMS.items():
            (bindir / name).write_text(f"#!/usr/bin/env bash\n{body}", encoding="utf-8")
            (bindir / name).chmod(0o755)
        conda = tmp_path / "conda.sh"
        conda.write_text("", encoding="utf-8")
        self.env = {
            **os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "HOST": "stub",
            "ISSUE_ROOT": str(self.root), "REPO_DIR": str(self.checkout),
            "AUDIO_DIR": str(self.audio), "CONDA": str(conda), "SHIM_LOG": str(self.shim_log),
            "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.bareRepository",
            "GIT_CONFIG_VALUE_0": "explicit"}

    def write_sums(self) -> None:
        (self.audio / "SHA256SUMS").write_text("".join(
            f"{_sha(data)}  {name}\n" for name, data in sorted(self.wavs.items())),
            encoding="utf-8")

    def run(self, *args: str, **env_edits: str) -> subprocess.CompletedProcess:
        env = {**self.env, **env_edits}
        for name in [name for name, value in env_edits.items() if value == ""]:
            del env[name]
        return subprocess.run(["bash", str(LAUNCHER), *args], capture_output=True, text=True,
                              env=env, timeout=60)

    def decode_output(self, model: str, name: str) -> Path:
        return self.root / "repo" / DECODES / model / name

    def wait_for_decode(self) -> str:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if self.shim_log.exists() and "python" in self.shim_log.read_text(encoding="utf-8"):
                return self.shim_log.read_text(encoding="utf-8")
            time.sleep(0.05)
        raise AssertionError("the runner never started the decode")


@pytest.fixture
def box(tmp_path) -> Box:
    assert LAUNCHER.is_file(), f"{LAUNCHER} does not exist yet"
    return Box(tmp_path)


def test_a_checkout_with_uncommitted_changes_is_refused_and_nothing_reaches_the_box(box):
    (box.checkout / "tracked.txt").write_text("edited\n", encoding="utf-8")

    result = box.run("launch")

    assert result.returncode != 0
    assert any(word in result.stderr.lower() for word in ("clean", "uncommitted", "dirty"))
    assert not box.root.exists()


def test_an_unset_audio_dir_is_refused(box):
    result = box.run("launch", AUDIO_DIR="")

    assert result.returncode != 0 and "AUDIO_DIR" in result.stderr
    assert not box.root.exists()


def test_a_missing_audio_dir_is_refused(box):
    result = box.run("launch", AUDIO_DIR=str(box.audio / "nowhere"))

    assert result.returncode != 0 and "AUDIO_DIR" in result.stderr
    assert not box.root.exists()


def test_audio_that_fails_its_sha256sums_is_refused_naming_the_file(box):
    (box.audio / "site_a_drop_t01.wav").write_bytes(b"RIFF-changed")

    result = box.run("launch")

    assert result.returncode != 0 and "site_a_drop_t01.wav" in result.stderr
    assert not box.root.exists()


def test_a_good_launch_stages_head_copies_the_audio_and_runs_the_decode_under_the_gpu_lock(box):
    result = box.run("launch")

    assert result.returncode == 0, result.stderr
    log = box.wait_for_decode()
    assert _git(box.root / "repo", "rev-parse", "HEAD") == box.sha
    for name, data in box.wavs.items():
        assert (box.root / "audio" / name).read_bytes() == data
    assert "flock /root/scratch/gpu.lock" in log
    assert "-m training.take_decode" in log
    assert f"--audio-dir {box.root / 'audio'}" in log
    assert f"cwd={box.root / 'repo' / 'tools'}" in log


def _plant_outputs(box: Box, models=("base", "h448")) -> dict[Path, bytes]:
    planted = {}
    for model in models:
        for name in OUTPUTS:
            path = box.decode_output(model, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            planted[path] = f"{model} {name}".encode()
            path.write_bytes(planted[path])
    return planted


def test_fetch_copies_both_models_outputs_and_prints_their_digests(box, tmp_path):
    planted = _plant_outputs(box)
    destination = tmp_path / "fetched"

    result = box.run("fetch", str(destination))

    assert result.returncode == 0, result.stderr
    for path, data in planted.items():
        model, name = path.parent.name, path.name
        assert (destination / model / name).read_bytes() == data
        assert _sha(data) in result.stdout


def test_fetch_fails_naming_the_model_whose_output_is_absent(box, tmp_path):
    _plant_outputs(box, models=("base",))

    result = box.run("fetch", str(tmp_path / "fetched"))

    assert result.returncode != 0 and "h448" in result.stderr
