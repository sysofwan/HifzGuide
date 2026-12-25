"""Regressions for the self-check r1 and reviewer r1 findings on the take decode producer and launcher (#409).

Covers the manifest item's site window fields (S1.1), the WAV digest re-checked on the bytes
actually decoded (S1.2), h448's checkpoint digest checked against its pin (S1.3), take-log row
schema validation before any model loads (S1.4), the launcher's fetch verifying each file's
digest against the box (S1.5), immutable run directories (R1.1), the signed site-list check
(R1.2), preflight reusing the collector/reader validation (R1.3), runner environment gating
(R1.4), and atomic fetch publication (R1.5).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from tadabur import deliberate_takes, take_references
from training import freeze_calc, freeze_inputs, take_decode, truth_baseline
from training import freeze_fixtures as fixtures
from training.decoding import DecodeFingerprint

REPO = Path(__file__).resolve().parents[2]
SPECS = {spec.name: spec.path for spec in freeze_inputs.INPUT_SPECS}
DELIBERATE = REPO / "tools" / "tadabur" / "deliberate_takes"
LAUNCHER = REPO / "scripts" / "issue-409-take-decode.sh"
DECODES = "tools/tadabur/deliberate_takes/decodes"
OUTPUTS = ("manifest.json.gz", "provenance.json")
REFERENCE = "كَتَبَ"
SITES = ["mid_word:1:1:0", "mid_word:1:2:0"]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wav(samples: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.full(samples, 0.1, dtype=np.float32), 16000, format="WAV",
             subtype="PCM_16")
    return buffer.getvalue()


class _Decoder:
    def __init__(self, model_ref: str, revision: str | None = None):
        self.model_ref = model_ref
        self.seen: list[int] = []
        commit = fixtures.BASE_MODEL_REVISION if revision is None else revision
        self.model = SimpleNamespace(
            config=SimpleNamespace(_commit_hash=commit))

    def app_checks(self, samples) -> list[dict]:
        self.seen.append(len(samples))
        return [{"flush": True, "hop": REFERENCE, "overlap": ""}]

    def fingerprint(self, mode: str) -> DecodeFingerprint:
        return DecodeFingerprint(self.model_ref, mode, "bf16", 1, "cuda", True)


class World:
    def __init__(self, root: Path):
        self.repo = root / "repo"
        self.audio = root / "audio"
        self.audio.mkdir(parents=True)
        directory = self.repo / Path(SPECS["deliberate_sites"]).parent
        directory.mkdir(parents=True)
        self.sites = [
            {"site_id": site_id, "stratum": "mid_word", "surah": 1, "ayah": number,
             "c1_index": 0, "word_index": number - 1, "window_start": number - 1,
             "window_end": number, "words": [REFERENCE], "site_word": REFERENCE,
             "site_index": 0, "position": number - 1, "first_intent": "correct"}
            for number, site_id in enumerate(SITES, start=1)]
        self.references = [
            {"site_id": site_id, "reference": REFERENCE, "word_offsets": [0],
             "reference_index": 0, "prescribed": "fatha", "rule": "plain"}
            for site_id in SITES]
        self.takes = []
        for offset, site_id in enumerate(SITES):
            for intent in ("correct", "drop"):
                samples = 1600 + 160 * (offset * 2 + (intent == "drop"))
                data = _wav(samples)
                name = deliberate_takes.take_filename(site_id, intent, 1)
                (self.audio / name).write_bytes(data)
                self.takes.append({
                    "site_id": site_id, "intent": intent, "order": 1, "take_n": 1,
                    "device": "mac", "sha256": _sha(data), "duration": samples / 16000,
                    "kept": True, "audio_filename": name,
                    "recorded_at": "2026-12-25T09:00:00+00:00"})
        self._write()

    def _write(self) -> None:
        for name, rows in (("deliberate_sites", self.sites),
                           ("deliberate_take_log", self.takes),
                           ("deliberate_take_references", self.references)):
            (self.repo / SPECS[name]).write_text(
                "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                        for row in rows), encoding="utf-8")

    def save_takes(self) -> None:
        (self.repo / SPECS["deliberate_take_log"]).write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                    for row in self.takes), encoding="utf-8")

    def save_sites(self) -> None:
        (self.repo / SPECS["deliberate_sites"]).write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                    for row in self.sites), encoding="utf-8")

    def decoder(self, model: str, revision: str | None = None) -> _Decoder:
        return _Decoder(truth_baseline.DEFAULT_MODELS[model], revision)

    def path(self, name: str) -> Path:
        return self.repo / SPECS[name]

    def manifest(self, model: str) -> dict:
        return json.loads(gzip.decompress(
            self.path(f"deliberate_decodes_{model}").read_bytes()))

    def written(self) -> list[Path]:
        return [self.path(f"{kind}_{model}") for model in ("base", "h448")
                for kind in ("deliberate_decodes", "deliberate_decodes_provenance")
                if self.path(f"{kind}_{model}").exists()]


@pytest.fixture
def world(tmp_path) -> World:
    return World(tmp_path)


@pytest.fixture
def h448(tmp_path, monkeypatch) -> str:
    checkpoint = tmp_path / "h448.pt"
    checkpoint.write_bytes(b"synthetic h448 weights")
    monkeypatch.setitem(truth_baseline.DEFAULT_MODELS, "h448", str(checkpoint))
    monkeypatch.setitem(freeze_calc._SIGNED, "pins.h448_sha256", _sha(checkpoint.read_bytes()))
    return str(checkpoint)


# --- S1.1: the manifest item carries the site's ayah and window -------------------------------


def test_items_carry_the_sites_ayah_and_window(world):
    take_decode.decode_takes("base", world.decoder("base"), repo=world.repo,
                             audio_dir=world.audio)
    items = world.manifest("base")["items"]
    by_site = {row["site_id"]: row for row in world.sites}

    assert len(items) == 4
    for item in items:
        site = by_site[item["site_id"]]
        for field in ("surah", "ayah", "window_start", "window_end"):
            assert item[field] == site[field], (item["key"], field)


def test_a_kept_take_for_an_unlisted_site_is_refused(world):
    extra = {**world.takes[0], "site_id": "mid_word:1:9:0"}
    world.takes.append(extra)
    world.save_takes()
    decoder = world.decoder("base")

    with pytest.raises(ValueError, match="mid_word:1:9:0"):
        take_decode.decode_takes("base", decoder, repo=world.repo, audio_dir=world.audio)

    assert decoder.seen == [] and world.written() == []


def test_a_site_listed_twice_is_refused(world):
    world.sites.append(dict(world.sites[0]))
    world.save_sites()
    decoder = world.decoder("base")

    with pytest.raises(ValueError, match=SITES[0]):
        take_decode.decode_takes("base", decoder, repo=world.repo, audio_dir=world.audio)

    assert decoder.seen == [] and world.written() == []


# --- S1.2: the decoded bytes are re-hashed and recorded ---------------------------------------


def test_a_wav_changed_after_the_digest_check_is_refused(world, monkeypatch):
    monkeypatch.setattr(take_decode, "_check_audio", lambda *args, **kwargs: None)
    victim = sorted(deliberate_takes.kept_rows(world.takes),
                    key=take_decode._key)[0]["audio_filename"]
    (world.audio / victim).write_bytes(_wav(3200))
    decoder = world.decoder("base")

    with pytest.raises(ValueError, match=victim):
        take_decode.decode_takes("base", decoder, repo=world.repo, audio_dir=world.audio)

    assert decoder.seen == [] and world.written() == []


# --- S1.3: h448's checkpoint digest must match the pin ----------------------------------------


def test_an_h448_checkpoint_that_is_not_the_pin_writes_nothing(world, h448):
    Path(h448).write_bytes(b"drifted h448 weights")
    decoder = world.decoder("h448")

    with pytest.raises(ValueError, match="checkpoint_sha256"):
        take_decode.decode_takes("h448", decoder, repo=world.repo, audio_dir=world.audio)

    assert decoder.seen == [] and world.written() == []


# --- S1.4: the take log is schema-validated before any model loads ----------------------------


def test_a_malformed_kept_take_row_is_refused_before_any_model_loads(world, monkeypatch):
    world.takes[0]["audio_filename"] = "../escape.wav"
    world.save_takes()
    monkeypatch.setattr(take_decode, "load_decoder",
                        lambda *args, **kwargs: pytest.fail("a model was loaded"))

    with pytest.raises(ValueError, match="audio_filename"):
        take_decode.main(["--repo", str(world.repo), "--audio-dir", str(world.audio)])

    assert world.written() == []


# --- S1.5: fetch compares each file's local digest with the box's -----------------------------


SSH_SHIM = """\
#!/usr/bin/env bash
if [ "${1:-}" = "-n" ]; then shift; fi
shift
case "$*" in
  cat\\ *)
    bash -c "$*" | head -c 4 ;;
  *)
    exec bash -c "$*" ;;
esac
"""


def test_fetch_refuses_a_tampered_transfer_naming_the_model_and_file(tmp_path):
    root = tmp_path / "box"
    for model in ("base", "h448"):
        for name in OUTPUTS:
            path = root / "repo" / DECODES / model / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"{model} {name}".encode())
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ssh = bindir / "ssh"
    ssh.write_text(SSH_SHIM, encoding="utf-8")
    ssh.chmod(0o755)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "HOST": "stub",
           "ISSUE_ROOT": str(root)}

    result = subprocess.run(
        ["bash", str(LAUNCHER), "fetch", str(tmp_path / "fetched")],
        capture_output=True, text=True, env=env, timeout=60)

    assert result.returncode != 0
    assert "base" in result.stderr and "manifest.json.gz" in result.stderr


# --- R1.2: the builder CLI accepts only the signed site list ----------------------------------

def test_the_builder_cli_refuses_a_site_list_missing_a_site(tmp_path):
    rows = [json.loads(line) for line in
            (DELIBERATE / "sites.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    path = tmp_path / "truncated.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows[:-1]),
                    encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with pytest.raises(ValueError, match="sha256"):
        take_references.main(["--sites", str(path), "--out-dir", str(out_dir)])

    assert list(out_dir.iterdir()) == []


def test_the_builder_cli_refuses_a_same_count_site_substitution(tmp_path):
    rows = [json.loads(line) for line in
            (DELIBERATE / "sites.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rows[0]["site_id"] = "mid_word:1:1:0"
    path = tmp_path / "substituted.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with pytest.raises(ValueError, match="sha256"):
        take_references.main(["--sites", str(path), "--out-dir", str(out_dir)])

    assert list(out_dir.iterdir()) == []


# --- R1.3: preflight reuses the collector and reader validation -------------------------------

def test_a_duplicated_kept_row_is_refused_before_any_model_loads(world, monkeypatch):
    world.takes.append(dict(world.takes[0]))
    world.save_takes()
    monkeypatch.setattr(take_decode, "load_decoder",
                        lambda *args, **kwargs: pytest.fail("a model was loaded"))

    with pytest.raises(ValueError, match=world.takes[0]["site_id"]):
        take_decode.main(["--repo", str(world.repo), "--audio-dir", str(world.audio)])

    assert world.written() == []


def test_a_missing_take_reference_is_refused_before_any_model_loads(world, monkeypatch):
    missing = SITES[1]
    world.references = [row for row in world.references if row["site_id"] != missing]
    (world.repo / SPECS["deliberate_take_references"]).write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in world.references),
        encoding="utf-8")
    monkeypatch.setattr(take_decode, "load_decoder",
                        lambda *args, **kwargs: pytest.fail("a model was loaded"))

    with pytest.raises(ValueError, match=missing):
        take_decode.main(["--repo", str(world.repo), "--audio-dir", str(world.audio)])

    assert world.written() == []


# --- launcher regressions: R1.1, R1.4, R1.5 --------------------------------------------------


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t",
         "-c", "commit.gpgsign=false", *args],
        check=True, capture_output=True, text=True).stdout.strip()


def _wait(predicate, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("condition was not reached")


DEFAULT_PYTHON_SHIM = 'echo "python cwd=$PWD argv=$*" >> "$SHIM_LOG"\n'
DEFAULT_CONDA_SHIM = "exit 0\n"


class LauncherBox:
    def __init__(self, tmp_path: Path, *, conda_body: str = DEFAULT_CONDA_SHIM,
                 python_body: str = DEFAULT_PYTHON_SHIM):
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
        (self.audio / "SHA256SUMS").write_text("".join(
            f"{_sha(data)}  {name}\n" for name, data in sorted(self.wavs.items())),
            encoding="utf-8")
        bindir = tmp_path / "bin"
        bindir.mkdir()
        shims = {
            "ssh": ('if [ "${1:-}" = "-n" ]; then shift; fi\n'
                    'shift\n'
                    'if [ -n "${SHIM_PAUSE_MATCH:-}" ] && [[ "$*" == *"$SHIM_PAUSE_MATCH"* ]]; then\n'
                    '  touch "$SHIM_PAUSE_MARKER"\n'
                    '  while [ ! -f "$SHIM_PAUSE_RELEASE" ]; do sleep 0.05; done\n'
                    'fi\n'
                    'exec bash -c "$*"\n'),
            "flock": 'echo "flock $1" >> "$SHIM_LOG"\nshift\nexec "$@"\n',
            "setsid": 'exec "$@"\n',
            "timeout": 'shift\nexec "$@"\n',
            "conda": conda_body,
            "python": python_body,
        }
        for name, body in shims.items():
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

    def run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(LAUNCHER), *args], capture_output=True, text=True,
                              env=self.env, timeout=60)

    def plant_outputs(self) -> dict[Path, bytes]:
        planted = {}
        for model in ("base", "h448"):
            for name in OUTPUTS:
                path = self.root / "repo" / DECODES / model / name
                path.parent.mkdir(parents=True, exist_ok=True)
                planted[path] = f"{model} {name}".encode()
                path.write_bytes(planted[path])
        return planted


def test_a_second_launch_during_staging_is_refused_and_leaves_the_first_intact(tmp_path):
    marker, release = tmp_path / "stage-started", tmp_path / "stage-release"
    box = LauncherBox(tmp_path)
    box.env.update(SHIM_PAUSE_MATCH="git clone", SHIM_PAUSE_MARKER=str(marker),
                   SHIM_PAUSE_RELEASE=str(release))
    first = subprocess.Popen(["bash", str(LAUNCHER), "launch"], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=box.env)
    _wait(marker.exists)

    second = box.run("launch")

    assert second.returncode != 0 and "ISSUE_ROOT" in second.stderr
    release.write_bytes(b"")
    _, err = first.communicate(timeout=30)
    assert first.returncode == 0, err
    _wait(lambda: (box.root / "logs" / "decode.done").exists())
    assert _git(box.root / "repo", "rev-parse", "HEAD") == box.sha
    for name, data in box.wavs.items():
        assert (box.root / "audio" / name).read_bytes() == data


def test_a_second_launch_while_one_is_active_is_refused_and_preserves_the_first_run(tmp_path):
    marker, stop = tmp_path / "started", tmp_path / "stop"
    python = ('echo "python cwd=$PWD argv=$*" >> "$SHIM_LOG"\n'
              f'touch "{marker}"\n'
              f'while [ ! -f "{stop}" ]; do sleep 0.05; done\n')
    box = LauncherBox(tmp_path, python_body=python)

    assert box.run("launch").returncode == 0
    _wait(marker.exists)
    planted = box.plant_outputs()

    second = box.run("launch")

    assert second.returncode != 0 and "ISSUE_ROOT" in second.stderr
    for path, data in planted.items():
        assert path.read_bytes() == data
    for name, data in box.wavs.items():
        assert (box.root / "audio" / name).read_bytes() == data
    stop.write_bytes(b"")
    _wait(lambda: (box.root / "logs" / "decode.done").exists())


def test_a_second_launch_after_success_is_refused_and_keeps_the_first_run_fetchable(tmp_path):
    box = LauncherBox(tmp_path)

    assert box.run("launch").returncode == 0
    _wait(lambda: (box.root / "logs" / "decode.done").exists())
    planted = box.plant_outputs()

    second = box.run("launch")

    assert second.returncode != 0 and "ISSUE_ROOT" in second.stderr
    for path, data in planted.items():
        assert path.read_bytes() == data
    for name, data in box.wavs.items():
        assert (box.root / "audio" / name).read_bytes() == data
    assert _git(box.root / "repo", "rev-parse", "HEAD") == box.sha

    destination = tmp_path / "fetched"
    fetched = box.run("fetch", str(destination))

    assert fetched.returncode == 0, fetched.stderr
    for model in ("base", "h448"):
        for name in OUTPUTS:
            assert (destination / model / name).read_bytes() == planted[
                box.root / "repo" / DECODES / model / name]


def test_a_failed_environment_setup_never_runs_python_and_records_a_nonzero_exit(tmp_path):
    box = LauncherBox(tmp_path, conda_body="exit 1\n")

    assert box.run("launch").returncode == 0
    _wait(lambda: (box.root / "logs" / "decode.done").exists())

    assert (box.root / "logs" / "decode.exit").read_text(encoding="utf-8").strip() != "0"
    assert not box.shim_log.exists() or "python" not in box.shim_log.read_text(encoding="utf-8")
    for model in ("base", "h448"):
        assert not (box.root / "repo" / DECODES / model / "manifest.json.gz").exists()


def test_fetch_refuses_a_populated_destination_and_preserves_it(tmp_path):
    root = tmp_path / "box"
    for model in ("base", "h448"):
        for name in OUTPUTS:
            path = root / "repo" / DECODES / model / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"{model} {name}".encode())
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ssh = bindir / "ssh"
    ssh.write_text(SSH_SHIM, encoding="utf-8")
    ssh.chmod(0o755)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "HOST": "stub",
           "ISSUE_ROOT": str(root)}
    destination = tmp_path / "fetched"
    existing = {}
    for model in ("base", "h448"):
        for name in OUTPUTS:
            path = destination / model / name
            path.parent.mkdir(parents=True, exist_ok=True)
            existing[path] = f"verified {model} {name}".encode()
            path.write_bytes(existing[path])

    result = subprocess.run(
        ["bash", str(LAUNCHER), "fetch", str(destination)],
        capture_output=True, text=True, env=env, timeout=60)

    assert result.returncode != 0
    for path, data in existing.items():
        assert path.read_bytes() == data
    assert not list(tmp_path.glob("fetched.staging.*"))


SSH_THIRD_SHIM = """\
#!/usr/bin/env bash
if [ "${1:-}" = "-n" ]; then shift; fi
shift
case "$*" in
  cat*h448/manifest.json.gz*)
    bash -c "$*" | head -c 4 ;;
  *)
    exec bash -c "$*" ;;
esac
"""


def test_a_fetch_that_fails_on_the_third_file_publishes_nothing(tmp_path):
    root = tmp_path / "box"
    for model in ("base", "h448"):
        for name in OUTPUTS:
            path = root / "repo" / DECODES / model / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"{model} {name}".encode())
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ssh = bindir / "ssh"
    ssh.write_text(SSH_THIRD_SHIM, encoding="utf-8")
    ssh.chmod(0o755)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "HOST": "stub",
           "ISSUE_ROOT": str(root)}
    destination = tmp_path / "fetched"

    result = subprocess.run(
        ["bash", str(LAUNCHER), "fetch", str(destination)],
        capture_output=True, text=True, env=env, timeout=60)

    assert result.returncode != 0
    assert "h448" in result.stderr and "manifest.json.gz" in result.stderr
    for model in ("base", "h448"):
        for name in OUTPUTS:
            assert not (destination / model / name).exists()
    assert not list(tmp_path.glob("fetched.staging.*"))
