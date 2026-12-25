"""Regressions for the self-check r1 findings on the take decode producer and launcher (#409).

Covers the manifest item's site window fields (S1.1), the WAV digest re-checked on the bytes
actually decoded (S1.2), h448's checkpoint digest checked against its pin (S1.3), take-log row
schema validation before any model loads (S1.4), and the launcher's fetch verifying each file's
digest against the box (S1.5).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from tadabur import deliberate_takes
from training import freeze_calc, freeze_inputs, take_decode, truth_baseline
from training import freeze_fixtures as fixtures
from training.decoding import DecodeFingerprint

REPO = Path(__file__).resolve().parents[2]
SPECS = {spec.name: spec.path for spec in freeze_inputs.INPUT_SPECS}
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
             "c1_index": 0, "word_index": 0, "window_start": number - 1,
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
