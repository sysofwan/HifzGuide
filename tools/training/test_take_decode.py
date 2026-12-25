"""Acceptance tests for the base/h448 take decode tool (#409), committed before the code, locked.

``training.take_decode`` is the one producer of the deliberate-takes decode manifests (baselines
now, arms later in #410). It decodes the owner's kept takes with a fake decoder here, on synthetic
WAVs, and writes what ``freeze_calc.read_take_decodes`` reads.

Contract these tests pin
------------------------
* ``decode_takes(model, decoder, *, repo, audio_dir)`` (``model`` is ``"base"`` or ``"h448"``)
  reads ``sites.jsonl``, ``takes.jsonl`` and ``references.jsonl`` under ``repo`` at the paths of
  ``training.freeze_inputs.INPUT_SPECS`` and writes that model's manifest
  (``deliberate_decodes_<model>``) and provenance (``deliberate_decodes_provenance_<model>``)
  under ``repo`` at the paths the specs name. The manifest is the confidence-dial layout with the
  reader's ``frame`` (``source``, ``takes``, ``take_log_sha256``, ``site_list_sha256``,
  ``references_sha256``) and one item per **kept** take: ``key``, ``site_id``, ``intent``,
  ``take_n``, ``audio_filename``, ``wav_sha256`` (the take log's ``sha256``), ``audio_samples``
  and ``checks`` from ``decoder.app_checks`` over the **whole** WAV, untrimmed. Each WAV's bytes
  are checked against the take log's ``sha256`` before anything is decoded; a missing or changed
  WAV, a base decoder that did not resolve to the pinned revision, and an existing manifest or
  provenance are refused with an exception naming the file or take, and nothing is written.
  The manifest bytes are deterministic. The provenance is ``kind`` ``eval``, names the model's
  identity as a parent and binds the manifest's digest in ``label_files``.
* ``load_decoder(model_ref, *, device="cuda", weights_dtype="bf16", batch_size=1,
  revision=None)`` is ``Decoder.load(..., evaluation_set="deliberate_takes")`` and nothing else
  decides the guard: an arm checkpoint is refused before the freeze, before any weight loads.
* ``main(argv)`` takes ``--repo``, ``--audio-dir`` and repeatable ``--model`` (default: base then
  h448). Before any model loads it checks every kept WAV against the take log and refuses an
  existing output, so a bad audio directory or a second run never costs a model load.
* ``.gitignore`` admits all six input paths and keeps the owner's WAVs out of git.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tadabur import deliberate_takes
from training import decoding as dc
from training import freeze_calc, freeze_guard, freeze_inputs, take_decode, truth_baseline
from training import freeze_fixtures as fixtures
from training.decoding import DecodeFingerprint

REPO = Path(__file__).resolve().parents[2]
SPECS = {spec.name: spec.path for spec in freeze_inputs.INPUT_SPECS}
REFERENCE = "كَتَبَ"
DROPPED = "كتَبَ"            # the carrier is aligned and its haraka is gone
SITES = [f"mid_word:1:{number}:0" for number in range(1, 4)]
FOLLOWS = {"base": {SITES[0], SITES[1]}, "h448": {SITES[0], SITES[2]}}
#: Under the guard a take that is refused names one of these (as ``test_freeze_guard`` pins).
REFUSED = (SystemExit, RuntimeError, ValueError, FileExistsError)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wav(samples: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.full(samples, 0.1, dtype=np.float32), 16000, format="WAV",
             subtype="PCM_16")
    return buffer.getvalue()


class FakeDecoder:
    """A loaded baseline: a recorded text per take, told apart by the take's length in samples."""

    def __init__(self, model_ref: str, texts: dict[int, str], revision: str | None = None):
        self.model_ref = model_ref
        self.texts = texts
        self.seen: list[int] = []
        commit = fixtures.BASE_MODEL_REVISION if revision is None else revision
        self.model = type("Model", (), {"config": type("Config", (), {"_commit_hash": commit})()})()

    def app_checks(self, samples) -> list[dict]:
        self.seen.append(len(samples))
        return [{"flush": True, "hop": self.texts[len(samples)], "overlap": ""}]

    def fingerprint(self, mode: str) -> DecodeFingerprint:
        return DecodeFingerprint(self.model_ref, mode, "bf16", 1, "cuda", True)


@pytest.fixture
def h448(tmp_path, monkeypatch) -> str:
    """A file standing in for h448's checkpoint, whose digest is made the pinned one."""
    checkpoint = tmp_path / "h448.pt"
    checkpoint.write_bytes(b"synthetic h448 weights")
    monkeypatch.setitem(truth_baseline.DEFAULT_MODELS, "h448", str(checkpoint))
    monkeypatch.setitem(freeze_calc._SIGNED, "pins.h448_sha256", _sha(checkpoint.read_bytes()))
    return str(checkpoint)


class World:
    """A repo with three sites, their references and a take log, and the owner's WAVs beside it.

    Site 1's drop take was redone once: its first (not kept) take is on disk and in the log, and
    must never be decoded.
    """

    def __init__(self, root: Path):
        self.repo = root / "repo"
        self.audio = root / "audio"
        self.audio.mkdir(parents=True)
        directory = self.repo / Path(SPECS["deliberate_sites"]).parent
        directory.mkdir(parents=True)
        sites = [{"site_id": site_id, "stratum": "mid_word", "surah": 1, "ayah": number,
                  "c1_index": 0, "word_index": 0, "window_start": 0, "window_end": 1,
                  "words": [REFERENCE], "site_word": REFERENCE, "site_index": 0,
                  "position": number - 1, "first_intent": "correct"}
                 for number, site_id in enumerate(SITES, start=1)]
        references = [{"site_id": site_id, "reference": REFERENCE, "word_offsets": [0],
                       "reference_index": 0, "prescribed": "fatha", "rule": "plain"}
                      for site_id in SITES]
        takes, self.length, self.kept_lengths = [], {}, set()
        for site_id in SITES:
            for order, intent in enumerate(("correct", "drop"), start=1):
                for take_n, kept in ((1, False), (2, True)) if (
                        site_id, intent) == (SITES[0], "drop") else ((1, True),):
                    samples = 1600 + 160 * len(self.length)
                    data = _wav(samples)
                    name = deliberate_takes.take_filename(site_id, intent, take_n)
                    (self.audio / name).write_bytes(data)
                    self.length[(site_id, intent, take_n)] = samples
                    if kept:
                        self.kept_lengths.add(samples)
                    takes.append({"site_id": site_id, "intent": intent, "order": order,
                                  "take_n": take_n, "device": "mac", "sha256": _sha(data),
                                  "duration": samples / 16000, "kept": kept,
                                  "audio_filename": name,
                                  "recorded_at": "2026-12-24T09:00:00+00:00"})
        for name, rows in (("deliberate_sites", sites), ("deliberate_take_log", takes),
                           ("deliberate_take_references", references)):
            (self.repo / SPECS[name]).write_bytes("".join(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
            ).encode("utf-8"))
        self.sites, self.takes, self.references = sites, takes, references

    def decoder(self, model: str, revision: str | None = None) -> FakeDecoder:
        ref = truth_baseline.DEFAULT_MODELS[model]
        texts = {self.length[(site_id, "correct", 1)]: REFERENCE for site_id in SITES}
        for site_id in SITES:
            drop_n = 2 if site_id == SITES[0] else 1
            texts[self.length[(site_id, "drop", drop_n)]] = (
                REFERENCE if site_id in FOLLOWS[model] else DROPPED)
        texts[self.length[(SITES[0], "drop", 1)]] = "هُوَ"   # the redone take: never decoded
        return FakeDecoder(ref, texts, revision)

    def path(self, name: str) -> Path:
        return self.repo / SPECS[name]

    def manifest(self, model: str) -> dict:
        return json.loads(gzip.decompress(self.path(f"deliberate_decodes_{model}").read_bytes()))

    def written(self) -> list[Path]:
        return [self.path(f"{kind}_{model}") for model in ("base", "h448")
                for kind in ("deliberate_decodes", "deliberate_decodes_provenance")
                if self.path(f"{kind}_{model}").exists()]


@pytest.fixture
def world(tmp_path) -> World:
    return World(tmp_path)


def _decode(world: World, model: str, decoder=None):
    decoder = world.decoder(model) if decoder is None else decoder
    take_decode.decode_takes(model, decoder, repo=world.repo, audio_dir=world.audio)
    return decoder


# --- the format the reader reads, end to end -----------------------------------------------------


def test_both_models_round_trip_through_the_reader_into_x1(world, h448):
    items = {}
    for model in ("base", "h448"):
        _decode(world, model)
        items[model] = freeze_calc.read_take_decodes(
            world.manifest(model), model=model, kept_takes=deliberate_takes.kept_rows(world.takes),
            sites=world.sites, references=world.references,
            take_log_sha256=_sha(world.path("deliberate_take_log").read_bytes()),
            references_sha256=_sha(world.path("deliberate_take_references").read_bytes()),
            site_list_sha256=_sha(world.path("deliberate_sites").read_bytes()))

    discordant = freeze_calc.x1_discordant(items["base"], items["h448"], world.references, SITES)

    assert [len(items[model]) for model in items] == [6, 6]
    assert discordant == 2      # site 2 only base followed, site 3 only h448 followed


@pytest.mark.parametrize("model", ["base", "h448"])
def test_the_outputs_are_written_at_the_freeze_input_paths(world, h448, model):
    _decode(world, model)

    assert world.path(f"deliberate_decodes_{model}").is_file()
    assert world.path(f"deliberate_decodes_provenance_{model}").is_file()
    assert world.path(f"deliberate_decodes_{model}").read_bytes()[:2] == b"\x1f\x8b"


def test_only_the_kept_takes_are_decoded_and_listed(world):
    decoder = _decode(world, "base")

    assert sorted(decoder.seen) == sorted(world.kept_lengths)
    assert {item["key"] for item in world.manifest("base")["items"]} == {
        f"{row['site_id']}#{row['intent']}#{row['take_n']}"
        for row in deliberate_takes.kept_rows(world.takes)}


def test_each_item_carries_the_take_logs_digest_and_the_whole_untrimmed_wav(world):
    decoder = _decode(world, "base")
    items = world.manifest("base")["items"]
    by_key = {item["key"]: item for item in items}

    for row in deliberate_takes.kept_rows(world.takes):
        item = by_key[f"{row['site_id']}#{row['intent']}#{row['take_n']}"]
        assert item["wav_sha256"] == row["sha256"]
        assert item["audio_filename"] == row["audio_filename"]
        assert item["audio_samples"] == world.length[(row["site_id"], row["intent"],
                                                      row["take_n"])]
    assert sorted(decoder.seen) == sorted(item["audio_samples"] for item in items)


def test_the_frame_names_the_three_digests_it_was_decoded_against(world):
    _decode(world, "base")
    frame = world.manifest("base")["frame"]

    assert frame == {
        "source": "deliberate_takes", "takes": 6,
        "take_log_sha256": _sha(world.path("deliberate_take_log").read_bytes()),
        "site_list_sha256": _sha(world.path("deliberate_sites").read_bytes()),
        "references_sha256": _sha(world.path("deliberate_take_references").read_bytes())}


def test_the_manifest_bytes_are_deterministic(tmp_path):
    first, second = World(tmp_path / "first"), World(tmp_path / "second")
    for world in (first, second):
        _decode(world, "base")

    assert (first.path("deliberate_decodes_base").read_bytes()
            == second.path("deliberate_decodes_base").read_bytes())
    assert (first.path("deliberate_decodes_provenance_base").read_bytes()
            == second.path("deliberate_decodes_provenance_base").read_bytes())


@pytest.mark.parametrize("model, identity", [
    ("base", fixtures.BASE_MODEL_REVISION), ("h448", None)])
def test_the_provenance_is_an_eval_naming_the_weights_and_binding_the_manifest(
        world, h448, model, identity):
    _decode(world, model)
    provenance = json.loads(world.path(f"deliberate_decodes_provenance_{model}").read_text(
        encoding="utf-8"))
    manifest = world.path(f"deliberate_decodes_{model}")
    expected = identity or _sha(Path(h448).read_bytes())

    assert provenance["kind"] == "eval"
    assert expected in json.dumps(provenance["parents"])
    assert _sha(manifest.read_bytes()) in {entry["sha256"] for entry in provenance["label_files"]}


# --- refusals ------------------------------------------------------------------------------------


def test_a_changed_wav_is_refused_naming_it_before_anything_is_decoded_or_written(world):
    victim = world.takes[2]["audio_filename"]
    (world.audio / victim).write_bytes(_wav(3200))
    decoder = world.decoder("base")

    with pytest.raises(REFUSED, match=victim):
        _decode(world, "base", decoder)

    assert decoder.seen == [] and world.written() == []


def test_a_missing_kept_wav_is_refused_naming_it(world):
    victim = world.takes[3]["audio_filename"]
    (world.audio / victim).unlink()

    with pytest.raises(REFUSED, match=victim):
        _decode(world, "base")

    assert world.written() == []


def test_a_base_decoder_that_resolved_to_another_revision_writes_nothing(world):
    with pytest.raises(REFUSED):
        _decode(world, "base", world.decoder("base", revision="0" * 40))

    assert world.written() == []


@pytest.mark.parametrize("output, other", [
    ("deliberate_decodes_base", "deliberate_decodes_provenance_base"),
    ("deliberate_decodes_provenance_base", "deliberate_decodes_base")])
def test_an_existing_output_is_never_overwritten(world, output, other):
    """Either file alone is enough to refuse, and the refusal names it."""
    _decode(world, "base")
    world.path(other).unlink()
    path = world.path(output)
    before = path.read_bytes()
    second = world.decoder("base")

    with pytest.raises(REFUSED, match=path.name):
        _decode(world, "base", second)

    assert path.read_bytes() == before and second.seen == []


# --- main: nothing loads until the audio and the outputs are right -------------------------------


@pytest.fixture
def no_model_loads(monkeypatch) -> None:
    """Any model load fails the test: the refusal has to come first."""
    monkeypatch.setattr(take_decode, "load_decoder", lambda *args, **kwargs: pytest.fail(
        "a model was loaded"))


def _argv(world: World, *extra: str) -> list[str]:
    return ["--repo", str(world.repo), "--audio-dir", str(world.audio), *extra]


def test_main_checks_every_kept_wav_before_any_model_loads(world, no_model_loads):
    victim = world.takes[2]["audio_filename"]
    (world.audio / victim).write_bytes(_wav(3200))

    with pytest.raises(REFUSED, match=victim):
        take_decode.main(_argv(world))

    assert world.written() == []


def test_main_refuses_an_existing_output_before_any_model_loads(world, no_model_loads):
    world.path("deliberate_decodes_h448").parent.mkdir(parents=True)
    world.path("deliberate_decodes_h448").write_bytes(b"already here")

    with pytest.raises(REFUSED, match="manifest.json.gz"):
        take_decode.main(_argv(world))

    assert world.path("deliberate_decodes_h448").read_bytes() == b"already here"
    assert not world.path("deliberate_decodes_base").exists()


def test_main_decodes_base_then_h448_by_default(world, h448, monkeypatch):
    asked: list[str] = []
    models = {truth_baseline.DEFAULT_MODELS["base"]: "base", h448: "h448"}

    def load(model_ref, **kwargs):
        asked.append(model_ref)
        return world.decoder(models[model_ref])

    monkeypatch.setattr(take_decode, "load_decoder", load)

    assert take_decode.main(_argv(world)) == 0

    assert asked == [truth_baseline.DEFAULT_MODELS["base"], h448]
    assert len(world.written()) == 4


# --- the guard -----------------------------------------------------------------------------------


def test_the_loader_decodes_the_deliberate_takes_evaluation_set(monkeypatch):
    calls = []
    monkeypatch.setattr(dc.Decoder, "load", lambda *args, **kwargs: calls.append(
        (args, kwargs)) or "decoder")

    assert take_decode.load_decoder("some/ref", device="cpu", weights_dtype="fp32") == "decoder"

    (args, kwargs), = calls
    assert args[0] == "some/ref" and kwargs["evaluation_set"] == "deliberate_takes"


def test_an_arm_is_refused_before_the_freeze_and_before_any_weight_loads(tmp_path, monkeypatch):
    import torch

    root = tmp_path / "checkout"
    (root / "docs").mkdir(parents=True)
    (root / "README.md").write_text("repo\n", encoding="utf-8")
    for args in (("init", "-q"), ("add", "README.md"), ("commit", "-qm", "init")):
        subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t",
                        "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)
    monkeypatch.setattr(freeze_guard, "REPO_ROOT", root)
    monkeypatch.setattr(freeze_guard, "FREEZE_DOC", root / "docs" / "clean-tlog-freeze.md")
    monkeypatch.setattr(freeze_guard, "FREEZE_RECORD", root / "docs" / "clean-tlog-freeze.json",
                        raising=False)

    def loaded(*args, **kwargs):
        raise AssertionError("weights were loaded before the guard refused")

    monkeypatch.setattr(dc, "load_student_from_checkpoint", loaded)
    monkeypatch.setattr(dc, "load_hf_model", loaded)
    arm = tmp_path / "arm" / "checkpoint.pt"
    arm.parent.mkdir()
    torch.save({"config": {"arm": "control"}}, arm)

    with pytest.raises(REFUSED, match="clean-tlog-freeze.md"):
        take_decode.load_decoder(str(arm), device="cpu", weights_dtype="fp32")


# --- the gitignore -------------------------------------------------------------------------------


def _ignored(path: str) -> bool:
    return subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", path]).returncode == 0


@pytest.mark.parametrize("name", [
    "deliberate_take_log", "deliberate_take_references", "deliberate_decodes_base",
    "deliberate_decodes_h448", "deliberate_decodes_provenance_base",
    "deliberate_decodes_provenance_h448"])
def test_the_gitignore_admits_every_take_decode_input(name):
    assert not _ignored(SPECS[name]), SPECS[name]


def test_the_owners_wavs_stay_out_of_git():
    assert _ignored("tools/tadabur/deliberate_takes/audio/mid_word_1_1_0_correct_t01.wav")
