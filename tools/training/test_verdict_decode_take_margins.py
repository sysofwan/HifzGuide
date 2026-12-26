"""The take-margin tool (#410, first PR; verdict-readout-3 R2.6), locked.

``training.take_margins`` writes, for one take decode manifest, the artifact the readout joins to
its ``takes`` site rows: ``{"wav_sha256": [...], "margins": [...]}``. The two lists are parallel,
in the manifest's item order, and each margin is the finite margin of that take's **site word**,
scored against the site's single prescribed reference (``references.jsonl``), drop takes
included. Fake decoders and synthetic WAVs stand in; no model loads.

Changed in Sol r1's turn (R1.4 contradicts the first version): ``main`` also binds the manifest's
bytes to ``inputs.deliberate_decodes_<model>`` and the loaded producer to the freeze, so the main
test patches the real freeze record with the world's digests and loads a ``Baseline`` that
carries a producer's identity and fingerprint.

Contract this file pins (``training.take_margins``)
---------------------------------------------------
* ``take_margins(decoder, *, manifest_path, repo, audio_dir) -> dict``: reads the take manifest
  (gzipped or plain JSON; items carry ``site_id``, ``wav_sha256`` and ``audio_filename``) and the
  committed sites and references under ``repo`` at the paths of
  ``training.freeze_inputs.INPUT_SPECS``. For each item, in order, it checks the WAV at
  ``audio_dir/<audio_filename>`` against the item's ``wav_sha256``, decodes the whole WAV with
  ``decoder.span_log_posteriors`` and takes ``confidence_dial.word_margins`` at the site's word,
  ``word_index - window_start`` (the references' ``word_offsets`` hold word starts only; the
  reference's length closes the last word). The result has exactly the keys ``wav_sha256`` and
  ``margins``, equal lengths, every margin a finite float.
* A WAV that is not the manifest's, a site with no reference, a take that cannot be aligned or a
  non-finite margin is a ``ValueError`` naming the take: no item is dropped or padded.
* ``write_take_margins(artifact, path) -> Path``: deterministic JSON (sorted keys, UTF-8,
  ``allow_nan=False``), parent directories created.
* ``main(argv)``: ``--model {base,h448}``, ``--manifest``, ``--audio-dir``, ``--out`` and
  ``--repo``. The decoder comes from ``take_decode.load_decoder`` (the one freeze-guarded
  loader, called through the module at run time; base is revision-pinned to
  ``tlog_ident.BASE_REVISION``), so the guard stays in one place. Any other model is refused by
  the parser before a load.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tadabur import tlog_ident
from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES, PHONEME_CHAR_TO_ID
from training import freeze_guard, freeze_inputs, take_decode, take_margins, truth_baseline
from training.confidence_dial import word_margins
from training.decoding import DecodeFingerprint

SPECS = {spec.name: spec.path for spec in freeze_inputs.INPUT_SPECS}
REFERENCE = "بَنَ"
STARTS = [0, 2]
WORDS = [REFERENCE[0:2], REFERENCE[2:4]]
CONFIDENT = 0.97
#: site -> (the site word's position in its window, its first intent)
SITES = {"mid_word:1:1:0": 1, "mid_word:1:2:0": 0}
TAKES = [("mid_word:1:1:0", "correct"), ("mid_word:1:1:0", "drop"),
         ("mid_word:1:2:0", "correct"), ("mid_word:1:2:0", "drop")]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wav(samples: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.full(samples, 0.1, dtype=np.float32), 16000, format="WAV",
             subtype="PCM_16")
    return buffer.getvalue()


def _posteriors(weak_word: int) -> np.ndarray:
    """``ب َ _ ن َ``: frames 0-1 are word 0, frames 3-4 word 1. The weak word's consonant frame
    is heard as the other word's consonant, so its margin is positive and the other's is zero."""
    chars, heard = "بَ_نَ", {0: {0: "ن"}, 1: {3: "ب"}}[weak_word]
    rows = np.empty((len(chars), NUM_PHONEME_CLASSES))
    for frame, char in enumerate(chars):
        rows[frame] = (1 - CONFIDENT) / (NUM_PHONEME_CLASSES - 1)
        char = heard.get(frame, char)
        rows[frame, 0 if char == "_" else PHONEME_CHAR_TO_ID[char]] = CONFIDENT
    return np.log(rows)


class FakeDecoder:
    """Posteriors per take, told apart by the take's length in samples."""

    def __init__(self, posteriors: dict[int, np.ndarray]):
        self.posteriors = posteriors

    def span_log_posteriors(self, spans):
        return [self.posteriors[len(samples)] for samples in spans]


class World:
    def __init__(self, root: Path):
        self.repo, self.audio = root / "repo", root / "audio"
        self.audio.mkdir(parents=True)
        directory = self.repo / Path(SPECS["deliberate_sites"]).parent
        directory.mkdir(parents=True)
        sites = [{"site_id": site_id, "stratum": "mid_word", "surah": 1, "ayah": number,
                  "c1_index": 0, "word_index": position, "window_start": 0, "window_end": 2,
                  "words": WORDS, "site_word": WORDS[position],
                  "site_index": 0, "position": number - 1, "first_intent": "correct"}
                 for number, (site_id, position) in enumerate(SITES.items(), start=1)]
        references = [{"site_id": site_id, "reference": REFERENCE, "word_offsets": STARTS,
                       "reference_index": STARTS[position], "prescribed": "fatha",
                       "rule": "plain"} for site_id, position in SITES.items()]
        for name, rows in (("deliberate_sites", sites), ("deliberate_take_references", references)):
            (self.repo / SPECS[name]).write_bytes("".join(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
            ).encode("utf-8"))
        self.length, self.items, self.posteriors = {}, [], {}
        for order, (site_id, intent) in enumerate(TAKES):
            samples = 1600 + 160 * order
            data = _wav(samples)
            name = f"{site_id.replace(':', '_')}.{intent}.wav"
            (self.audio / name).write_bytes(data)
            self.length[(site_id, intent)] = samples
            self.posteriors[samples] = _posteriors(weak_word=order % 2)
            self.items.append({"key": f"{site_id}#{intent}#1", "site_id": site_id,
                               "intent": intent, "wav_sha256": _sha(data),
                               "audio_filename": name})
        self.manifest = root / "manifest.json.gz"
        self.manifest.write_bytes(gzip.compress(json.dumps(
            {"producer": {}, "items": self.items}).encode("utf-8")))

    def decoder(self) -> FakeDecoder:
        return FakeDecoder(self.posteriors)

    def run(self, decoder=None) -> dict:
        return take_margins.take_margins(
            self.decoder() if decoder is None else decoder, manifest_path=self.manifest,
            repo=self.repo, audio_dir=self.audio)

    def expected(self) -> list[float]:
        margins = []
        for item in self.items:
            position = SITES[item["site_id"]]
            posteriors = self.posteriors[self.length[(item["site_id"], item["intent"])]]
            margins.append(word_margins(posteriors, REFERENCE, [*STARTS, len(REFERENCE)])[position])
        return margins


class Baseline(FakeDecoder):
    """A loaded baseline: ``FakeDecoder``'s posteriors with the identity and fingerprint a
    producer record reads (the real decoders' shape)."""

    def __init__(self, model: str, posteriors, *, revision=None, dtype="bf16", score_log=None):
        super().__init__(posteriors)
        self.model_ref = truth_baseline.DEFAULT_MODELS[model]
        commit = tlog_ident.BASE_REVISION if revision is None else revision
        self.model = type("Model", (), {"config": type("Config", (), {"_commit_hash": commit})()})()
        self.dtype = dtype
        self.score_log = [] if score_log is None else score_log

    def span_log_posteriors(self, spans):
        self.score_log.append(len(spans))
        return super().span_log_posteriors(spans)

    def fingerprint(self, mode: str) -> DecodeFingerprint:
        return DecodeFingerprint(self.model_ref, mode, self.dtype, 1, "cuda", True)


def stage_h448(tmp_path: Path, monkeypatch) -> str:
    """Bind ``h448`` to a staged checkpoint; its SHA-256 (the weights the producer will name)."""
    checkpoint = tmp_path / "h448-weights.pt"
    checkpoint.write_bytes(b"synthetic h448 weights")
    monkeypatch.setitem(truth_baseline.DEFAULT_MODELS, "h448", str(checkpoint))
    return _sha(checkpoint.read_bytes())


def frozen_record(world: "World", model: str, *, h448_sha256: str | None = None) -> dict:
    """The real freeze record with the synthetic world's own input digests (R1.4: ``main`` binds
    the sites, references and the model's take manifest to the freeze)."""
    record = json.loads(Path(freeze_guard.FREEZE_RECORD).read_text(encoding="utf-8"))
    for name in ("deliberate_sites", "deliberate_take_references"):
        record["inputs"][name]["sha256"] = _sha((world.repo / SPECS[name]).read_bytes())
    record["inputs"][f"deliberate_decodes_{model}"]["sha256"] = _sha(world.manifest.read_bytes())
    if h448_sha256 is not None:
        record["pins"]["h448_sha256"] = h448_sha256
    return record


@pytest.fixture
def world(tmp_path) -> World:
    return World(tmp_path)


def test_the_artifact_is_two_parallel_lists_in_manifest_order(world):
    artifact = world.run()
    assert set(artifact) == {"wav_sha256", "margins"}
    assert artifact["wav_sha256"] == [item["wav_sha256"] for item in world.items]
    assert len(artifact["margins"]) == len(world.items)


def test_each_margin_is_the_site_words_own_and_finite(world):
    artifact = world.run()
    assert artifact["margins"] == world.expected()
    assert all(isinstance(margin, float) and math.isfinite(margin)
               for margin in artifact["margins"])


def test_the_site_word_not_a_neighbour_decides_the_margin(world):
    """The fixture reads word 0 weakly for one take and word 1 for the next, at both sites."""
    margins = world.run()["margins"]
    other = []
    for item in world.items:
        position = 1 - SITES[item["site_id"]]
        posteriors = world.posteriors[world.length[(item["site_id"], item["intent"])]]
        other.append(word_margins(posteriors, REFERENCE, [*STARTS, len(REFERENCE)])[position])
    assert margins != other
    assert all(abs(a - b) > 1e-6 for a, b in zip(margins, other))


def test_a_plain_json_manifest_reads_the_same(world, tmp_path):
    plain = tmp_path / "manifest.json"
    plain.write_text(json.dumps({"producer": {}, "items": world.items}), encoding="utf-8")
    assert take_margins.take_margins(world.decoder(), manifest_path=plain, repo=world.repo,
                                     audio_dir=world.audio) == world.run()


def test_a_wav_that_is_not_the_manifests_is_refused_naming_the_take(world):
    name = world.items[2]["audio_filename"]
    (world.audio / name).write_bytes(_wav(1600 + 160 * 2 + 1))
    with pytest.raises(ValueError, match=name):
        world.run()


def test_a_take_that_cannot_be_aligned_is_refused_not_dropped(world):
    short = world.decoder()
    short.posteriors = {**world.posteriors, world.length[TAKES[1]]: _posteriors(0)[:1]}
    with pytest.raises(ValueError, match=world.items[1]["audio_filename"]):
        world.run(short)


def test_a_non_finite_margin_is_refused(world):
    broken = world.decoder()
    posteriors = world.posteriors[world.length[TAKES[0]]].copy()
    posteriors[0, 0] = np.nan
    broken.posteriors = {**world.posteriors, world.length[TAKES[0]]: posteriors}
    with pytest.raises(ValueError, match=world.items[0]["audio_filename"]):
        world.run(broken)


def test_a_site_with_no_reference_is_refused(world):
    path = world.repo / SPECS["deliberate_take_references"]
    first, *_ = path.read_text(encoding="utf-8").splitlines()
    path.write_text(first + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mid_word:1:2:0"):
        world.run()


def test_the_written_artifact_is_deterministic_json(world, tmp_path):
    artifact = world.run()
    first = take_margins.write_take_margins(artifact, tmp_path / "out" / "h448.take_margins.json")
    second = take_margins.write_take_margins(artifact, tmp_path / "again.json")
    assert first.read_bytes() == second.read_bytes()
    assert json.loads(first.read_text(encoding="utf-8")) == artifact


def test_a_non_finite_artifact_is_not_written(tmp_path):
    with pytest.raises(ValueError):
        take_margins.write_take_margins({"wav_sha256": ["a"], "margins": [math.nan]},
                                        tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()


@pytest.mark.parametrize("model, revision", [("base", tlog_ident.BASE_REVISION), ("h448", None)])
def test_main_loads_through_the_guarded_take_decode_loader(world, tmp_path, monkeypatch, model,
                                                           revision):
    loads = []
    checkpoint_sha256 = stage_h448(tmp_path, monkeypatch)

    def load(model_ref, **kwargs):
        loads.append((model_ref, kwargs))
        return Baseline(model, world.posteriors)

    monkeypatch.setattr(take_decode, "load_decoder", load)
    # ``main`` binds the sites, references and take manifest to the freeze (selfcheck r1 S1.4,
    # Sol r1 R1.4) and the loaded producer to its pins; the synthetic world's own digests stand
    # in for the freeze's.
    record = frozen_record(world, model, h448_sha256=checkpoint_sha256)
    monkeypatch.setattr(freeze_guard, "_validated_freeze", lambda: record)
    out = tmp_path / "out" / f"{model}.take_margins.json"
    take_margins.main(["--model", model, "--manifest", str(world.manifest),
                       "--audio-dir", str(world.audio), "--repo", str(world.repo),
                       "--out", str(out)])
    assert loads == [(truth_baseline.DEFAULT_MODELS[model], {"revision": revision})]
    assert json.loads(out.read_text(encoding="utf-8")) == world.run()


@pytest.mark.parametrize("model", ["control", "labels_sukun"])
def test_main_refuses_an_arm_before_any_load(world, tmp_path, monkeypatch, model):
    monkeypatch.setattr(take_decode, "load_decoder",
                        lambda *args, **kwargs: pytest.fail("a weight was loaded"))
    with pytest.raises(SystemExit):
        take_margins.main(["--model", model, "--manifest", str(world.manifest),
                           "--audio-dir", str(world.audio), "--repo", str(world.repo),
                           "--out", str(tmp_path / "out.json")])
