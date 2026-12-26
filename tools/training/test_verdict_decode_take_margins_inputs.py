"""Selfcheck r1 S1.1, S1.3 and S1.4 for the take-margin tool (#410, first PR), locked.

Added after ``test_verdict_decode_take_margins.py`` (whose fixtures it reuses, and whose tests
stand unchanged). ``Wired`` changed in Sol r1's turn only as R1.4 requires: the record is the real
freeze's with the world's digests, and the loaded decoder is a ``Baseline`` with a producer.

* **S1.1.** The site word is ``word_index - window_start`` in the reference's window. 60 of the
  210 real sites have ``window_start > 0``; every site of the first file has ``window_start = 0``,
  so reading ``word_index`` directly would have passed it.
* **S1.3.** ``main`` refuses an existing ``--out`` with a ``FileExistsError`` naming it, before a
  decoder loads: the artifact is committed, and a rerun must not replace it.
* **S1.4.** ``main`` hashes ``sites.jsonl`` and ``references.jsonl`` and refuses (``ValueError``
  naming ``deliberate_sites`` / ``deliberate_take_references``, before a decoder loads) unless
  each equals ``record["inputs"][<name>]["sha256"]`` of ``freeze_guard._validated_freeze()``
  (patched here, since the synthetic repo has none of the real digests).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from training import freeze_guard, take_decode, take_margins
from training.confidence_dial import word_margins
from training.test_verdict_decode_take_margins import (
    REFERENCE,
    SPECS,
    STARTS,
    WORDS,
    Baseline,
    FakeDecoder,
    World,
    _posteriors,
    _sha,
    _wav,
    frozen_record,
    stage_h448,
)

#: site -> (window_start, word_index, weak word): the site word sits at word_index - window_start.
WINDOWED = {"mid_word:3:77:144": (13, 14, 1), "mid_word:2:5:9": (5, 5, 0)}


def _jsonl(rows) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                   for row in rows).encode("utf-8")


class WindowedWorld:
    """Two sites whose windows start late in their ayat, one take each."""

    def __init__(self, root: Path):
        self.repo, self.audio = root / "repo", root / "audio"
        self.audio.mkdir(parents=True)
        (self.repo / Path(SPECS["deliberate_sites"]).parent).mkdir(parents=True)
        sites, references, self.items, self.posteriors = [], [], [], {}
        for number, (site_id, (start, index, weak)) in enumerate(WINDOWED.items(), start=1):
            position = index - start
            sites.append({"site_id": site_id, "stratum": "mid_word", "surah": number,
                          "ayah": number, "c1_index": 0, "word_index": index,
                          "window_start": start, "window_end": start + 2, "words": WORDS,
                          "site_word": WORDS[position], "site_index": 0,
                          "position": number - 1, "first_intent": "correct"})
            references.append({"site_id": site_id, "reference": REFERENCE,
                               "word_offsets": STARTS, "reference_index": STARTS[position],
                               "prescribed": "fatha", "rule": "plain"})
            samples = 1600 + 160 * number
            data, name = _wav(samples), f"take{number}.wav"
            (self.audio / name).write_bytes(data)
            self.posteriors[samples] = _posteriors(weak_word=weak)
            self.items.append({"key": f"{site_id}#correct#1", "site_id": site_id,
                               "wav_sha256": _sha(data), "audio_filename": name,
                               "samples": samples})
        (self.repo / SPECS["deliberate_sites"]).write_bytes(_jsonl(sites))
        (self.repo / SPECS["deliberate_take_references"]).write_bytes(_jsonl(references))
        self.manifest = root / "manifest.json.gz"
        self.manifest.write_bytes(gzip.compress(json.dumps(
            {"producer": {}, "items": self.items}).encode("utf-8")))


def test_the_site_word_is_the_windows_position_not_the_ayahs_word_index(tmp_path):
    world = WindowedWorld(tmp_path)
    artifact = take_margins.take_margins(
        FakeDecoder(world.posteriors), manifest_path=world.manifest, repo=world.repo,
        audio_dir=world.audio)
    offsets = [*STARTS, len(REFERENCE)]
    expected = [word_margins(world.posteriors[item["samples"]], REFERENCE, offsets)[
        WINDOWED[item["site_id"]][1] - WINDOWED[item["site_id"]][0]] for item in world.items]
    assert artifact["margins"] == expected
    assert all(margin > 1.0 for margin in expected)  # the weak word is the site word in both


# --- main: the inputs are the freeze's, the output is never replaced ----------------------------
class Wired:
    """``main`` over the synthetic world, the freeze patched to name its input digests (the real
    record with the world's digests; Sol r1 R1.4 added the manifest and the loaded producer)."""

    def __init__(self, world: World, tmp_path: Path, monkeypatch):
        self.world, self.out = world, tmp_path / "out" / "h448.take_margins.json"
        self.loads: list = []
        self.record = frozen_record(world, "h448", h448_sha256=stage_h448(tmp_path, monkeypatch))
        monkeypatch.setattr(freeze_guard, "_validated_freeze", lambda: self.record)
        monkeypatch.setattr(
            take_decode, "load_decoder",
            lambda *args, **kwargs: self.loads.append(args) or Baseline("h448", world.posteriors))

    def main(self) -> int:
        return take_margins.main([
            "--model", "h448", "--manifest", str(self.world.manifest),
            "--audio-dir", str(self.world.audio), "--repo", str(self.world.repo),
            "--out", str(self.out)])


@pytest.fixture
def wired(tmp_path, monkeypatch) -> Wired:
    return Wired(World(tmp_path), tmp_path, monkeypatch)


def test_inputs_equal_to_the_freezes_are_accepted(wired):
    wired.main()
    assert json.loads(wired.out.read_text(encoding="utf-8")) == wired.world.run()


@pytest.mark.parametrize("name", ["deliberate_sites", "deliberate_take_references"])
def test_a_changed_site_or_reference_file_is_refused_before_a_load(wired, name):
    path = wired.world.repo / SPECS[name]
    path.write_bytes(path.read_bytes() + b"\n")  # still parses: only the digest says it changed
    with pytest.raises(ValueError, match=name):
        wired.main()
    assert wired.loads == [] and not wired.out.exists()


def test_an_existing_output_is_refused_before_a_load_and_keeps_its_bytes(wired):
    wired.out.parent.mkdir(parents=True)
    wired.out.write_bytes(b"committed margins")
    with pytest.raises(FileExistsError, match=wired.out.name):
        wired.main()
    assert wired.loads == []
    assert wired.out.read_bytes() == b"committed margins"
