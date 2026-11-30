"""End-to-end tests for the planted edits' run and its source guard (#343).

The unit tests pin the plan, the render and the manifest; these drive the commands the way
the cuda-dev run does, over a temporary staging registry: the written manifest, audio,
worklist and words are what the real run produces. The fixture recitation is laid out on the
teacher's 640-sample step grid (a 3,200-sample pure-tone emission per character and a
640-sample gap), so the timed-clip file the run reads times every emission exactly as the
base teacher would.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from tadabur import planted_edits, synthetic_edits
from tadabur.exposure import (
    EVALSET_TEST,
    H448_TRAINING,
    Exposure,
    ShardExposure,
    load_registry,
    write_empty,
    write_probable_copies,
    write_recording_aliases,
    write_shard_use,
    write_use,
)
from tadabur.phoneme_vocab import PHONEME_ID_TO_CHAR
from tadabur.planted_edits import carrier_clips, check_unused_eval_sources, read_items
from tadabur.planted_fixtures import (
    OFFSETS,
    REFERENCE,
    SITES,
    TRAINED_SHARD,
    UNSEEN_SHARD,
    hexdigest,
    plant_items,
    recitation,
)
from tadabur.resegment import WEIGHTS_DTYPE
from tadabur.staged_audio import IndexRow, StagedClip
from tadabur.synthetic_edits import evaluation_reciters
from tadabur.truth_sites import PENDING, audio_sha256, load_truth_sites

#: One character slot: a 3,200-sample emission (20 periods at 100 Hz) and a gap of one CTC
#: step, so both crop crossfades fall between emissions.
SLOT, EMISSION, HZ = 3840, 3200, 100.0
STEPS_PER_SLOT = 6
TOKEN_ID = {char: token_id for token_id, char in enumerate(PHONEME_ID_TO_CHAR)}


def _half(tmp_path, name: str, reciter: int, shard: int, row: int, uses: tuple[str, ...],
          hz: float = HZ):
    """One staged recitation clip, its audio written, and its timed-clip record."""
    samples = np.zeros(SLOT * len(REFERENCE), dtype=np.float32)
    steps = []
    for i, char in enumerate(REFERENCE):
        start = i * SLOT
        t = (np.arange(EMISSION) + start) / 16000.0
        samples[start:start + EMISSION] = 0.3 * np.sin(2 * np.pi * hz * t)
        first = i * STEPS_PER_SLOT
        steps.append([TOKEN_ID[char], first, first + EMISSION // 640 - 1])
    audio = tmp_path / "audio"
    audio.mkdir(exist_ok=True)
    path = audio / name
    sf.write(path, samples, 16000, subtype="PCM_16")
    clip = StagedClip(name, shard, row, reciter, "2:2", sf.info(path).frames,
                      audio_sha256(path), uses)
    timed = tmp_path / f"{name}.timed.json"
    timed.write_text(json.dumps({"clips": {name: {"reference": REFERENCE,
                                                  "steps": steps}}}), encoding="utf-8")
    return clip, timed


def _free_train_reciter() -> int:
    """A reciter no committed evaluation artifact names."""
    return max(evaluation_reciters(), default=0) + 1


def test_generate_writes_a_checked_manifest_worklist_and_words(tmp_path, monkeypatch):
    train, train_timed = _half(tmp_path, "train.wav", _free_train_reciter(), TRAINED_SHARD,
                               1, ("synthetic_edit",))
    evaluation, eval_timed = _half(tmp_path, "eval.wav", 9, UNSEEN_SHARD, 1,
                                   ("planted_edit",), hz=125)
    registry = {clip.audio_filename: clip for clip in (train, evaluation)}
    out_dir = tmp_path / "out"
    words = tmp_path / "words-in.json"
    words.write_text(json.dumps({"ayahs": {"2:2": {
        "reference": REFERENCE, "word_offsets": OFFSETS}}}), encoding="utf-8")
    plants, worklist = tmp_path / "plants.jsonl", tmp_path / "blind_check.jsonl"
    work_words, summary = tmp_path / "words-out.json", tmp_path / "summary.json"
    monkeypatch.setattr(planted_edits, "load_staged_clips", lambda: registry)
    monkeypatch.setattr(planted_edits, "PLANTS_PATH", plants)
    monkeypatch.setattr(planted_edits, "WORKLIST_PATH", worklist)
    monkeypatch.setattr(planted_edits, "WORDS_PATH", work_words)
    monkeypatch.setattr(planted_edits, "SUMMARY_PATH", summary)
    monkeypatch.setattr("sys.argv", [
        "planted_edits", "generate", "--train-timed", str(train_timed),
        "--eval-timed", str(eval_timed), "--audio-dir", str(tmp_path / "audio"),
        "--out-dir", str(out_dir), "--words", str(words),
    ])
    planted_edits.main()

    items = read_items(plants)
    assert len(items) == 2 * 2 * len(SITES)  # two halves, a plant and its decoy per site
    assert {item["split"] for item in items} == {"train", "eval"}
    for item in items:
        path = out_dir / "audio" / item["output"]["audio_filename"]
        assert audio_sha256(path) == item["output"]["audio_sha256"]
    sites = load_truth_sites(worklist)
    assert len(sites) == len(items) and {site.heard for site in sites} == {PENDING}
    assert {site.source for site in sites} == {"synthetic_edit"}
    assert json.loads(work_words.read_text(encoding="utf-8"))["ayahs"] == {
        "2:2": {"reference": REFERENCE, "word_offsets": OFFSETS}}
    halves = json.loads(summary.read_text(encoding="utf-8"))["halves"]
    assert halves["train"]["pairs"] == halves["eval"]["pairs"] == len(SITES)

    drawn = worklist.read_text(encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["planted_edits", "blind-check"])
    planted_edits.main()
    assert worklist.read_text(encoding="utf-8") == drawn


def test_a_half_renders_alone_with_the_bytes_a_full_run_gives_it(tmp_path, monkeypatch):
    """r8's eval-first order: ``generate --half eval`` writes the eval sitting's worklist
    before #88's frame is staged, and its items are the bytes the full run gives them."""
    train, train_timed = _half(tmp_path, "train.wav", _free_train_reciter(), TRAINED_SHARD,
                               1, ("synthetic_edit",))
    evaluation, eval_timed = _half(tmp_path, "eval.wav", 9, UNSEEN_SHARD, 1,
                                   ("planted_edit",), hz=125)
    registry = {clip.audio_filename: clip for clip in (train, evaluation)}
    words = tmp_path / "words-in.json"
    words.write_text(json.dumps({"ayahs": {"2:2": {
        "reference": REFERENCE, "word_offsets": OFFSETS}}}), encoding="utf-8")
    monkeypatch.setattr(planted_edits, "load_staged_clips", lambda: registry)

    def run(half: str, root: str, timed: dict[str, Path]) -> list[dict]:
        out = tmp_path / root
        out.mkdir()
        for name, path in (("PLANTS_PATH", "plants.jsonl"), ("WORKLIST_PATH", "blind_check.jsonl"),
                           ("WORDS_PATH", "words.json"), ("SUMMARY_PATH", "summary.json")):
            monkeypatch.setattr(planted_edits, name, out / path)
        argv = ["planted_edits", "generate", "--half", half, "--audio-dir",
                str(tmp_path / "audio"), "--out-dir", str(out / "run"), "--words", str(words)]
        for split, path in timed.items():
            argv += [f"--{split}-timed", str(path)]
        monkeypatch.setattr("sys.argv", argv)
        planted_edits.main()
        return read_items(out / "plants.jsonl")

    alone = run("eval", "alone", {"eval": eval_timed})
    both = run("both", "both", {"train": train_timed, "eval": eval_timed})

    assert {item["split"] for item in alone} == {"eval"}
    assert alone == [item for item in both if item["split"] == "eval"]
    for item in alone:
        name = item["output"]["audio_filename"]
        assert ((tmp_path / "alone" / "run" / "audio" / name).read_bytes()
                == (tmp_path / "both" / "run" / "audio" / name).read_bytes())


def test_a_cpu_timing_decode_asks_for_fp32(tmp_path, monkeypatch):
    """``Decoder.load`` refuses bf16 off CUDA, so a CPU timing decode asks for fp32 and every
    CUDA spelling (``cuda``, ``cuda:0`` and its device object, which ``torch.device``
    normalizes) keeps the base weights' dtype (``planted_edits decode --device ...``)."""
    loaded = []

    class FakeDecoder:
        @classmethod
        def load(cls, ref, device, *, weights_dtype, batch_size):
            loaded.append((str(device), weights_dtype))
            return cls()

        def span_class_ids(self, spans):
            return [[0, 0]]

        def fingerprint(self, spans):
            return type("F", (), {"as_dict": lambda self: {}})()

    monkeypatch.setattr("training.decoding.Decoder", FakeDecoder)
    monkeypatch.setattr("training.decoding.scan_ctc", lambda row: [])
    monkeypatch.setattr("tadabur.mining_pool.whole_ayah_references",
                        lambda ayahs: {"2:2": "ب"})
    monkeypatch.setattr("tadabur.audio.read_audio",
                        lambda path, dtype: (np.zeros(8, dtype=np.float32), 16000))
    monkeypatch.setattr("tadabur.staged_audio.verify_staged", lambda clip, audio_dir: None)
    clips = {"a.wav": StagedClip("a.wav", UNSEEN_SHARD, 1, 9, "2:2", 8,
                                 hexdigest("a.wav"), ("planted_edit",))}
    devices = ["cpu", torch.device("cpu"), "cuda", "cuda:0", torch.device("cuda:0")]
    for device in devices:
        synthetic_edits.timed_frames(clips, tmp_path, device)
    assert loaded == [("cpu", "fp32"), ("cpu", "fp32"), ("cuda", WEIGHTS_DTYPE),
                      ("cuda:0", WEIGHTS_DTYPE), ("cuda:0", WEIGHTS_DTYPE)]


def _registry_with(tmp_path, rows) -> object:
    """A complete exposure registry in which ``EVALSET_TEST`` holds ``rows``."""
    write_use(EVALSET_TEST, rows, tmp_path)
    for use in load_registry(tmp_path).missing():
        write_empty(use, tmp_path)
    return load_registry(tmp_path)


def _barred(rows):
    return [Exposure("other.wav", shard, row, 3, None, None, checksum)
            for shard, row, checksum in rows]


def _staged(name: str, shard: int, checksum: str) -> StagedClip:
    return StagedClip(name, shard, 1, 3, "2:2", 100, checksum, ("mining_pool",))


@pytest.mark.parametrize("shard, rows, staged", [
    (5, [(5, 1, hexdigest("barred.wav"))], {}),
    (6, [(6, 99, hexdigest("eval6.wav"))], {}),
    (7, [], {"other.wav": _staged("other.wav", 7, hexdigest("eval7.wav"))}),
], ids=["its row is an evaluation recording", "its audio is one under another row",
        "the clip is staged for another use"])
def test_an_eval_plant_on_another_uses_recording_is_refused(tmp_path, monkeypatch, shard, rows,
                                                            staged):
    monkeypatch.setattr(planted_edits, "load_registry", lambda: _registry_with(
        tmp_path, _barred(rows)))
    items = plant_items(f"eval{shard}.wav", "eval", reciter=9, shard=shard)
    with pytest.raises(ValueError, match="another use"):
        check_unused_eval_sources(items, staged)


def test_an_eval_plant_on_a_recording_no_use_has_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(planted_edits, "load_registry", lambda: _registry_with(
        tmp_path, _barred([(5, 1, hexdigest("barred.wav"))])))
    check_unused_eval_sources(plant_items("eval6.wav", "eval", reciter=9, shard=6), {})


def test_an_eval_plant_the_registry_ties_to_a_shard_h448_trained_on_is_refused(
        tmp_path, monkeypatch):
    """The unseen guard: the eval row is on an unseen shard, in no other use and in neither
    half of the planted split, but a checksum alias ties its recording to a row of a shard
    ``h448`` trained on -- that is the warm start's audio, not evaluation audio."""
    tied = hexdigest("tied.wav")
    write_shard_use(H448_TRAINING, ShardExposure(
        shards=(TRAINED_SHARD,), rows_per_reciter={3: 1}, index_sha256=hexdigest("index"),
        membership="exact", shared_baseline=True, note="this test's h448 frame"), tmp_path)
    write_recording_aliases([
        Exposure("trained.wav", TRAINED_SHARD, 99, 3, None, None, tied),
        Exposure("eval.wav", UNSEEN_SHARD, 1, 9, None, None, tied),
    ], tmp_path)
    monkeypatch.setattr(planted_edits, "load_registry", lambda: _registry_with(tmp_path, []))
    with pytest.raises(ValueError, match="h448"):
        check_unused_eval_sources(
            plant_items("eval.wav", "eval", reciter=9, shard=UNSEEN_SHARD, sha=tied), {})


def test_an_eval_plant_on_a_probable_copy_of_another_uses_clip_is_refused(tmp_path, monkeypatch):
    """Another use's staged clip is compared through the registry's recording relations: a row
    the screen calls the same recording is that use's audio, whatever its checksum."""
    write_probable_copies([((7, 1), (7, 99))], hexdigest("index"), tmp_path)
    monkeypatch.setattr(planted_edits, "load_registry", lambda: _registry_with(tmp_path, []))
    staged = {"other.wav": _staged("other.wav", 7, hexdigest("other.wav"))}
    items = [{**item, "source": {**item["source"], "row_index": 99}}
             for item in plant_items("eval7.wav", "eval", reciter=9, shard=7)]
    with pytest.raises(ValueError, match="another use"):
        check_unused_eval_sources(items, staged)


# --- the train half's staging ----------------------------------------------------------------


def _frame_clip(
    tmp_path, name: str, reference: str = REFERENCE, ayah: str = "2:2",
    shard: int = TRAINED_SHARD, row: int = 1, reciter: int = 7,
) -> tuple[StagedClip, dict, Path]:
    """One frame clip: its WAV under ``source/``, its timed record and its source path."""
    clip, samples = recitation(name, reference=reference, reciter=reciter)
    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    path = source / name
    sf.write(path, samples, 16000, subtype="PCM_16")
    staged = StagedClip(name, shard, row, reciter, ayah, sf.info(path).frames,
                        audio_sha256(path), ("synthetic_edit",))
    timed = {"clips": {name: {"reference": reference, "steps": [
        [TOKEN_ID[token.char], token.start // 640, token.end // 640 - 1]
        for token in clip.tokens]}}}
    return staged, timed, path


def _words_file(tmp_path, ayahs: dict[str, tuple[str, list[int]]]) -> Path:
    path = tmp_path / "words-in.json"
    path.write_text(json.dumps({"ayahs": {
        ayah: {"reference": reference, "word_offsets": offsets}
        for ayah, (reference, offsets) in ayahs.items()}}), encoding="utf-8")
    return path


def _shard_rows(monkeypatch, shards: dict[int, dict[int, dict]], read: list[int]) -> None:
    """Serve the wanted rows of ``shards`` at their row indices, nothing else.

    ``iter_selected_rows`` materializes only the requested positions and hands ``None`` for
    every other row, so the fake does the same; ``read`` records which shards were opened.
    """

    def iter_selected_rows(shard, rows, *, cache_dir, columns):
        read.append(shard)
        by_row = {position: shards[shard][position] for position in rows}
        for position in range(max(by_row) + 1):
            yield by_row.get(position)

    monkeypatch.setattr("tadabur.shard_reader.iter_selected_rows", iter_selected_rows)


def _row(path: Path, name: str, reciter: int) -> dict:
    return {"audio_filename": name, "audio": {"bytes": path.read_bytes(), "path": name},
            "reciter_id": reciter}


def _run_stage_train(monkeypatch, tmp_path, index: Path, timed: Path, words: Path) -> None:
    monkeypatch.setattr("sys.argv", [
        "planted_edits", "stage-train", "--index", str(index), "--train-timed", str(timed),
        "--audio-dir", str(tmp_path / "audio"), "--shard-cache", str(tmp_path / "cache"),
        "--words", str(words)])
    planted_edits.main()


def test_only_the_frame_clips_that_carry_a_pair_are_named_for_staging(tmp_path):
    """``carrier_clips`` plans from the committed timing alone: #88's frame holds six hundred
    clips one or two per shard, and the ones with no site need no audio read for them."""
    carrying, _ = recitation("carrying.wav")
    empty, _ = recitation("empty.wav", reference="بَ")
    registry = {
        "carrying.wav": StagedClip("carrying.wav", TRAINED_SHARD, 1, 7, "2:2",
                                   carrying.num_samples, carrying.audio_sha256,
                                   ("synthetic_edit",)),
        "empty.wav": StagedClip("empty.wav", TRAINED_SHARD + 1, 1, 7, "2:3",
                                empty.num_samples, empty.audio_sha256, ("synthetic_edit",)),
    }
    words = _words_file(tmp_path, {"2:2": (REFERENCE, OFFSETS), "2:3": ("بَ", [0, 2])})

    assert carrier_clips([empty, carrying], registry, words) == ["carrying.wav"]


def test_the_train_staging_reads_only_the_shards_that_carry_a_pair(tmp_path, monkeypatch):
    """The pair-bearing clip is cut out of its shard and verified against the registry; the
    shard of a clip with no site is never opened, and no registry row is added."""
    carrying, carrying_timed, carrying_path = _frame_clip(tmp_path, "carrying.wav", row=1)
    empty, empty_timed, empty_path = _frame_clip(
        tmp_path, "empty.wav", reference="بَ", ayah="2:3", shard=TRAINED_SHARD + 1, row=3)
    registry = {clip.audio_filename: clip for clip in (carrying, empty)}
    index = {clip.audio_filename: IndexRow(clip.audio_filename, clip.shard, clip.row_index,
                                           clip.reciter_id, clip.surah_ayah, 1.0)
             for clip in registry.values()}
    shards = {
        carrying.shard: {carrying.row_index: _row(carrying_path, "carrying.wav", 7)},
        empty.shard: {empty.row_index: _row(empty_path, "empty.wav", 7)},
    }
    read: list[int] = []
    _shard_rows(monkeypatch, shards, read)
    monkeypatch.setattr(planted_edits, "load_staged_clips", lambda: registry)
    monkeypatch.setattr(planted_edits, "read_shard_index", lambda path: index)
    monkeypatch.setattr(planted_edits, "write_staged_clips",
                        lambda *a, **k: pytest.fail("the train half adds no registry row"))
    timed = tmp_path / "frames.json"
    timed.write_text(json.dumps({"clips": {**carrying_timed["clips"],
                                           **empty_timed["clips"]}}), encoding="utf-8")
    words = _words_file(tmp_path, {"2:2": (REFERENCE, OFFSETS), "2:3": ("بَ", [0, 2])})

    _run_stage_train(monkeypatch, tmp_path, tmp_path / "index.jsonl", timed, words)

    assert (tmp_path / "audio" / "carrying.wav").exists()
    assert not (tmp_path / "audio" / "empty.wav").exists()
    assert read == [carrying.shard]


def test_the_train_staging_refuses_a_clip_the_registry_disowns(tmp_path, monkeypatch):
    """#88's rows are the train half's provenance: a re-staged clip whose bytes differ from
    the recorded checksum is refused, never accepted under the old row."""
    carrying, carrying_timed, carrying_path = _frame_clip(tmp_path, "carrying.wav")
    disowned = StagedClip(carrying.audio_filename, carrying.shard, carrying.row_index,
                          carrying.reciter_id, carrying.surah_ayah, carrying.num_samples,
                          hexdigest("another.wav"), carrying.uses)
    registry = {disowned.audio_filename: disowned}
    index = {disowned.audio_filename: IndexRow(
        disowned.audio_filename, disowned.shard, disowned.row_index, disowned.reciter_id,
        disowned.surah_ayah, 1.0)}
    _shard_rows(monkeypatch, {carrying.shard: {
        carrying.row_index: _row(carrying_path, "carrying.wav", 7)}}, [])
    monkeypatch.setattr(planted_edits, "load_staged_clips", lambda: registry)
    monkeypatch.setattr(planted_edits, "read_shard_index", lambda path: index)
    words = _words_file(tmp_path, {"2:2": (REFERENCE, OFFSETS)})
    timed = tmp_path / "frames.json"
    timed.write_text(json.dumps(carrying_timed), encoding="utf-8")

    with pytest.raises(ValueError, match="registry records"):
        _run_stage_train(monkeypatch, tmp_path, tmp_path / "index.jsonl", timed, words)


def test_the_train_staging_refuses_a_clip_not_staged_for_the_train_half(tmp_path, monkeypatch):
    """The train half is #88's frame's audio: a clip registered for another use is refused
    before any shard is opened."""
    clip, timed_record, _ = _frame_clip(tmp_path, "other.wav")
    elsewhere = StagedClip(clip.audio_filename, clip.shard, clip.row_index, clip.reciter_id,
                           clip.surah_ayah, clip.num_samples, clip.audio_sha256,
                           ("planted_edit",))
    monkeypatch.setattr(planted_edits, "load_staged_clips",
                        lambda: {clip.audio_filename: elsewhere})
    monkeypatch.setattr("tadabur.shard_reader.iter_selected_rows",
                        lambda *a, **k: pytest.fail("no shard is opened"))
    timed = tmp_path / "frames.json"
    timed.write_text(json.dumps(timed_record), encoding="utf-8")
    words = _words_file(tmp_path, {"2:2": (REFERENCE, OFFSETS)})

    with pytest.raises(SystemExit, match="not staged for the train half"):
        _run_stage_train(monkeypatch, tmp_path, tmp_path / "index.jsonl", timed, words)
