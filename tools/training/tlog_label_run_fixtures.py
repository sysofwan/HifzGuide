"""Synthetic world for the #342 real-run driver's acceptance tests (PR b): clips, a fake teacher, a fake
identifier and a fake shard stream. Test support only; the driver imports nothing from here.

A **clip** is a 7 s item (``LONG`` samples, 175 clip frames) whose reference ``بَنبُ`` sits at clip frame
64 (the pattern of ``test_tlog_labeller.SUKUN_FRAMES``): word 0 ``بَن`` is frames 65-68, the sukun gap is
69-71, word 1 ``بُ`` is frames 72-73. Its two training windows, at the 2.56 s hop, start at samples 0 and
40_960 (clip frame 64) and hold 125 rows each. The fake teacher returns the clip's whole-clip posteriors
for a clip-length call and the window's rows for an 80_000-sample call, so a test shapes the window pass
by editing ``Clip.edits``: ``{window_start_sample: {clip_frame: frame_spec}}``. Audio is
``arange + CLIP_STRIDE * clip_id``, so the fake finds the clip and the window start from the samples alone.

======  =========================================================================================
kind    what the clip is
======  =========================================================================================
GOOD    both windows agree with the whole pass except window 2 hears ``ب`` at frame 69 (the first
        sukun candidate): the sukun term keeps frame 70 only
FLIP    window 2 hears ``َ`` at frame 73: word 1 flips
OVER    a row longer than D_max: never decoded
STRADDLE, FILENAME, FLOOR, BAD_REFERENCE: identification refusals
BROKEN  window 2 carries a NaN row: a numerically broken window pass
TINY    3 frames, too few for the reference
======  =========================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tadabur import tlog_pool, tlog_schedule
from tadabur.nonpro_sources import audio_sha256
from training.decoding import DecodeFingerprint
from training.test_tlog_labeller import (
    B, DAMMA, FATHA, N, SUKUN_FRAMES, SUKUN_OFFSETS, SUKUN_REFERENCE, _posteriors,
)
from training.tlog_labels import lattice_frames

CLIP_STRIDE = 200_000
LONG, SHORT, TINY_SAMPLES = 112_000, 12_000, 2_000
WINDOW_SAMPLES, WINDOW_ROWS = 80_000, 125
HOP = 40_960
SECOND_WINDOW = 40_960
AT = 64
REFERENCE, OFFSETS = SUKUN_REFERENCE, list(SUKUN_OFFSETS)
D_MAX = 90.0

GOOD_IDENT = {
    "assigned_label": "112:1", "word_from": 1, "word_to": 2, "straddles": False,
    "id_floor_ok": True, "label_source": "both",
}


@dataclass
class Clip:
    """One synthetic item and everything the fakes answer about it."""

    samples: int = LONG
    content: list = field(default_factory=lambda: list(SUKUN_FRAMES))
    at: int = AT
    edits: dict = field(default_factory=dict)
    nan_rows: dict = field(default_factory=dict)
    ident: dict = field(default_factory=lambda: dict(GOOD_IDENT))
    duration_s: float | None = None
    clip_id: int = 0

    @property
    def frames(self) -> int:
        return lattice_frames(self.samples)

    def spec(self, frame: int):
        offset = frame - self.at
        return self.content[offset] if 0 <= offset < len(self.content) else "_"

    @property
    def whole(self) -> np.ndarray:
        return _posteriors(*[self.spec(frame) for frame in range(self.frames)])

    def window(self, start: int) -> np.ndarray:
        base = start // 640
        edits = self.edits.get(start, {})
        rows = _posteriors(*[edits.get(base + k, self.spec(base + k)) for k in range(WINDOW_ROWS)])
        for row in self.nan_rows.get(start, ()):
            rows[row] = np.nan
        return rows

    def audio(self) -> np.ndarray:
        return np.arange(self.samples, dtype=np.float32) + np.float32(CLIP_STRIDE * self.clip_id)


def good() -> Clip:
    return Clip(edits={SECOND_WINDOW: {69: B}})


def flip() -> Clip:
    return Clip(edits={SECOND_WINDOW: {73: FATHA}})


def broken() -> Clip:
    return Clip(nan_rows={SECOND_WINDOW: [50]})


SUBSTITUTION_REFERENCE, SUBSTITUTION_OFFSETS = "بَنُ", (0, 4)


def substitution(*, window_hears_spike: bool) -> Clip:
    """One word ``ب َ ن ُ`` whose ``َ`` the teacher half-hears as ``ُ`` (frame 66, an unsure
    substitution). Window 2 hears that spike too, or hears blank there."""
    from training.test_tlog_labeller import _mix

    content = ["_", B, _mix(DAMMA, FATHA), "_", N, DAMMA, "_"]
    edits = {} if window_hears_spike else {SECOND_WINDOW: {66: "_"}}
    return Clip(content=content, edits=edits, ident={**GOOD_IDENT, "assigned_label": "sub:1"})


def tiny() -> Clip:
    return Clip(samples=TINY_SAMPLES, at=0)


def short() -> Clip:
    """A 0.75 s clip: no training window at all, so every frame is unagreed."""
    return Clip(samples=SHORT, at=2)


class FakeTeacher:
    """``decode_spans`` / ``span_log_posteriors`` / ``fingerprint`` over a set of ``Clip``s."""

    def __init__(self, clips: dict[int, Clip]):
        self.clips = clips
        self.whole_calls: list[int] = []
        self.window_calls: list[np.ndarray] = []

    def _clip_of(self, samples) -> Clip:
        return self.clips[int(samples[0]) // CLIP_STRIDE]

    def decode_spans(self, spans):
        return [f"text-{self._clip_of(span).clip_id}" for span in spans]

    def span_log_posteriors(self, spans):
        rows = []
        for span in spans:
            clip = self._clip_of(span)
            if len(span) == WINDOW_SAMPLES:
                self.window_calls.append(np.array(span))
                rows.append(clip.window(int(span[0]) - CLIP_STRIDE * clip.clip_id))
            else:
                self.whole_calls.append(clip.clip_id)
                rows.append(clip.whole)
        return rows

    def fingerprint(self, mode):
        return DecodeFingerprint(model="muaalem-base", mode=mode, weights_dtype="bf16",
                                 batch_size=1, device_type="cuda", autocast=False)


class FakeIdentify:
    """``identify(row, spans_text) -> ident facts``; remembers what it was asked and answered."""

    def __init__(self, clips_by_key: dict):
        self.clips_by_key = clips_by_key
        self.calls: list[tuple] = []
        self.answers: dict = {}

    def __call__(self, row, spans):
        key = tlog_pool.row_key(row)
        self.calls.append((key, spans))
        answer = {**self.clips_by_key[key].ident, "split": key[0], "shard_file": key[1],
                  "row": key[2]}
        self.answers[key] = answer
        return answer


def reference_of(ident):
    from tadabur.truth_panel import UnphraseableRow

    if ident["assigned_label"] == "bad:1":
        raise UnphraseableRow("not phonetizable")
    if ident["assigned_label"] == "sub:1":
        return SUBSTITUTION_REFERENCE, list(SUBSTITUTION_OFFSETS), []
    return REFERENCE, list(OFFSETS), []


class FakeStream:
    """``stream(resource, cache_dir)``: every row of a shard, in row order, as the parquet reader does."""

    def __init__(self, rows):
        self.rows = rows
        self.opened: list[str] = []
        self.fail_on: str | None = None

    def __call__(self, resource, cache_dir):
        self.opened.append(resource)
        shard = resource.removeprefix("data/").removesuffix(".parquet")
        if shard == self.fail_on:
            raise RuntimeError(f"the download of {shard} failed")
        for row in sorted((r for r in self.rows if r["shard_file"] == shard),
                          key=lambda r: r["row"]):
            yield {"audio": {"bytes": audio_bytes(row)}}


def audio_bytes(row) -> bytes:
    return f"clip:{row['split']}:{row['shard_file']}:{row['row']}".encode()


SHARDS = (("clean", "clean-00001-of-00411"), ("clean", "clean-00000-of-00411"),
          ("unclean", "unclean-00000-of-00332"))
SHARD_SIZES = (3, 4, 3)
#: The walk's clip kinds, position by position; the tenth is outside a 9-row prefix.
KINDS = ("good", "flip", "over", "straddle", "filename", "bad_reference", "broken", "tiny",
         "floor", "good")
PREFIX = 9


def make_clip(kind: str) -> Clip:
    ident = dict(GOOD_IDENT)
    clip = {"good": good, "flip": flip, "broken": broken, "tiny": tiny}.get(kind, Clip)()
    if kind == "over":
        clip.duration_s = 100.0
    elif kind == "straddle":
        ident["straddles"] = True
    elif kind == "filename":
        ident["label_source"] = "filename"
    elif kind == "floor":
        ident["id_floor_ok"] = False
    elif kind == "bad_reference":
        ident["assigned_label"] = "bad:1"
    clip.ident = ident
    return clip


class World:
    """Ten v2 rows over three shards, a schedule, and the fakes, with clip ``i`` the walk's ``i``-th row."""

    def __init__(self):
        rows = [{"split": split, "shard_file": shard, "row": index}
                for (split, shard), size in zip(SHARDS, SHARD_SIZES) for index in range(size)]
        self.schedule = tlog_schedule.Schedule(
            seed="fixture", interleave_width=2, overlay_commit="a" * 40,
            rows_sha256="0" * 64, count=len(rows), shards=SHARDS)
        order = list(tlog_schedule.interleave_order(rows, self.schedule))
        self.clips_by_key = {}
        self.clips = {}
        for position, (row, kind) in enumerate(zip(order, KINDS)):
            clip = make_clip(kind)
            clip.clip_id = position
            self.clips[position] = clip
            self.clips_by_key[tlog_pool.row_key(row)] = clip
            row["duration_s"] = clip.duration_s or clip.samples / 16_000
            row["audio_sha256"] = audio_sha256(audio_bytes(row))
        self.v2_rows = rows
        self.order = order
        self.prefix = order[:PREFIX]
        self.teacher = FakeTeacher(self.clips)
        self.identify = FakeIdentify(self.clips_by_key)
        self.stream = FakeStream(rows)
        self.sealed_keys = {("clean", "clean-99999-of-00411", 0)}
        self.by_audio = {audio_bytes(row): self.clips_by_key[tlog_pool.row_key(row)]
                         for row in rows}

    def load_audio(self, data):
        return self.by_audio[data].audio()

    def kwargs(self, tmp_path: Path, config) -> dict:
        """Every argument of ``run_labels`` but the ones a test varies."""
        return dict(
            v2_rows=self.v2_rows, sealed_keys=self.sealed_keys, schedule=self.schedule,
            n=PREFIX, config=config, decoder=self.teacher, identify=self.identify,
            reference_of=reference_of, stream=self.stream, load_audio=self.load_audio,
            cache_dir=tmp_path / "cache", groups_dir=tmp_path / "groups",
            out_dir=tmp_path / "labels", phonetizer_version="1.0.0", code_commit="b" * 40,
        )

    def decoded_clip_ids(self) -> set[int]:
        return set(self.teacher.whole_calls)

