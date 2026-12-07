"""One clip through the real-run driver: ``tlog_label_run.label_clip`` (#342 labeller-run, PR b).

Committed before the code and **locked**: later turns may add tests but never weaken or rewrite
these. Architect r9 R2/R3/R5 and the brief's 2026-12-06 PR-b changelog. The driver lives in
``training/tlog_label_run.py``; this file pins what one clip becomes, on the synthetic world of
``tlog_label_run_fixtures`` (a fake teacher, a fake identifier, no GPU, no network).

``RunConfig(unsure_margin, max_sukun_frames, hop_samples, d_max_seconds)`` is a frozen dataclass with
**no defaults**: the first two are tuned and owner-approved after the gate, the hop is the arm's (2.56 s
= 40_960), D_max the pinned decode limit.

``label_clip(row, samples, *, decoder, identify, reference_of, config) -> record`` returns a
``tlog-labels/1`` record (``tlog_labels.validate_record`` passes) for every clip -- labelled or skipped,
never raising for a bad clip:

* ``row`` is the v2 row (``split``, ``shard_file``, ``row``, ``audio_sha256``, ``duration_s``); a row
  longer than ``d_max_seconds`` is skipped ``not_identified`` before any decoder call.
* ``decoder.decode_spans([samples])[0]`` is the whole-clip text handed to ``identify(row, text)``,
  which returns the #337 identification facts (``assigned_label``, ``word_from``, ``word_to``,
  ``straddles``, ``id_floor_ok``, ``label_source``). Skipped ``not_identified`` -- before any window
  pass -- when ``identify`` raises ``ValueError``, the clip ``straddles``, has no label, its
  ``id_floor_ok`` is not true, or its ``label_source`` is ``filename`` (a filename ayah is never a
  fallback). ``reference_of(facts) -> (reference, offsets, tanween)`` raising ``ValueError``,
  ``KeyError`` or ``IndexError`` (``UnphraseableRow`` is a ``ValueError``) is ``phonetizer_fallback``.
* the whole-clip posteriors are ``decoder.span_log_posteriors([samples])[0]``; the window passes are
  ``decoder.span_log_posteriors`` of the trainer's own windows, literally
  ``distill_stream.cut_window(samples, start)`` for each ``tlog_flip.window_starts(len(samples), hop)``.
* ``flipped`` is ``tlog_flip.flipped_words``, ``agreed_classes`` is ``tlog_flip.agreed_classes``; a
  ``ValueError`` from either that is not an alignment failure is a numerically broken window pass and
  the record is skipped ``broken_window_pass`` (a declared skip reason). A reference the posteriors
  cannot align is the labeller's own ``too_few_frames``, not a broken pass.
* a labelled record's ``span`` is ``{"assigned_label", "word_from", "word_to"}`` of the identification.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from tadabur.phoneme_vocab import SUKUN_ID
from training import tlog_labels
from training import tlog_label_run as run
from training import tlog_label_run_fixtures as fx
from training.distill_stream import cut_window
from training.tlog_labels import lattice_frames

CONFIG = run.RunConfig(unsure_margin=1.0, max_sukun_frames=2, hop_samples=fx.HOP,
                       d_max_seconds=fx.D_MAX)
NO_TERMS = {"sub": [], "sukun": [], "blank": []}


class Case:
    """One clip with its own teacher and identifier, so call logs are per case."""

    def __init__(self, clip, *, identify=None):
        clip.clip_id = 3
        self.clip = clip
        self.row = {"split": "clean", "shard_file": "clean-00000-of-00411", "row": 5,
                    "audio_sha256": "ab" * 32,
                    "duration_s": clip.duration_s or clip.samples / 16_000}
        self.teacher = fx.FakeTeacher({3: clip})
        self.identify = identify or fx.FakeIdentify({("clean", "clean-00000-of-00411", 5): clip})

    def label(self, **overrides):
        arguments = dict(decoder=self.teacher, identify=self.identify,
                         reference_of=fx.reference_of, config=CONFIG)
        arguments.update(overrides)
        record = run.label_clip(self.row, self.clip.audio(), **arguments)
        tlog_labels.validate_record(record)
        return record


def _skipped(record, reason):
    assert (record["status"], record["skip_reason"]) == ("skipped", reason)
    assert record["words"] == [] and record["terms"] == NO_TERMS


# --- the config -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["unsure_margin", "max_sukun_frames", "hop_samples", "d_max_seconds"])
def test_every_run_parameter_is_required(name):
    field = next(f for f in dataclasses.fields(run.RunConfig) if f.name == name)

    assert field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING
    assert run.RunConfig.__dataclass_params__.frozen


def test_a_broken_window_pass_is_a_declared_skip_reason():
    assert "broken_window_pass" in tlog_labels.SKIP_REASONS


# --- a labelled clip ----------------------------------------------------------------------------------


def test_a_good_clip_is_labelled_with_the_agreement_filtered_sukun_terms():
    case = Case(fx.good())

    record = case.label()

    assert record["status"] == "labelled" and record["skip_reason"] is None
    # window 2 hears a consonant at frame 69, the first sukun candidate: only frame 70 survives
    assert record["terms"] == {"sub": [], "sukun": [[70, 1, SUKUN_ID]],
                               "blank": [[66, 1, 0], [71, 1, 0]]}
    assert [word["rule"] for word in record["words"]] == ["agree", "agree"]
    assert [word["flipped"] for word in record["words"]] == [False, False]


def test_a_labelled_record_carries_the_rows_identity_the_reference_and_the_span():
    case = Case(fx.good())

    record = case.label()

    assert record["key"] == {"split": "clean", "shard_file": "clean-00000-of-00411", "row": 5}
    assert record["audio_sha256"] == "ab" * 32
    assert record["samples"] == fx.LONG and record["frames"] == lattice_frames(fx.LONG) == 175
    assert (record["reference"], record["offsets"], record["pauses"]) == (
        fx.REFERENCE, fx.OFFSETS, [])
    assert record["span"] == {"assigned_label": "112:1", "word_from": 1, "word_to": 2}


def test_a_word_a_training_window_hears_differently_is_flipped():
    record = Case(fx.flip()).label()

    assert [word["flipped"] for word in record["words"]] == [False, True]
    assert record["terms"]["sukun"] == [[69, 2, SUKUN_ID]]


def test_the_window_passes_are_the_trainers_own_cut_and_padded_windows():
    case = Case(fx.good())

    case.label()

    audio = case.clip.audio()
    expected = [cut_window(audio, start) for start in (0, fx.SECOND_WINDOW)]
    assert len(case.teacher.window_calls) == 2
    for got, want in zip(case.teacher.window_calls, expected):
        assert got.shape == (fx.WINDOW_SAMPLES,)
        assert np.array_equal(got, want)


def test_the_identifier_gets_the_row_and_the_whole_clip_text():
    case = Case(fx.good())

    case.label()

    assert case.identify.calls == [(("clean", "clean-00000-of-00411", 5), "text-3")]


def test_a_clip_shorter_than_one_second_is_labelled_with_no_window_agreement():
    case = Case(fx.short())

    record = case.label()

    assert record["status"] == "labelled"
    assert case.teacher.window_calls == []
    assert record["terms"] == NO_TERMS
    assert record["words"][0]["sites"] == [[2, "wasl_final", "no_window_agreement"]]
    assert [word["flipped"] for word in record["words"]] == [False, False]


# --- clips that cannot be labelled: counted skips -----------------------------------------------------


def test_a_row_over_d_max_is_skipped_before_any_decoder_call():
    case = Case(fx.make_clip("over"))

    _skipped(case.label(), "not_identified")

    assert case.teacher.whole_calls == [] and case.teacher.window_calls == []
    assert case.identify.calls == []


@pytest.mark.parametrize("kind", ["straddle", "filename", "floor"])
def test_an_identification_that_does_not_place_the_clip_is_not_identified_and_costs_no_window(kind):
    case = Case(fx.make_clip(kind))

    _skipped(case.label(), "not_identified")

    assert case.teacher.window_calls == []


def test_a_clip_with_no_assigned_label_is_not_identified():
    clip = fx.good()
    clip.ident = {**clip.ident, "assigned_label": None, "word_from": None, "word_to": None,
                  "label_source": "none"}

    _skipped(Case(clip).label(), "not_identified")


def test_an_identification_that_raises_costs_the_clip_not_the_run():
    def refusing(row, spans):
        raise ValueError("not an ayah of this database")

    _skipped(Case(fx.good(), identify=refusing).label(), "not_identified")


@pytest.mark.parametrize("error", [ValueError("x"), KeyError("x"), IndexError("x")])
def test_a_reference_the_phonetizer_refuses_is_a_phonetizer_fallback(error):
    case = Case(fx.good())

    def refusing(ident):
        raise error

    _skipped(case.label(reference_of=refusing), "phonetizer_fallback")
    assert case.teacher.window_calls == []


def test_an_unphraseable_identified_row_is_a_phonetizer_fallback():
    _skipped(Case(fx.make_clip("bad_reference")).label(), "phonetizer_fallback")


def test_a_numerically_broken_window_pass_skips_the_clip_as_broken_window_pass():
    _skipped(Case(fx.broken()).label(), "broken_window_pass")


def test_a_reference_the_frames_cannot_hold_is_the_labellers_too_few_frames_not_a_broken_pass():
    _skipped(Case(fx.tiny()).label(), "too_few_frames")


def test_a_skipped_record_still_names_the_clips_frames_and_samples():
    record = Case(fx.tiny()).label()

    assert record["samples"] == fx.TINY_SAMPLES
    assert record["frames"] == lattice_frames(fx.TINY_SAMPLES) == 3
    assert record["key"] == {"split": "clean", "shard_file": "clean-00000-of-00411", "row": 5}
