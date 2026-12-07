"""The ``tlog-labels/1`` record format: validation, shards, windows and the loss adapter (#342).

``training.tlog_labels`` owns what the labeller (:mod:`training.tlog_labeller`) writes and
the clean-tlog arms (#346) read. It replaces #355's provisional ``labels[T]`` + ``mask[T]``
fixture format: that pair is now only the in-memory view :func:`window_labels` returns.

* ``FORMAT == "tlog-labels/1"``; ``TERMS == ("sub", "sukun", "blank")`` (no ``omit``: the owner's
  omission rule is global, ADR 0014 §5); ``ARM_TERMS`` maps each arm to the terms it trains;
  ``SKIP_REASONS`` are the reasons an item is written but not labelled.
* A **record** is one clip, a ``dict`` with exactly ``key`` (``{split, shard_file, row}``),
  ``audio_sha256``, ``status`` (``"labelled"``/``"skipped"``), ``skip_reason``, ``frames`` (T on
  the clip's 640-sample lattice), ``samples`` (the clip's sample count), ``reference``,
  ``offsets``, ``pauses``, ``span``, ``words`` and
  ``terms`` (``{sub, sukun, blank}`` -> maximal ``[start_frame, n_frames, class_id]`` runs).
  ``make_record(key, audio_sha256, body, *, reference, offsets, pauses, span, samples)`` builds
  one from the engine's body; ``skipped_record(key, audio_sha256, *, frames, samples, reason)``
  one for an item the engine never saw (``phonetizer_fallback``, ``not_identified``).
  ``validate_record`` raises ``ValueError`` on a record that breaks an invariant.
* A **shard** is gzipped JSON lines, one record per clip in strictly increasing ``key["row"]``:
  ``write_label_shard(records, path)`` and the streaming ``read_label_shard(path)`` generator,
  both validating every record.
* ``window_labels(record, start_sample, n_frames, terms) -> (labels int64[n], mask bool[n])``
  cuts a training window by sample: window frame ``k`` takes the clip frame holding its centre
  ``start_sample + 640 k + 320``; frames of a term not in ``terms``, unlabelled frames and the
  padding past the clip are ``IGNORE_INDEX`` under a False mask bit.
"""

from __future__ import annotations

import gzip
import json

import numpy as np
import pytest

from tadabur.phoneme_vocab import NUM_STUDENT_CLASSES, PHONEME_CHAR_TO_ID, SUKUN_ID
from training import tlog_labels as tl

FATHA, DAMMA = PHONEME_CHAR_TO_ID["َ"], PHONEME_CHAR_TO_ID["ُ"]
QAF, KAF = PHONEME_CHAR_TO_ID["ق"], PHONEME_CHAR_TO_ID["ك"]
BA = PHONEME_CHAR_TO_ID["ب"]
IGNORE = -100
FRAMES = 400
SPAN = {"surah": 112, "from": "1:1", "to": "1:2"}


def _terms(sub=(), sukun=(), blank=()):
    return {"sub": [list(run) for run in sub], "sukun": [list(run) for run in sukun],
            "blank": [list(run) for run in blank]}


def _body(terms=None, words=(), frames=FRAMES):
    return {"status": "labelled", "skip_reason": None, "frames": frames,
            "words": [dict(word) for word in words], "terms": terms or _terms()}


def _record(row=0, terms=None, words=(), frames=FRAMES, shard_file="clean-00001-of-00411"):
    return tl.make_record(
        {"split": "clean", "shard_file": shard_file, "row": row}, "ab" * 32,
        _body(terms, words, frames), reference="بَنُ", offsets=[0, 2, 4], pauses=[], span=SPAN,
        samples=frames * 640)


def _word(rule, sites=()):
    return {"rule": rule, "margin": 0.0, "flipped": False, "ops": [], "sites": [list(s) for s in sites]}


FULL_TERMS = _terms(sub=[(100, 1, FATHA)], sukun=[(120, 2, SUKUN_ID)], blank=[(130, 3, 0)])


# --- the constants -------------------------------------------------------------------------------


def test_the_format_names_its_version_and_its_three_terms():
    assert tl.FORMAT == "tlog-labels/1"
    assert tl.TERMS == ("sub", "sukun", "blank")


def test_the_arms_take_their_terms_from_one_constant_and_none_trains_an_omission():
    assert tl.ARM_TERMS == {"control": (), "labels": ("sub",), "labels_sukun": ("sub", "sukun", "blank")}
    assert all(set(terms) <= set(tl.TERMS) for terms in tl.ARM_TERMS.values())


def test_the_skip_reasons_are_the_seven_the_label_set_is_total_over():
    assert set(tl.SKIP_REASONS) == {
        "phonetizer_fallback", "no_reference_label", "too_few_frames",
        "nonfinite_margin", "not_identified", "sukun_char_in_reference",
        "broken_window_pass",
    }


# --- records ---------------------------------------------------------------------------------------


def test_a_record_has_exactly_the_documented_fields():
    record = _record(terms=FULL_TERMS)

    assert set(record) == {
        "key", "audio_sha256", "status", "skip_reason", "frames", "samples", "reference",
        "offsets", "pauses", "span", "words", "terms",
    }
    assert (record["status"], record["skip_reason"], record["frames"]) == ("labelled", None, FRAMES)
    assert record["samples"] == FRAMES * 640
    assert record["terms"] == FULL_TERMS and record["span"] == SPAN
    tl.validate_record(record)


def test_a_skipped_engine_body_keeps_its_reference_and_its_reason():
    body = {"status": "skipped", "skip_reason": "too_few_frames", "frames": 2, "words": [], "terms": _terms()}

    record = tl.make_record({"split": "clean", "shard_file": "s", "row": 3}, "cd" * 32, body,
                            reference="بَنُ", offsets=[0, 2, 4], pauses=[], span=SPAN,
                            samples=2 * 640)

    assert (record["status"], record["skip_reason"], record["reference"]) == ("skipped", "too_few_frames", "بَنُ")
    tl.validate_record(record)


@pytest.mark.parametrize("reason", ["phonetizer_fallback", "not_identified"])
def test_an_item_the_engine_never_saw_is_written_as_a_skipped_record(reason):
    record = tl.skipped_record({"split": "clean", "shard_file": "s", "row": 9}, "ef" * 32,
                               frames=57, samples=57 * 640, reason=reason)

    assert (record["status"], record["skip_reason"], record["frames"]) == ("skipped", reason, 57)
    assert (record["words"], record["terms"]) == ([], _terms())
    tl.validate_record(record)


def test_an_undeclared_skip_reason_is_refused():
    with pytest.raises(ValueError):
        tl.skipped_record({"split": "clean", "shard_file": "s", "row": 9}, "ef" * 32,
                          frames=57, samples=57 * 640, reason="because")


# --- the invariants ----------------------------------------------------------------------------------


def _with(**changes):
    record = _record(terms=FULL_TERMS)
    record.update(changes)
    return record


def _with_terms(**terms):
    return _with(terms={**FULL_TERMS, **{name: [list(run) for run in runs] for name, runs in terms.items()}})


BROKEN = {
    "runs overlap across terms": _with_terms(sukun=[(100, 2, SUKUN_ID)]),
    "runs overlap within a term": _with_terms(blank=[(130, 3, 0), (132, 2, 0)]),
    "runs out of order": _with_terms(blank=[(140, 1, 0), (130, 3, 0)]),
    "a run past the clip": _with_terms(blank=[(FRAMES - 1, 2, 0)]),
    "a run of no frames": _with_terms(blank=[(130, 0, 0)]),
    "a negative start": _with_terms(blank=[(-1, 2, 0)]),
    "sukun run with another class": _with_terms(sukun=[(120, 2, 0)]),
    "blank run with another class": _with_terms(blank=[(130, 3, SUKUN_ID)]),
    "sub run on a plain consonant": _with_terms(sub=[(100, 1, BA)]),
    "sub run on sukun": _with_terms(sub=[(100, 1, SUKUN_ID)]),
    "class outside the student vocabulary": _with_terms(sub=[(100, 1, NUM_STUDENT_CLASSES)]),
    "an omit term": _with(terms={**FULL_TERMS, "omit": [[88, 2, FATHA]]}),
    "a missing term": _with(terms={"sub": [], "sukun": []}),
    "an unknown status": _with(status="done"),
    "a labelled record with a skip reason": _with(skip_reason="too_few_frames"),
    "a skipped record with no reason": _with(status="skipped", skip_reason=None, words=[], terms=_terms()),
    "a skipped record with an undeclared reason": _with(status="skipped", skip_reason="why", words=[], terms=_terms()),
    "a skipped record with terms": _with(status="skipped", skip_reason="too_few_frames", words=[]),
    "a skipped record with words": _with(status="skipped", skip_reason="too_few_frames", terms=_terms(), words=[_word("agree")]),
}


@pytest.mark.parametrize("record", BROKEN.values(), ids=BROKEN.keys())
def test_a_record_that_breaks_an_invariant_is_refused(record):
    with pytest.raises(ValueError):
        tl.validate_record(record)


def test_a_missing_field_is_refused():
    record = _record()
    del record["audio_sha256"]

    with pytest.raises(ValueError):
        tl.validate_record(record)


@pytest.mark.parametrize("letter", [FATHA, DAMMA, QAF, KAF])
def test_a_sub_run_may_carry_a_haraka_or_a_soft_pair_letter(letter):
    tl.validate_record(_with_terms(sub=[(100, 1, letter)]))


def test_runs_that_touch_across_terms_are_not_an_overlap():
    tl.validate_record(_with_terms(sukun=[(120, 2, SUKUN_ID)], blank=[(122, 3, 0)]))


# --- shards ----------------------------------------------------------------------------------------


def _shard_records():
    return [
        _record(row=2, terms=FULL_TERMS, words=[_word("unsure"), _word("agree")]),
        _record(row=5),
        tl.skipped_record({"split": "clean", "shard_file": "clean-00001-of-00411", "row": 9},
                          "ef" * 32, frames=57, samples=57 * 640, reason="not_identified"),
    ]


def test_a_shard_round_trips_its_records_in_row_order(tmp_path):
    records = _shard_records()
    path = tmp_path / "labels" / "clean" / "clean-00001-of-00411.jsonl.gz"

    tl.write_label_shard(records, path)

    assert list(tl.read_label_shard(path)) == records


def test_a_shard_is_gzipped_sorted_key_json_lines_with_the_arabic_kept_as_text(tmp_path):
    records = _shard_records()
    path = tmp_path / "shard.jsonl.gz"

    tl.write_label_shard(records, path)

    lines = gzip.decompress(path.read_bytes()).decode("utf-8").splitlines()
    assert lines == [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in records]
    assert "بَنُ" in lines[0]


def test_writing_a_shard_twice_gives_identical_bytes(tmp_path):
    tl.write_label_shard(_shard_records(), tmp_path / "a.jsonl.gz")
    tl.write_label_shard(iter(_shard_records()), tmp_path / "b.jsonl.gz")

    assert (tmp_path / "a.jsonl.gz").read_bytes() == (tmp_path / "b.jsonl.gz").read_bytes()


def test_the_reader_streams_it_is_a_generator(tmp_path):
    import inspect

    tl.write_label_shard(_shard_records(), tmp_path / "s.jsonl.gz")

    assert inspect.isgenerator(tl.read_label_shard(tmp_path / "s.jsonl.gz"))


@pytest.mark.parametrize("rows", [[5, 2], [3, 3]], ids=["descending", "repeated"])
def test_records_must_come_in_strictly_increasing_rows_and_no_shard_is_left_behind(tmp_path, rows):
    path = tmp_path / "s.jsonl.gz"

    with pytest.raises(ValueError):
        tl.write_label_shard([_record(row=row) for row in rows], path)

    assert not path.exists()


def test_the_writer_refuses_an_invalid_record(tmp_path):
    with pytest.raises(ValueError):
        tl.write_label_shard([BROKEN["runs overlap across terms"]], tmp_path / "s.jsonl.gz")


def test_the_reader_refuses_an_invalid_record_it_finds(tmp_path):
    path = tmp_path / "s.jsonl.gz"
    bad = json.dumps(BROKEN["a run past the clip"], sort_keys=True, ensure_ascii=False) + "\n"
    path.write_bytes(gzip.compress(bad.encode("utf-8")))

    with pytest.raises(ValueError):
        list(tl.read_label_shard(path))


# --- cutting a window by sample ---------------------------------------------------------------------


def _window(record, start, n=200, terms=tl.TERMS):
    return tl.window_labels(record, start, n, terms)


def test_a_window_is_a_label_vector_and_a_mask_of_its_length():
    labels, mask = _window(_record(terms=FULL_TERMS), 0)

    assert labels.dtype == np.int64 and mask.dtype == np.bool_
    assert labels.shape == mask.shape == (200,)


def test_a_window_at_the_clip_start_reads_the_clip_frames_as_they_are():
    labels, mask = _window(_record(terms=FULL_TERMS), 0)

    assert np.flatnonzero(mask).tolist() == [100, 120, 121, 130, 131, 132]
    assert labels[100] == FATHA
    assert labels[[120, 121]].tolist() == [SUKUN_ID, SUKUN_ID]
    assert labels[[130, 131, 132]].tolist() == [0, 0, 0]


def test_unlabelled_frames_hold_the_ignore_index_under_a_false_bit():
    labels, mask = _window(_record(terms=FULL_TERMS), 0)

    assert (labels[~mask] == IGNORE).all()


def test_a_window_starting_half_a_frame_in_takes_the_frame_its_centres_fall_in():
    # start 320: window frame k is centred at 640 (k + 1), on the boundary between clip frames
    # k and k + 1, which belongs to the later one
    _, mask = _window(_record(terms=FULL_TERMS), 320)

    assert np.flatnonzero(mask).tolist() == [99, 119, 120, 129, 130, 131]


def test_the_training_hop_of_forty_thousand_samples_shifts_by_sixty_three_frames():
    labels, mask = _window(_record(terms=FULL_TERMS), 40_000, n=125)

    assert np.flatnonzero(mask).tolist() == [37, 57, 58, 67, 68, 69]
    assert labels[37] == FATHA and labels[57] == SUKUN_ID and labels[67] == 0


@pytest.mark.parametrize("start", [0, 320, 640, 40_000, 40_320])
def test_a_one_frame_run_lands_on_exactly_one_window_frame(start):
    record = _record(terms=_terms(sub=[(150, 1, FATHA)]))

    _, mask = _window(record, start, n=200)

    assert mask.sum() == 1


@pytest.mark.parametrize("start", [0, 320, 40_000])
def test_a_window_labels_each_clip_frame_at_most_once(start):
    record = _record(terms=FULL_TERMS)
    labelled_in_the_window = 0
    clip_frames = [100, 120, 121, 130, 131, 132]

    _, mask = _window(record, start, n=400)

    for frame in clip_frames:
        if 0 <= frame - (start + 320) // 640 < 400:
            labelled_in_the_window += 1
    assert mask.sum() == labelled_in_the_window


@pytest.mark.parametrize("terms,frames", [
    (("sub",), [100]),
    (("sukun",), [120, 121]),
    (("sukun", "blank"), [120, 121, 130, 131, 132]),
    ((), []),
], ids=["labels arm", "sukun only", "sukun and blank", "control arm"])
def test_only_the_enabled_terms_are_labelled(terms, frames):
    _, mask = _window(_record(terms=FULL_TERMS), 0, terms=terms)

    assert np.flatnonzero(mask).tolist() == frames


def test_the_arm_term_sets_cut_the_windows_they_name():
    record = _record(terms=FULL_TERMS)

    cut = {arm: np.flatnonzero(_window(record, 0, terms=terms)[1]).tolist()
           for arm, terms in tl.ARM_TERMS.items()}

    assert cut == {"control": [], "labels": [100], "labels_sukun": [100, 120, 121, 130, 131, 132]}


def test_a_window_running_past_the_clip_is_padded_with_unlabelled_frames():
    record = _record(terms=_terms(blank=[(FRAMES - 2, 2, 0)]))

    labels, mask = tl.window_labels(record, 0, FRAMES + 50, tl.TERMS)

    assert np.flatnonzero(mask).tolist() == [FRAMES - 2, FRAMES - 1]
    assert (labels[FRAMES:] == IGNORE).all()


def test_a_skipped_record_labels_nothing():
    record = tl.skipped_record({"split": "clean", "shard_file": "s", "row": 1}, "ef" * 32,
                               frames=FRAMES, samples=FRAMES * 640, reason="not_identified")

    _, mask = _window(record, 0)

    assert not mask.any()


@pytest.mark.parametrize("start", [1, 100, 321, -320])
def test_a_start_that_is_not_a_whole_number_of_half_frames_is_refused(start):
    with pytest.raises(ValueError):
        _window(_record(terms=FULL_TERMS), start)


def test_a_term_that_is_not_one_of_the_three_is_refused():
    with pytest.raises(ValueError):
        _window(_record(terms=FULL_TERMS), 0, terms=("sub", "omit"))


# --- the loss accepts the window ------------------------------------------------------------------------


def test_the_window_is_what_the_sukun_frame_ce_takes():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from training import distill_loss as dl

    assert dl.IGNORE_INDEX == IGNORE
    record = _record(terms=FULL_TERMS)
    labels, mask = _window(record, 40_000, n=125)
    logits = torch.randn(1, 125, NUM_STUDENT_CLASSES, generator=torch.Generator().manual_seed(0))
    labels, mask = torch.from_numpy(labels)[None], torch.from_numpy(mask)[None]

    loss = dl.sukun_frame_ce(logits, labels, mask)

    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(F.cross_entropy(logits[0, mask[0]], labels[0, mask[0]]).item())


def test_a_window_with_nothing_labelled_gives_the_loss_a_finite_zero():
    torch = pytest.importorskip("torch")

    from training import distill_loss as dl

    labels, mask = _window(_record(), 0, n=125)
    logits = torch.randn(1, 125, NUM_STUDENT_CLASSES)

    loss = dl.sukun_frame_ce(logits, torch.from_numpy(labels)[None], torch.from_numpy(mask)[None])
    assert loss.item() == 0.0


# --- regressions: the lattice is the extractor's, not ceil(samples / 640) (reviewer r4 R4.1) --


def test_a_whole_item_clip_uses_the_extractors_lattice_length(tmp_path):
    assert tl.lattice_frames(66_287) == 103
    # An odd fbank count drops its last frame before stacking: 65 040 samples is 202 real
    # feature frames (203 in the padded ``input_features``), so the lattice is 101, not the
    # 102 the padded count produces.
    assert tl.lattice_frames(65_040) == 101

    body = {"status": "labelled", "skip_reason": None, "frames": 103, "words": [],
            "terms": _terms()}
    record = tl.make_record(
        {"split": "clean", "shard_file": "s", "row": 1}, "ef" * 32, body,
        reference="بَن", offsets=[0, 3], pauses=[], span=None, samples=66_287)
    tl.validate_record(record)
    tl.write_label_shard([record], tmp_path / "s.jsonl.gz")
    assert list(tl.read_label_shard(tmp_path / "s.jsonl.gz")) == [record]

    with pytest.raises(ValueError):
        tl.validate_record(dict(record, frames=104))
