"""The frame-id streams a 44-class head is read at, from one set of logits (#361).

``frame_id_streams`` is the pure, torch-free half of the four-stream decode (architect r25): from
one ``[T, 44]`` logits row it returns the primary two-step ids at ``tau_s``, the ids at each
reported threshold, and the **sukun-stripped** ids -- the primary with every sukun frame read as
blank. Each is what ``student_frame_ids`` gives at that one threshold, so a stream cannot differ
from a decoder built for it alone. The strip is at frame level and is derived from the primary
ids, never from a second decode at ``FOLD_ONLY_TAU_S``: the guard refuses that value for an arm.

Locked: later turns may add tests but never weaken or rewrite these.
"""

from __future__ import annotations

import numpy as np
import pytest

from tadabur import phoneme_vocab
from tadabur.phoneme_vocab import (
    FOLD_ONLY_TAU_S,
    NUM_STUDENT_CLASSES,
    PHONEME_PAD_ID,
    SUKUN_ID,
    fold_to_teacher,
    frame_id_streams,
    student_frame_ids,
)

BA, TA = 2, 3


def gated_logits(*frames: int | float) -> np.ndarray:
    """``[T, 44]`` logits: an int is a confident token, a float is a blank-winning frame whose
    sukun gate ``sigmoid(z_sukun - z_blank)`` is exactly that float."""
    logits = np.full((len(frames), NUM_STUDENT_CLASSES), -30.0)
    for step, frame in enumerate(frames):
        if isinstance(frame, int):
            logits[step, frame] = 10.0
        else:
            logits[step, PHONEME_PAD_ID] = 0.0
            logits[step, SUKUN_ID] = np.log(frame / (1.0 - frame))
    return logits


def random_logits(seed: int, steps: int = 300) -> np.ndarray:
    """Logits where blank, sukun and letters all win some frames, and sukun's gate spreads."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 2.0, (steps, NUM_STUDENT_CLASSES))
    logits[:, PHONEME_PAD_ID] += 4.0
    logits[:, SUKUN_ID] = logits[:, PHONEME_PAD_ID] + rng.normal(0.0, 2.0, steps)
    return logits


def test_the_fold_only_threshold_never_promotes_a_frame():
    """The gate is at most 1.0 and promotion is strict, so 1.0 reads every frame as the fold does."""
    assert FOLD_ONLY_TAU_S == 1.0
    logits = random_logits(0)
    logits[:5, SUKUN_ID] = logits[:5, PHONEME_PAD_ID] + 60.0  # gate underflows to exactly 1.0
    fold_ids = fold_to_teacher(logits).argmax(axis=-1)

    assert np.array_equal(student_frame_ids(logits, tau_s=FOLD_ONLY_TAU_S), fold_ids)


def test_a_gate_that_dips_gives_one_sukun_at_0_1_two_at_0_5_and_none_at_0_9():
    """Gates .6 .3 .6: a blank between two sukun frames separates them, so no stream is another's filter."""
    logits = gated_logits(BA, 0.6, 0.3, 0.6, TA)

    streams = frame_id_streams(logits, tau_s=0.5, reported=(0.1, 0.9))

    assert streams["primary"].tolist() == [BA, SUKUN_ID, PHONEME_PAD_ID, SUKUN_ID, TA]
    assert streams["reported"][0.1].tolist() == [BA, SUKUN_ID, SUKUN_ID, SUKUN_ID, TA]
    assert streams["reported"][0.9].tolist() == [BA, 0, 0, 0, TA]
    assert streams["stripped"].tolist() == [BA, 0, 0, 0, TA]


def test_every_stream_is_the_decode_at_its_one_threshold():
    logits = random_logits(1)

    streams = frame_id_streams(logits, tau_s=0.5, reported=(0.1, 0.9))

    assert np.array_equal(streams["primary"], student_frame_ids(logits, tau_s=0.5))
    assert set(streams["reported"]) == {0.1, 0.9}
    for tau in (0.1, 0.9):
        assert np.array_equal(streams["reported"][tau], student_frame_ids(logits, tau_s=tau))
    # the streams must differ, or this test would pass for a helper that ignored its thresholds
    assert (streams["reported"][0.1] == SUKUN_ID).sum() > (streams["primary"] == SUKUN_ID).sum()
    assert (streams["primary"] == SUKUN_ID).sum() > (streams["reported"][0.9] == SUKUN_ID).sum() > 0


def test_the_stripped_stream_is_the_primary_with_sukun_read_as_blank():
    logits = random_logits(2)

    streams = frame_id_streams(logits, tau_s=0.5, reported=(0.1, 0.9))

    primary = streams["primary"]
    assert (primary == SUKUN_ID).any()
    assert np.array_equal(streams["stripped"], np.where(primary == SUKUN_ID, PHONEME_PAD_ID, primary))
    # ... which is the fold's own argmax: the 43-class decode (PRD user story 24)
    assert np.array_equal(streams["stripped"], fold_to_teacher(logits).argmax(axis=-1))
    assert np.array_equal(streams["stripped"], student_frame_ids(logits, tau_s=FOLD_ONLY_TAU_S))


def test_the_stripped_stream_is_derived_not_decoded_at_the_fold_only_threshold(monkeypatch):
    """An evaluation-set decode of an arm at 1.0 is refused by the guard, so no stream may need it."""
    taus: list[float] = []
    real = phoneme_vocab.student_frame_ids

    def spy(logits, *, tau_s):
        taus.append(tau_s)
        return real(logits, tau_s=tau_s)

    monkeypatch.setattr(phoneme_vocab, "student_frame_ids", spy)

    frame_id_streams(random_logits(3), tau_s=0.5, reported=(0.1, 0.9))

    assert FOLD_ONLY_TAU_S not in taus
    assert set(taus) <= {0.5, 0.1, 0.9}


def test_a_head_that_is_not_44_class_is_refused():
    with pytest.raises(ValueError, match="44"):
        frame_id_streams(np.zeros((5, 43)), tau_s=0.5, reported=(0.1, 0.9))
