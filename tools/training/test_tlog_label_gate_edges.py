"""The self-check r3 fixes: the (h2) population reads the labeller's own rule, a skipped item
contributes no flip causes, and the lost-op classifier's remaining causes are pinned.

Unlocked and additive to ``test_tlog_label_gate_pairs.py`` (which stays as committed).
"""

from __future__ import annotations

from tadabur.phoneme_vocab import PHONEME_CHAR_TO_ID, SUKUN_CHAR
from training import tlog_label_run_fixtures as fx
from training import tlog_labeller as tl
from training.test_tlog_labeller import B, N, DAMMA, FATHA, _mix
from training.test_tlog_label_gate_pairs import PairGate

FATHA_ID = PHONEME_CHAR_TO_ID[FATHA]


# --- (h2) eligibility is the labeller's rule, not an all-sub_* op set --------------------------


def _mixed_substitution_and_omission():
    """``بَنُ`` heard ``بُ ن``: one word with a substitution and an omitted haraka."""
    clip = fx.substitution(window_hears_spike=True)
    clip.content = ["_", B, _mix(DAMMA, FATHA), "_", N, _mix("_", DAMMA), "_"]
    clip.edits = {}
    return clip


def test_a_substitution_beside_an_omitted_haraka_is_counted_in_all_ops():
    gate = PairGate(_mixed_substitution_and_omission())

    report = gate.report()

    assert gate.record()["words"][0]["ops"] == [
        ["sub_haraka", 1, FATHA, DAMMA], ["omit_haraka", 3, DAMMA, ""]]
    assert report["rule_counts"]["words"] == {"unsure": 1}
    assert report["sub_all"]["by_kind"] == {"sub_haraka": {"ops": 1, "no_window_spike": 0}}
    assert report["sub_all"]["share"] == 0.0


# --- a skipped item's alignment is not a flip population ---------------------------------------


def _sukun_char_reference(ident):
    return "بَ" + SUKUN_CHAR + "نُ", [0, 5], []


def test_a_skipped_item_contributes_no_flip_causes(monkeypatch):
    clip = fx.substitution(window_hears_spike=True)
    clip.content = ["_", B, _mix(DAMMA, FATHA), "_", N, DAMMA, "_"]
    clip.edits = {fx.SECOND_WINDOW: {66: "_"}}  # this window flips the word
    monkeypatch.setattr(fx, "reference_of", _sukun_char_reference)
    gate = PairGate(clip)

    report = gate.report()

    assert gate.record()["skip_reason"] == "sukun_char_in_reference"
    assert report["flip"] == {"words": 0, "flipped": 0, "rate": None}
    assert report["flip_causes"] == {
        "flipped_words": 0, "harakat_soft": 0, "length": 0, "other": 0}


# --- the lost-op causes the gate harness cannot produce ----------------------------------------


def test_a_sub_op_no_window_covers_is_an_uncovered_loss():
    outcome = tl.sub_op_outcomes(
        [["sub_haraka", 0, FATHA, DAMMA]], (0, 10), [(4, 4)], {0: 0},
        [frozenset()] * 10)[0]

    assert (outcome.frames, outcome.cause) == ((), "uncovered")


def test_a_sub_op_whose_frames_a_nearer_op_owns_is_a_neighbour_loss():
    # Two ops on one anchor span: the earlier op owns every frame, so the later one loses it
    # although the frame passed the pair rule. Real CTC label spans never overlap; this pins
    # the ownership tie-break and the documented cause order directly.
    outcomes = tl.sub_op_outcomes(
        [["sub_haraka", 0, FATHA, DAMMA], ["sub_haraka", 1, FATHA, DAMMA]],
        (0, 10), [(4, 4), (4, 4)], {0: 0, 1: 1}, [frozenset({FATHA_ID})] * 10)

    assert [outcome.cause for outcome in outcomes] == [None, "neighbour"]
    assert outcomes[1].frames == ()
