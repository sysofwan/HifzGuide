"""The 500-clip gate before the full run (``tlog_label_run.gate_report`` / ``gate_sample``; #342 PR b).

Committed before the code and **locked**: later turns may add tests but never weaken or rewrite
these. Architect r9 R3 (gate measures (a), (b), (e)), principal r4 (measures (h), (i)) and the brief's
PR-b changelog. The gate labels a ``fresh.look`` sample twice -- once with the real window agreement and
once with an all-agree ``agreed_classes`` (``tlog_flip.agreed_classes(T, [(0, whole)])``, the same real
``flipped`` in both) -- and reports what the agreement rule cost, then stops the run when a rail trips.
No label set is written.

``gate_sample(rows, *, size=GATE_SIZE) -> list[dict]``: the fresh-look rows the run could label -- split
``clean``, an ``assigned_label``, not ``straddles``, ``label_source`` ``both`` or ``identified`` (never
``filename``), ``id_floor_ok`` true -- ranked by ``tlog_pool.sample_rows`` under the salt
``GATE_SALT = "tlog-fresh-2026-11:labeller-gate"``: ``GATE_SIZE`` is 500.

``gate_report(clips, *, decoder, identify, reference_of, config, trainer_pass) -> dict`` takes
``(row, samples)`` pairs and returns a JSON-serialisable report:

* ``clips``: ``{"labelled": n}``; ``rule_counts``: :func:`tlog_labels.rule_counts` of the real records.
* clips with no training window (under 1 s) are reported **apart** under ``short_clips`` --
  ``{"clips", "sukun_candidate_frames", "sukun_kept_frames"}`` -- and enter no share or rate below.
* ``sukun`` and ``blank``: ``{"candidate_frames", "kept_frames", "lost_share", "ci"}``: the frames the
  all-agree run labelled, the frames the real run kept, their lost share (``None`` with no candidate)
  and a seeded item-clustered bootstrap interval ``[low, high]`` (deterministic for equal input).
* ``flip``: ``{"words", "flipped", "rate"}``; ``sub``: ``{"ops", "no_window_spike", "share"}`` from the
  records' ``[index, "sub", outcome]`` sites.
* ``parity`` (measure (i)): for the first ``PARITY_CLIPS`` (8) labelled clips that have windows,
  ``trainer_pass(window)`` -- the trainer's teacher argmax per window row, called once per window with the
  window ``decoder`` saw -- is compared with the labeller's own grading-fold argmax, row by row; rows past
  the clip's frames are padding and are not compared: ``{"clips", "frames", "mismatched_frames"}``.
* ``stop_reasons``: sorted names of the tripped rails: ``sukun_lost_share`` / ``blank_lost_share`` /
  ``sub_lost_share`` above ``STOP_SHARE`` (0.20), ``flip_rate`` above ``STOP_FLIP_RATE`` (0.30),
  ``window_parity`` on any mismatched frame. ``rails_tripped(*, sukun_lost, sukun_candidates,
  blank_lost, blank_candidates, sub_lost, sub_ops, flipped, words, mismatched) -> list[str]`` is
  that rule on plain counts: a rail trips only strictly above its value, and a share with no
  denominator never trips.
"""

from __future__ import annotations

import json

import pytest

from tadabur import tlog_pool
from tadabur.phoneme_vocab import fold_to_grading
from training import tlog_label_run as run
from training import tlog_label_run_fixtures as fx
from training import tlog_labels

CONFIG = run.RunConfig(unsure_margin=1.0, max_sukun_frames=2, hop_samples=fx.HOP,
                       d_max_seconds=fx.D_MAX)


class Gate:
    """``(row, samples)`` pairs over ``clips``, and everything ``gate_report`` takes."""

    def __init__(self, *clips):
        self.clips = {}
        self.rows = []
        by_key = {}
        for index, clip in enumerate(clips):
            clip.clip_id = index
            self.clips[index] = clip
            row = {"split": "clean", "shard_file": "clean-00000-of-00411", "row": index,
                   "audio_sha256": "ab" * 32, "duration_s": clip.samples / 16_000}
            self.rows.append(row)
            by_key[tlog_pool.row_key(row)] = clip
        self.teacher = fx.FakeTeacher(self.clips)
        self.identify = fx.FakeIdentify(by_key)
        self.trainer_windows = []
        self.tamper = lambda start, argmax: argmax

    def trainer_pass(self, window):
        self.trainer_windows.append(window.copy())
        reference = fx.FakeTeacher(self.clips)
        argmax = fold_to_grading(reference.span_log_posteriors([window])[0]).argmax(axis=-1)
        start = int(window[0]) % fx.CLIP_STRIDE
        return self.tamper(start, argmax.copy())

    def report(self):
        clips = [(row, self.clips[row["row"]].audio()) for row in self.rows]
        return run.gate_report(clips, decoder=self.teacher, identify=self.identify,
                               reference_of=fx.reference_of, config=CONFIG,
                               trainer_pass=self.trainer_pass)


# --- the sample ---------------------------------------------------------------------------------------


def _look_rows():
    rows = []
    for index in range(60):
        rows.append({
            "split": "clean" if index % 5 else "unclean", "shard_file": f"s{index // 10}",
            "row": index, "assigned_label": f"112:{index % 4 + 1}", "straddles": index % 7 == 0,
            "label_source": ("both", "identified", "filename", "none")[index % 4],
            "id_floor_ok": index % 6 != 0})
    return rows


def _eligible(rows):
    return [row for row in rows if row["split"] == "clean" and row["assigned_label"]
            and not row["straddles"] and row["label_source"] in ("both", "identified")
            and row["id_floor_ok"]]


def test_the_gate_constants_are_the_ones_the_rulings_name():
    assert run.GATE_SIZE == 500
    assert run.GATE_SALT == "tlog-fresh-2026-11:labeller-gate"
    assert (run.STOP_SHARE, run.STOP_FLIP_RATE, run.PARITY_CLIPS) == (0.20, 0.30, 8)


def test_the_sample_is_the_salted_ranking_of_the_clean_identified_rows():
    rows = _look_rows()
    eligible = _eligible(rows)
    assert 10 < len(eligible) < len(rows)

    sample = run.gate_sample(rows, size=10)

    assert sample == tlog_pool.sample_rows(eligible, count=10, salt=run.GATE_SALT)


def test_the_sample_does_not_depend_on_the_order_of_the_rows():
    rows = _look_rows()

    assert run.gate_sample(list(reversed(rows)), size=10) == run.gate_sample(rows, size=10)


def test_a_sample_larger_than_the_population_is_the_whole_population():
    rows = _look_rows()

    assert len(run.gate_sample(rows)) == len(_eligible(rows))


# --- the measures -------------------------------------------------------------------------------------


def test_the_agreement_rules_cost_is_the_share_of_all_agree_frames_the_windows_rejected():
    report = Gate(fx.good(), fx.flip()).report()

    # all-agree labels sukun 69-70 on both clips; the real windows reject frame 69 of the first
    assert report["sukun"]["candidate_frames"] == 4 and report["sukun"]["kept_frames"] == 3
    assert report["sukun"]["lost_share"] == 0.25
    assert report["blank"]["candidate_frames"] == 4 and report["blank"]["kept_frames"] == 4
    assert report["blank"]["lost_share"] == 0.0
    assert report["clips"] == {"labelled": 2}


def test_the_flip_rate_counts_words_in_clips_that_have_windows():
    report = Gate(fx.good(), fx.flip()).report()

    assert report["flip"] == {"words": 4, "flipped": 1, "rate": 0.25}


def test_the_bootstrap_interval_is_ordered_inside_zero_one_and_repeatable():
    first = Gate(fx.good(), fx.flip()).report()["sukun"]["ci"]
    second = Gate(fx.good(), fx.flip()).report()["sukun"]["ci"]

    assert first == second
    assert 0.0 <= first[0] <= first[1] <= 1.0


def test_a_clip_under_one_second_is_reported_apart_and_enters_no_share():
    report = Gate(fx.good(), fx.flip(), fx.short()).report()

    assert report["short_clips"] == {"clips": 1, "sukun_candidate_frames": 2,
                                     "sukun_kept_frames": 0}
    assert report["sukun"]["candidate_frames"] == 4 and report["sukun"]["lost_share"] == 0.25
    assert report["flip"]["words"] == 4
    assert report["clips"] == {"labelled": 3}


def test_a_report_with_no_candidate_frames_has_no_share():
    report = Gate(fx.make_clip("tiny")).report()

    assert report["sukun"]["candidate_frames"] == 0 and report["sukun"]["lost_share"] is None
    assert report["clips"] == {"labelled": 0}
    assert report["rule_counts"]["skipped"] == {"too_few_frames": 1}


def test_the_rule_counts_are_those_of_the_real_records():
    report = Gate(fx.good(), fx.flip(), fx.make_clip("straddle")).report()

    assert report["rule_counts"]["words"] == {"agree": 4}
    assert report["rule_counts"]["skipped"] == {"not_identified": 1}


def test_a_substitution_whose_spike_the_windows_do_not_hear_is_counted_as_lost():
    kept = Gate(fx.substitution(window_hears_spike=True)).report()
    lost = Gate(fx.substitution(window_hears_spike=False)).report()

    assert kept["sub"] == {"ops": 1, "no_window_spike": 0, "share": 0.0}
    assert lost["sub"] == {"ops": 1, "no_window_spike": 1, "share": 1.0}


def test_the_report_is_json_serialisable():
    json.dumps(Gate(fx.good(), fx.flip(), fx.short()).report())


# --- the rails ----------------------------------------------------------------------------------------


def test_a_sukun_loss_above_a_fifth_stops_the_run():
    assert Gate(fx.good(), fx.flip()).report()["stop_reasons"] == ["sukun_lost_share"]


def test_a_gate_inside_every_rail_does_not_stop():
    kept = fx.substitution(window_hears_spike=True)
    report = Gate(fx.flip(), kept, fx.substitution(window_hears_spike=True)).report()

    assert report["flip"]["rate"] == 0.25 and report["stop_reasons"] == []


def test_a_flip_rate_above_thirty_percent_stops_the_run():
    report = Gate(fx.flip(), fx.flip(), fx.substitution(window_hears_spike=True)).report()

    assert report["flip"] == {"words": 5, "flipped": 2, "rate": 0.4}
    assert report["stop_reasons"] == ["flip_rate"]


def test_a_lost_substitution_share_above_a_fifth_stops_the_run():
    report = Gate(fx.substitution(window_hears_spike=False)).report()

    assert "sub_lost_share" in report["stop_reasons"]


def test_an_exactly_at_the_rail_value_does_not_trip_it():
    # 1 of 5 sukun frames lost is exactly 0.20: the rail is "above"
    assert run.STOP_SHARE == 0.20
    assert run.rails_tripped(sukun_lost=1, sukun_candidates=5, blank_lost=0, blank_candidates=4,
                             sub_lost=0, sub_ops=0, flipped=0, words=10, mismatched=0) == []
    assert run.rails_tripped(sukun_lost=2, sukun_candidates=9, blank_lost=0, blank_candidates=4,
                             sub_lost=0, sub_ops=0, flipped=0, words=10, mismatched=0) == [
        "sukun_lost_share"]


# --- window-logit parity (measure (i)) -----------------------------------------------------------------


def test_the_trainer_pass_is_asked_for_each_window_the_labeller_decoded():
    gate = Gate(fx.good())

    gate.report()

    assert len(gate.trainer_windows) == 2
    for asked, decoded in zip(gate.trainer_windows, gate.teacher.window_calls):
        assert (asked == decoded).all()


def test_matching_window_passes_have_no_mismatched_frames_and_padding_is_not_compared():
    report = Gate(fx.good(), fx.flip()).report()

    # per clip: window 1 holds 125 clip frames, window 2 holds frames 64-174 (111 rows)
    assert report["parity"] == {"clips": 2, "frames": 2 * (125 + 111), "mismatched_frames": 0}


def test_a_differing_window_row_is_counted_and_stops_the_run():
    gate = Gate(fx.good(), fx.flip())

    def tamper(start, argmax):
        if start == 0:
            argmax[3:5] = (argmax[3:5] + 1) % 43
        return argmax

    gate.tamper = tamper
    report = gate.report()

    assert report["parity"]["mismatched_frames"] == 4  # two rows, two clips
    assert "window_parity" in report["stop_reasons"]


def test_a_difference_in_padding_rows_is_not_a_mismatch():
    gate = Gate(fx.good())

    def tamper(start, argmax):
        if start == fx.SECOND_WINDOW:
            argmax[120] = (argmax[120] + 1) % 43  # clip frame 184 of a 175-frame clip
        return argmax

    gate.tamper = tamper

    assert gate.report()["parity"]["mismatched_frames"] == 0


def test_parity_covers_the_first_eight_clips_with_windows_only():
    gate = Gate(fx.short(), *[fx.good() for _ in range(10)])

    report = gate.report()

    assert report["parity"]["clips"] == run.PARITY_CLIPS == 8
    assert len(gate.trainer_windows) == 8 * 2
