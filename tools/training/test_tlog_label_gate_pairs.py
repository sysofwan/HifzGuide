"""The gate after its first run: rail (h2), its splits, the per-item panel table, the flip cause split
(#342 labeller-run, PR c; architect r10 R1-R2, principal r5).

Committed before the code and **locked**: later turns may add tests but never weaken or rewrite these. The
pair predicate itself is pinned in ``test_tlog_flip_pairs.py``; this file pins what the driver does with it
and what ``gate_report`` now says. Every existing key of the report (``sub``, ``flip``, ``panel_margins``'s
``inputs``/``clips``/``margins``) keeps its meaning: the locked gate tests still hold, and everything new
sits under **new keys**.

* The driver hands ``label_item`` the windows' class sets (``tlog_flip.window_class_sets``), so a
  substitution whose windows split between the heard and the reference class keeps its frame in a real
  record, and one whose windows hear blank or a third class does not.
* ``report["sub"]`` stays (h1): the substitution sites of the *unsure* words the run actually labelled.
  ``report["sub_all"]`` is (h2), the rail's population: **every sub op of every eligible word, whatever its
  margin** (a word whose ops are all ``sub_haraka``/``sub_soft`` -- the labeller's ``unsure``/``confident``
  words; an ``ineligible`` or ``omitted`` word's ops are not counted). The snap is a property of the
  mapping, not of the margin. ``sub_all`` is
  ``{"ops", "no_window_spike", "share", "by_kind", "by_cause"}`` where ``by_kind`` is
  ``{op kind: {"ops", "no_window_spike"}}`` (op kinds ``sub_haraka`` / ``sub_soft`` that occur) and
  ``by_cause`` counts the lost ops, keys ``blank`` / ``third_class`` / ``uncovered`` / ``neighbour``, which
  always sum to ``no_window_spike``:
    - the union of the classes the windows covering the op's **anchor frames** (its reference label's
      whole-clip frames) hear: any class other than the op's pair and blank -> ``third_class`` (this wins),
      else blank present -> ``blank``, else no window covers an anchor frame -> ``uncovered``;
    - an op that lost although an anchor frame passed the pair rule -> ``neighbour`` (a nearer op owns it).
* The rail ``sub_lost_share`` trips on (h2)'s share (strictly above ``STOP_SHARE``), not on (h1)'s.
* ``report["flip_causes"]`` (report only, never a rail): ``{"flipped_words", "harakat_soft", "length",
  "other"}`` over the sample's flipped words, summing to ``report["flip"]["flipped"]``. A flipped word's
  cause comes from the first window (in start order) that flipped it, its collapsed decode against the whole
  pass's: equal after merging repeats of one class -> ``length`` (a madd/ghunna run), else equal length
  with every differing position a haraka-for-haraka or soft-pair substitution -> ``harakat_soft``, else
  (an omitted or inserted mark, any other substitution) ``other``.
* ``PanelItem`` gains two optional fields after its four required ones, ``item_id: str = ""`` and
  ``strata: tuple[str, ...] = ()``, which ``read_panel`` fills from the draw's ``item_id`` and ``strata``.
  ``report["panel_margins"]`` gains ``"items"``, one row per panel item in panel order --
  ``{"item_id", "strata", "target_word", "verdict_group", "outcome", "rule", "ops", "margin"}`` where
  ``outcome`` is ``measured`` or the counted reason ``panel_margins`` already uses (``missing``,
  ``not_labelled``, ``reference_mismatch``, ``word_out_of_range``, ``nonfinite_margin``) and the last three
  are ``None`` unless measured -- and the same group table as ``margins`` twice, ``"eligible_differing"``
  (measured words whose rule is ``unsure`` or ``confident``) and ``"agree"`` (rule ``agree``), so the two
  populations are never mixed. ``margins`` still holds every measured word.
"""

from __future__ import annotations

import json

import pytest

from tadabur import tlog_pool
from tadabur.phoneme_vocab import PHONEME_CHAR_TO_ID
from training import tlog_label_run as run
from training import tlog_label_run_fixtures as fx
from training.test_tlog_label_gate import CONFIG, Gate
from training.test_tlog_labeller import B, DAMMA, FATHA, L, N, _firm, _mix

KASRA = "ِ"
FATHA_ID = PHONEME_CHAR_TO_ID[FATHA]
SPIKE = 66  # the substituted haraka's frame in the substitution clips
GROUPS = ("teacher_right", "teacher_wrong", "unclear", "unanswered")


class PairGate(Gate):
    """``Gate`` whose report takes the extra ``gate_report`` arguments, and whose records can be read."""

    def report(self, **extra):
        clips = [(row, self.clips[row["row"]].audio()) for row in self.rows]
        return run.gate_report(clips, decoder=self.teacher, identify=self.identify,
                               reference_of=fx.reference_of, config=CONFIG,
                               trainer_pass=self.trainer_pass, **extra)

    def record(self, index=0):
        row = self.rows[index]
        return run.label_clip(row, self.clips[index].audio(), decoder=self.teacher,
                              identify=self.identify, reference_of=fx.reference_of, config=CONFIG)

    def key(self, index):
        return tlog_pool.row_key(self.rows[index])


def _substitution(window_two=None, window_one=None, *, spec=None):
    """The one-word ``ب َ ن ُ`` clip whose ``َ`` the teacher hears as ``ُ``; the windows' edits are
    ``{clip frame: spec}``. Both windows cover the spike frame (66)."""
    edits = {}
    if window_one:
        edits[0] = window_one
    if window_two:
        edits[fx.SECOND_WINDOW] = window_two
    clip = fx.substitution(window_hears_spike=True)
    clip.content = ["_", B, spec or _mix(DAMMA, FATHA), "_", N, DAMMA, "_"]
    clip.edits = edits
    return clip


def _spaced(edits):
    """A one-word ``ب َ ن ُ`` clip with two blank frames after the haraka, for the flip cause cases."""
    clip = fx.substitution(window_hears_spike=True)
    clip.content = ["_", B, FATHA, "_", "_", N, DAMMA, "_"]
    clip.edits = {fx.SECOND_WINDOW: edits}
    return clip


# --- the driver hands the windows' class sets to the labeller ------------------------------------------


def test_a_substitution_whose_windows_split_between_the_heard_and_the_reference_keeps_its_frame():
    gate = PairGate(_substitution({SPIKE: FATHA}))

    record = gate.record()

    assert record["terms"]["sub"] == [[SPIKE, 1, FATHA_ID]]
    assert record["words"][0]["sites"] == [[1, "sub", "labelled"]]
    assert gate.report()["sub"] == {"ops": 1, "no_window_spike": 0, "share": 0.0}


@pytest.mark.parametrize("spec", ["_", KASRA], ids=["blank", "third-haraka"])
def test_a_substitution_whose_window_hears_anything_outside_the_pair_loses_its_frame(spec):
    gate = PairGate(_substitution({SPIKE: spec}))

    record = gate.record()

    assert record["terms"]["sub"] == []
    assert record["words"][0]["sites"] == [[1, "sub", "sub_no_window_spike"]]


# --- (h2): every eligible sub op, whatever its margin ---------------------------------------------------


def test_the_all_ops_rail_counts_a_kept_split_pair_op_as_kept():
    report = PairGate(_substitution({SPIKE: FATHA})).report()

    assert report["sub_all"] == {
        "ops": 1, "no_window_spike": 0, "share": 0.0,
        "by_kind": {"sub_haraka": {"ops": 1, "no_window_spike": 0}},
        "by_cause": {"blank": 0, "third_class": 0, "uncovered": 0, "neighbour": 0},
    }
    assert "sub_lost_share" not in report["stop_reasons"]


@pytest.mark.parametrize("edits, cause", [
    ({fx.SECOND_WINDOW: {SPIKE: "_"}}, "blank"),
    ({fx.SECOND_WINDOW: {SPIKE: KASRA}}, "third_class"),
    ({0: {SPIKE: "_"}, fx.SECOND_WINDOW: {SPIKE: KASRA}}, "third_class"),
], ids=["blank", "third-class", "third-class-beats-blank"])
def test_a_lost_op_is_counted_under_what_its_windows_heard(edits, cause):
    report = PairGate(_substitution(edits.get(fx.SECOND_WINDOW), edits.get(0))).report()

    sub_all = report["sub_all"]
    assert (sub_all["ops"], sub_all["no_window_spike"], sub_all["share"]) == (1, 1, 1.0)
    assert sub_all["by_kind"] == {"sub_haraka": {"ops": 1, "no_window_spike": 1}}
    assert sub_all["by_cause"][cause] == 1
    assert sum(sub_all["by_cause"].values()) == sub_all["no_window_spike"]


def _confident_shifted():
    """A firm substitution (margin above 1.0, no flip) whose window-2 spike sits one frame later."""
    return _substitution({SPIKE: "_", SPIKE + 1: DAMMA}, spec=_firm(DAMMA, FATHA))


def test_a_confident_words_op_is_in_the_all_ops_population_but_not_in_h1():
    report = PairGate(_confident_shifted()).report()

    assert report["rule_counts"]["words"] == {"confident": 1}
    assert report["sub"] == {"ops": 0, "no_window_spike": 0, "share": None}
    sub_all = report["sub_all"]
    assert (sub_all["ops"], sub_all["no_window_spike"], sub_all["share"]) == (1, 1, 1.0)


def test_the_substitution_rail_reads_the_all_ops_share():
    report = PairGate(_confident_shifted()).report()

    assert report["stop_reasons"] == ["sub_lost_share"]


def test_the_all_ops_share_is_what_the_rail_compares_to_a_fifth():
    kept = [_substitution({SPIKE: FATHA}) for _ in range(4)]
    one_lost_in_five = PairGate(*kept, _confident_shifted()).report()
    two_lost_in_five = PairGate(*kept[:3], _confident_shifted(), _confident_shifted()).report()

    assert one_lost_in_five["sub_all"]["share"] == 0.2
    assert "sub_lost_share" not in one_lost_in_five["stop_reasons"]
    assert two_lost_in_five["sub_all"]["share"] == 0.4
    assert "sub_lost_share" in two_lost_in_five["stop_reasons"]


def test_an_ineligible_words_sub_ops_are_not_in_the_all_ops_population():
    clip = _substitution()
    clip.content = ["_", B, _mix(DAMMA, FATHA), "_", L, DAMMA, "_"]  # ن heard as ل: an `other` op

    report = PairGate(clip).report()

    assert report["rule_counts"]["words"] == {"ineligible": 1}
    assert report["sub_all"]["ops"] == 0 and report["sub_all"]["share"] is None


def test_a_gate_with_no_substitution_has_empty_all_ops_splits():
    report = PairGate(fx.good()).report()

    assert report["sub_all"]["by_kind"] == {}
    assert sum(report["sub_all"]["by_cause"].values()) == 0
    assert report["sub_all"]["share"] is None


def test_the_all_ops_report_is_json_serialisable():
    json.dumps(PairGate(_confident_shifted(), fx.flip(), fx.short()).report())


# --- the flip cause split -------------------------------------------------------------------------------


def test_a_haraka_for_haraka_flip_is_a_harakat_flip():
    report = PairGate(fx.flip()).report()

    assert report["flip"]["flipped"] == 1
    assert report["flip_causes"] == {"flipped_words": 1, "harakat_soft": 1, "length": 0, "other": 0}


def test_a_window_that_only_repeats_a_class_is_a_length_flip():
    report = PairGate(_spaced({68: FATHA})).report()

    assert report["flip_causes"] == {"flipped_words": 1, "harakat_soft": 0, "length": 1, "other": 0}


def test_a_window_that_drops_a_mark_is_an_other_flip():
    report = PairGate(_spaced({66: "_"})).report()

    assert report["flip_causes"] == {"flipped_words": 1, "harakat_soft": 0, "length": 0, "other": 1}


def test_a_window_that_swaps_one_haraka_for_another_is_a_harakat_flip():
    report = PairGate(_spaced({66: DAMMA})).report()

    assert report["flip_causes"] == {"flipped_words": 1, "harakat_soft": 1, "length": 0, "other": 0}


def test_the_first_flipping_window_names_the_cause():
    clip = _spaced({68: FATHA})
    clip.edits[0] = {66: DAMMA}  # window 1 starts at 0, so it comes first

    assert PairGate(clip).report()["flip_causes"]["harakat_soft"] == 1


def test_the_causes_sum_to_the_flipped_words_and_flips_stay_report_only():
    report = PairGate(fx.flip(), _spaced({68: FATHA}), _spaced({66: "_"}), fx.good()).report()

    causes = report["flip_causes"]
    assert causes["flipped_words"] == report["flip"]["flipped"] == 3
    assert causes["harakat_soft"] + causes["length"] + causes["other"] == 3
    assert "flip_rate" in report["stop_reasons"]  # 3 of 7 words: the rail is the rate's, not a cause's


def test_a_gate_with_no_flip_has_zero_causes():
    assert PairGate(fx.good()).report()["flip_causes"] == {
        "flipped_words": 0, "harakat_soft": 0, "length": 0, "other": 0}


# --- the per-item panel table ---------------------------------------------------------------------------


def _panel(gate, *items):
    return run.Panel(items=tuple(items), inputs={"items": len(items)})


def _item(gate, index, word, group, *, item_id, strata=("gating",), reference=None):
    return run.PanelItem(key=gate.key(index), target_word=word, reference=reference or fx.REFERENCE,
                         verdict_group=group, item_id=item_id, strata=strata)


def test_the_panel_item_carries_its_id_and_strata_after_the_four_required_fields():
    item = run.PanelItem(key=("clean", "s", 0), target_word=0, reference="بَ",
                         verdict_group="unanswered")

    assert (item.item_id, item.strata) == ("", ())


def test_the_table_has_one_row_per_item_with_its_rule_ops_margin_and_verdict():
    gate = PairGate(_substitution(), fx.good())
    unsure = _item(gate, 0, 0, "teacher_right", item_id="word-a", strata=("gating", "random"),
                   reference=fx.SUBSTITUTION_REFERENCE)
    agree = _item(gate, 1, 1, "teacher_wrong", item_id="word-b")

    items = gate.report(panel=_panel(gate, unsure, agree))["panel_margins"]["items"]

    first, second = gate.record(0)["words"][0], gate.record(1)["words"][1]
    assert items == [
        {"item_id": "word-a", "strata": ["gating", "random"], "target_word": 0,
         "verdict_group": "teacher_right", "outcome": "measured", "rule": "unsure",
         "ops": [["sub_haraka", 1, FATHA, DAMMA]], "margin": first["margin"]},
        {"item_id": "word-b", "strata": ["gating"], "target_word": 1,
         "verdict_group": "teacher_wrong", "outcome": "measured", "rule": "agree", "ops": [],
         "margin": second["margin"]},
    ]


def test_an_item_that_was_not_measured_keeps_its_row_with_the_reason():
    gate = PairGate(fx.good())
    moved = _item(gate, 0, 0, "unclear", item_id="moved", reference="بُ")
    absent = run.PanelItem(key=("clean", "elsewhere", 9), target_word=0, reference=fx.REFERENCE,
                           verdict_group="unanswered", item_id="absent")
    short = _item(gate, 0, 7, "teacher_right", item_id="past-the-words")

    items = gate.report(panel=_panel(gate, moved, absent, short))["panel_margins"]["items"]

    assert [(row["item_id"], row["outcome"], row["rule"], row["ops"], row["margin"])
            for row in items] == [
        ("moved", "reference_mismatch", None, None, None),
        ("absent", "missing", None, None, None),
        ("past-the-words", "word_out_of_range", None, None, None),
    ]


def test_eligible_differing_words_are_tabled_apart_from_agree_words():
    gate = PairGate(_substitution(), fx.good())
    unsure = _item(gate, 0, 0, "teacher_right", item_id="a", reference=fx.SUBSTITUTION_REFERENCE)
    agree = _item(gate, 1, 1, "teacher_wrong", item_id="b")

    margins = gate.report(panel=_panel(gate, unsure, agree))["panel_margins"]

    assert set(margins["eligible_differing"]) == set(margins["agree"]) == set(GROUPS)
    assert {name: row["words"] for name, row in margins["eligible_differing"].items()} == {
        "teacher_right": 1, "teacher_wrong": 0, "unclear": 0, "unanswered": 0}
    assert {name: row["words"] for name, row in margins["agree"].items()} == {
        "teacher_right": 0, "teacher_wrong": 1, "unclear": 0, "unanswered": 0}
    assert margins["eligible_differing"]["teacher_wrong"]["quantiles"] is None
    assert {name: row["words"] for name, row in margins["margins"].items()} == {
        "teacher_right": 1, "teacher_wrong": 1, "unclear": 0, "unanswered": 0}


def test_an_ineligible_words_margin_is_in_neither_split():
    clip = _substitution()
    clip.content = ["_", B, _mix(DAMMA, FATHA), "_", L, DAMMA, "_"]
    gate = PairGate(clip)
    item = _item(gate, 0, 0, "teacher_wrong", item_id="x", reference=fx.SUBSTITUTION_REFERENCE)

    margins = gate.report(panel=_panel(gate, item))["panel_margins"]

    assert margins["margins"]["teacher_wrong"]["words"] == 1
    assert margins["eligible_differing"]["teacher_wrong"]["words"] == 0
    assert margins["agree"]["teacher_wrong"]["words"] == 0
    assert margins["items"][0]["rule"] == "ineligible"


def test_the_table_is_json_serialisable_and_in_panel_order():
    gate = PairGate(fx.good(), _substitution())
    items = [_item(gate, 1, 0, "unanswered", item_id="z", reference=fx.SUBSTITUTION_REFERENCE),
             _item(gate, 0, 0, "unclear", item_id="a")]

    margins = gate.report(panel=_panel(gate, *items))["panel_margins"]

    json.dumps(margins)
    assert [row["item_id"] for row in margins["items"]] == ["z", "a"]


def test_read_panel_fills_the_item_id_and_strata_from_the_draw(tmp_path):
    draw = tmp_path / "draw.json"
    worklist = tmp_path / "worklist.jsonl"
    verdicts = tmp_path / "verdicts.jsonl"
    draw.write_text(json.dumps({"look_manifest_sha256": "f" * 64, "items": [{
        "item_id": "word-0042", "kind": "word", "word_index": 0, "split": "clean",
        "shard_file": "clean-00000-of-00411", "row": 3, "strata": ["gating", "random"]}]}),
        encoding="utf-8")
    worklist.write_text(json.dumps({"id": "word-0042", "kind": "word", "word_index": 0,
                                    "reference": fx.REFERENCE, "word_offsets": [0, 3, 5]}) + "\n",
                        encoding="utf-8")
    verdicts.write_text("", encoding="utf-8")

    panel = run.read_panel("f" * 64, draw=draw, worklist=worklist, verdicts=verdicts)

    assert [(item.item_id, item.strata, item.verdict_group) for item in panel.items] == [
        ("word-0042", ("gating", "random"), "unanswered")]
