"""The confirm.1 row groups of amendment 3 C1/C3 (#348, PR 3b-i), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
Every row of the frozen fresh.confirm.1 manifest is in exactly ONE group:

* **graded**: a placement row of the committed frame list, graded by the grade files;
* **rule**: out by the parent's rule: its frozen ``assigned_label`` names no ayah, or an ayah of
  ``ungradable.rule`` (``55:17``, ``90:8-10``, ``106:1-4``). This group WINS: such a row is in it
  whatever reason the list gives it (a rule entry, ``no_ayah`` or one of the six), and it never
  counts toward the budget;
* **listed**: not in the rule group, and on the list as ``{key, reason}`` with one of the six
  reasons (``straddles``, ``not_confirmed``, ``not_decoded``, ``unphraseable``, ``word_parity``,
  ``frames_short``).

The LABEL is the frozen manifest's, never the list's. The rule is read from the freeze record's
``ungradable.rule`` and parsed by ``training.confirm_decode.named_ayat``; the readout keeps no
parser of its own. Any other state refuses: a frozen row the list does not name exactly once, a
listed key that is not frozen, an unknown reason, ``no_ayah`` on a row whose label names an ayah, a
rule reason on a row the rule does not cover, a six-reason row that is graded, a placement row that
is not graded, a rule row that is graded or placed. Every refusal names ``frame``.

**``training.verdict_frame.groups(universe, rule, frame_rows, graded)``** is that check as a pure
function. ``universe`` is ``{key: {"ayah": (surah, ayah) | None, "gating": bool, ...}}`` (the
readout's ``_expected_universe(record)["fresh_confirm_1"]``); ``rule`` the record's rule list;
``frame_rows`` the parsed list; ``graded`` the set of keys the grade files grade. It returns an
object whose ``graded`` / ``rule`` are key sets and ``listed`` a ``{key: reason}`` dict of the six
reasons.

**The 2% budget**: more than 2% of the manifest's gating rows (``stratum == "gating"``, the rule
rows among them: 5,428 on the real manifest) in the listed group refuses (a ``ValueError`` naming
``frame``); 108 of 5,428 passes, 109 refuses. Only gating rows count.

**The same rows are out for all four models**: the list is one file, so no manifest may hold a
listed row, and every manifest holds every placement. A row one model cannot grade refuses.

**Without site files** the old strict check stays: a frozen row that is neither graded nor declared
ungradable by the grade run refuses (``universe``).
"""

from __future__ import annotations

import pytest

from training import confirm_decode, verdict_readout
from training import verdict_readout_fixtures as fx
from training import verdict_readout_site_fixtures as sfx
from training import verdict_frame

RULE = ["no_ayah", "55:17", "90:8-10", "106:1-4"]
SIX = ("straddles", "not_confirmed", "not_decoded", "unphraseable", "word_parity", "frames_short")
LABELS = {"no_ayah": None, "55:17": (55, 17), "90:8-10": (90, 9), "106:1-4": (106, 3)}


def row(label, gating=True):
    return {"ayah": label, "gating": gating, "cluster": None if label is None else label[0]}


def placement(key):
    return {"key": key, "surah": 1, "ayah": 1, "start_word": 1, "words": 5, "gating": True}


def listing(key, reason):
    return {"key": key, "reason": reason}


def small():
    """Four graded rows, the four rule rows (each under its own entry), six listed rows."""
    universe, frame, graded = {}, [], set()
    for i in range(4):
        universe[f"g{i}"] = row((1, 1 + i))
        frame.append(placement(f"g{i}"))
        graded.add(f"g{i}")
    for entry, label in LABELS.items():
        universe[f"r:{entry}"] = row(label)
        frame.append(listing(f"r:{entry}", entry))
    for reason in SIX:
        universe[f"s:{reason}"] = row((2, 1), gating=False)
        frame.append(listing(f"s:{reason}", reason))
    return universe, frame, graded


def groups(universe, frame, graded):
    return verdict_frame.groups(universe, RULE, frame, graded)


def test_every_row_falls_in_exactly_one_group():
    result = groups(*small())
    assert set(result.graded) == {f"g{i}" for i in range(4)}
    assert set(result.rule) == {f"r:{entry}" for entry in LABELS}
    assert dict(result.listed) == {f"s:{reason}": reason for reason in SIX}


@pytest.mark.parametrize("reason", SIX)
def test_the_rule_wins_over_a_six_reason_the_list_gives(reason):
    universe, frame, graded = small()
    frame = [listing(r["key"], reason) if r["key"].startswith("r:") else r for r in frame]
    result = groups(universe, frame, graded)
    assert set(result.rule) == {f"r:{entry}" for entry in LABELS} and not any(
        key.startswith("r:") for key in result.listed)


def test_the_rule_wins_when_the_list_gives_a_no_ayah_row_a_six_reason():
    universe, frame, graded = small()
    frame = [listing("r:no_ayah", "straddles") if r["key"] == "r:no_ayah" else r for r in frame]
    assert "r:no_ayah" in groups(universe, frame, graded).rule


def test_the_label_is_the_manifests_not_the_lists():
    """The list's reason does not decide the group: the frozen label does. A row the manifest
    labels 55:17 is a rule row though the list files it under ``straddles``; the same entry for a
    row the manifest labels 1:1 is a listed row."""
    universe, frame, graded = small()
    universe["s:straddles"] = row((55, 17), gating=False)
    assert "s:straddles" in groups(universe, frame, graded).rule
    universe["s:straddles"] = row((1, 1), gating=False)
    assert "s:straddles" in groups(universe, frame, graded).listed


def refuse(universe, frame, graded):
    with pytest.raises(ValueError, match="frame"):
        groups(universe, frame, graded)


def replace(frame, key, new):
    return [new if r["key"] == key else r for r in frame]


def test_a_frozen_row_the_list_does_not_name_is_refused():
    universe, frame, graded = small()
    refuse(universe, [r for r in frame if r["key"] != "s:straddles"], graded)
    refuse(universe, [r for r in frame if r["key"] != "r:no_ayah"], graded)
    refuse(universe, [r for r in frame if r["key"] != "g3"], graded)


def test_a_listed_key_that_is_not_frozen_is_refused():
    universe, frame, graded = small()
    refuse(universe, [*frame, listing("not-frozen", "straddles")], graded)


def test_a_row_the_list_names_twice_is_refused():
    universe, frame, graded = small()
    refuse(universe, [*frame, listing("s:straddles", "straddles")], graded)
    refuse(universe, [*frame, placement("g0")], graded)


@pytest.mark.parametrize("reason", ["", "bogus", "frames_long", "NO_AYAH", "gating", "1:1"])
def test_an_unknown_reason_is_refused(reason):
    universe, frame, graded = small()
    refuse(universe, replace(frame, "s:straddles", listing("s:straddles", reason)), graded)


def test_no_ayah_on_a_row_whose_label_names_an_ayah_is_refused():
    universe, frame, graded = small()
    refuse(universe, replace(frame, "s:straddles", listing("s:straddles", "no_ayah")), graded)


@pytest.mark.parametrize("entry", ["55:17", "90:8-10", "106:1-4"])
def test_a_rule_reason_on_a_row_the_rule_does_not_cover_is_refused(entry):
    universe, frame, graded = small()
    refuse(universe, replace(frame, "s:straddles", listing("s:straddles", entry)), graded)


def test_a_rule_reason_on_a_row_of_another_rule_entry_is_refused():
    universe, frame, graded = small()
    refuse(universe, replace(frame, "r:90:8-10", listing("r:90:8-10", "55:17")), graded)


def test_the_reason_must_be_a_string():
    universe, frame, graded = small()
    refuse(universe, replace(frame, "s:straddles", listing("s:straddles", None)), graded)


def test_a_listed_row_that_the_grade_files_grade_is_refused():
    universe, frame, graded = small()
    refuse(universe, frame, graded | {"s:straddles"})


def test_a_placement_row_that_is_not_graded_is_refused():
    universe, frame, graded = small()
    refuse(universe, frame, graded - {"g1"})


def test_a_rule_row_that_is_graded_is_refused():
    universe, frame, graded = small()
    refuse(universe, frame, graded | {"r:55:17"})


def test_a_rule_row_the_list_places_is_refused():
    universe, frame, graded = small()
    refuse(universe, replace(frame, "r:55:17", placement("r:55:17")), graded)


# --- the budget --------------------------------------------------------------------------------


def big(listed_gating: int, *, rule_gating: int = 0, listed_reported: int = 0):
    """5,428 gating rows in all: ``listed_gating`` of them listed under a six reason and
    ``rule_gating`` rule rows (labelled 55:17, listed as such); the rest are graded."""
    universe, frame, graded = {}, [], set()
    for i in range(5428):
        key = f"k{i:05d}"
        if i < listed_gating:
            universe[key] = row((1, 1))
            frame.append(listing(key, SIX[i % 6]))
        elif i < listed_gating + rule_gating:
            universe[key] = row((55, 17))
            frame.append(listing(key, "55:17" if i % 2 else "straddles"))
        else:
            universe[key] = row((1, 1))
            frame.append(placement(key))
            graded.add(key)
    for i in range(listed_reported):
        key = f"x{i:05d}"
        universe[key] = row((1, 1), gating=False)
        frame.append(listing(key, SIX[i % 6]))
    return universe, frame, graded


def test_108_of_5428_gating_rows_pass_and_109_refuse():
    assert len(groups(*big(108)).listed) == 108
    refuse(*big(109))


def test_rule_rows_never_count_whatever_reason_the_list_gives_them():
    result = groups(*big(108, rule_gating=300))
    assert len(result.listed) == 108 and len(result.rule) == 300


def test_only_gating_rows_count():
    assert len(groups(*big(108, listed_reported=500)).listed) == 608


def test_the_denominator_is_the_manifests_gating_count():
    """With 1,000 fewer gating rows (4,428) the same 108 listed rows are above 2% (88.56)."""
    universe, frame, graded = big(108)
    drop = {f"k{i:05d}" for i in range(2000, 3000)}
    universe = {key: value for key, value in universe.items() if key not in drop}
    frame = [r for r in frame if r["key"] not in drop]
    refuse(universe, frame, graded - drop)


# --- through the readout -----------------------------------------------------------------------

KEYS = {"no_ayah": "fresh_confirm_1:7:9", "55:17": "fresh_confirm_1:55:0",
        "90:8-10": "fresh_confirm_1:90:0", "106:1-4": "fresh_confirm_1:106:0"}
LABEL_TEXT = {"no_ayah": None, "55:17": "55:17", "90:8-10": "90:9", "106:1-4": "106:3"}


def rule_item(entry, *, gating=True):
    return {"set": fx.CONFIRM_1, "key": KEYS[entry], "label": LABEL_TEXT[entry],
            "gating": gating}


def pad_item(i):
    return {"set": fx.CONFIRM_1, "key": f"fresh_confirm_1:7:{100 + i}", "label": None}


def six_item(i, *, gating=False, label="8:1"):
    return {"set": fx.CONFIRM_1, "key": f"fresh_confirm_1:8:{i}", "label": label,
            "gating": gating}


def world(*, rule=tuple(KEYS), pad=0, six=(), six_gating=False, rule_reasons=None,
          declare=True, extra_list=(), skip_list=()):
    """Keyword arguments for ``sfx.readout``: extra frozen rows (the four rule rows, ``pad`` more
    gating no-ayah rows to raise the gating count, one row per reason in ``six``), the grade run's
    declarations for the rule rows and the list's rows for all of them."""
    items = [rule_item(entry) for entry in rule] + [pad_item(i) for i in range(pad)]
    items += [six_item(i, gating=six_gating) for i, _ in enumerate(six)]
    reasons = {KEYS[entry]: (rule_reasons or {}).get(entry, entry) for entry in rule}
    reasons.update({pad_item(i)["key"]: "no_ayah" for i in range(pad)})
    reasons.update({six_item(i)["key"]: reason for i, reason in enumerate(six)})
    declared = [{"set": fx.CONFIRM_1, "key": KEYS[entry], "reason": entry} for entry in rule]
    declared += [{"set": fx.CONFIRM_1, "key": pad_item(i)["key"], "reason": "no_ayah"}
                 for i in range(pad)]

    def add_input(inputs):
        inputs["fresh_confirm_1_manifest"] = fx.frozen_inputs(
            extra_items=items)["fresh_confirm_1_manifest"]

    def declare_them(head):
        if declare:
            head["ungradable"].extend(declared)

    def frame_edit(frame):
        frame.extend(listing(key, reason) for key, reason in reasons.items()
                     if key not in skip_list)
        frame.extend(extra_list)

    return {"input_edit": add_input, "grade_header_edit": declare_them, "frame_edit": frame_edit}


def reads_out(out):
    assert out["rows"]["S3"]["status"] == "computed" and out["rows"]["X2"]["status"] == "computed"


def test_a_real_looking_list_reads_out(tmp_path):
    """Six-reason rows (one per reason, in a reported stratum) and the four rule rows."""
    reads_out(sfx.readout(tmp_path, **world(six=SIX)))


def test_a_list_without_any_six_reason_row_still_reads_out(tmp_path):
    reads_out(sfx.readout(tmp_path, **world()))


@pytest.mark.parametrize("reason", SIX)
def test_the_rule_wins_over_the_lists_reason_in_a_run(tmp_path, reason):
    """No gating row may be left out for a six reason here (2% of 28 is 0), so a rule row the list
    files under a six reason must not count."""
    reasons = {entry: reason for entry in RULE}
    reads_out(sfx.readout(tmp_path, **world(rule_reasons=reasons)))


def test_a_gating_six_reason_row_is_accepted_within_the_budget(tmp_path):
    reads_out(sfx.readout(tmp_path, **world(pad=22, six=("straddles",), six_gating=True)))


def test_a_second_gating_six_reason_row_exceeds_the_budget(tmp_path):
    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, **world(pad=22, six=("straddles", "frames_short"), six_gating=True))


def test_a_gating_six_reason_row_with_no_padding_exceeds_the_budget(tmp_path):
    """2% of the ~29 gating rows is not even one row."""
    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, **world(six=("straddles",), six_gating=True))


@pytest.mark.parametrize("case", [
    {"six": ("bogus",)},
    {"six": ("no_ayah",)},                                  # the row has a label
    {"rule_reasons": {"55:17": "90:8-10"}},                 # another entry's reason
    {"skip_list": [KEYS["55:17"]]},                         # a rule row the list does not name
    {"six": ("straddles",), "skip_list": [six_item(0)["key"]]},   # a six row the list omits
    {"extra_list": [listing("fresh_confirm_1:9:9", "straddles")]},  # a key that is not frozen
    {"extra_list": [listing(six_item(0)["key"], "straddles")], "six": ("straddles",)},  # twice
], ids=["unknown", "no_ayah_with_label", "other_entry", "rule_row_unlisted", "six_unlisted",
        "not_frozen", "twice"])
def test_a_list_that_fits_no_group_is_refused(tmp_path, case):
    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, **world(**case))


def test_a_six_reason_row_the_grade_run_declares_ungradable_is_refused(tmp_path):
    """The grade run may declare only the parent's rule rows; a six-reason row is not one."""
    kwargs = world(six=("straddles",))
    declare = kwargs["grade_header_edit"]

    def also_declare(head):
        declare(head)
        head["ungradable"].append({"set": fx.CONFIRM_1, "key": six_item(0)["key"],
                                   "reason": "straddles"})

    with pytest.raises(ValueError, match="ungradable|rule"):
        sfx.readout(tmp_path, **{**kwargs, "grade_header_edit": also_declare})


def test_a_rule_row_the_grade_run_does_not_declare_is_refused(tmp_path):
    with pytest.raises(ValueError, match="universe|ungradable|frame"):
        sfx.readout(tmp_path, **world(declare=False))


def test_a_six_reason_row_that_an_arm_manifest_holds_is_refused(tmp_path):
    """The same rows are out for all four models: control decoded a row the list leaves out."""
    kwargs = world(six=("not_decoded",))

    def hold_it(manifests):
        item = manifests["control"]["items"][0]
        manifests["control"]["items"].append({**item, "key": six_item(0)["key"]})

    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, manifest_edit=hold_it, **kwargs)


@pytest.mark.parametrize("model", fx.MODELS)
def test_a_placement_row_that_one_model_does_not_hold_is_refused(tmp_path, model):
    def lose_it(manifests):
        manifests[model]["items"].pop()

    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, manifest_edit=lose_it, **world(six=("straddles",)))


def test_a_row_that_one_model_cannot_grade_is_refused(tmp_path):
    """control has no grade rows for one gating item the others grade."""
    victim = fx.items(fx.CONFIRM_1)[0]["key"]

    def lose_rows(rows):
        for key, file_rows in rows.items():
            if key[1] == "control":
                file_rows[:] = [r for r in file_rows if r["key"] != victim]

    with pytest.raises(ValueError):
        sfx.readout(tmp_path, grade_edit=lose_rows, **world())


# --- without site files, the old strict check stays --------------------------------------------


def test_without_site_files_a_row_that_is_neither_graded_nor_declared_is_refused(tmp_path):
    with pytest.raises(ValueError, match="universe"):
        fx.readout(tmp_path, extra_items=[six_item(0)])


def test_without_site_files_a_declared_rule_row_still_reads_out(tmp_path):
    def declare(head):
        head["ungradable"].append({"set": fx.CONFIRM_1, "key": KEYS["55:17"], "reason": "55:17"})

    out = fx.readout(tmp_path, extra_items=[rule_item("55:17")], header_edit=declare)
    assert out["rows"]["H1"]["status"] == "computed"


# --- one parser of the rule --------------------------------------------------------------------


def test_the_readout_keeps_no_parser_of_its_own():
    for name in ("_reason_matches", "_REASON", "_AYAH", "_parse_ayah"):
        assert not hasattr(verdict_readout, name), name


def test_the_readout_takes_the_rule_from_confirm_decodes_parser(tmp_path, monkeypatch):
    """A parser that names one more ayah (2:3, a graded item of the world) must reach the readout:
    the item is then out by the rule yet graded, which refuses."""
    real = confirm_decode.named_ayat
    monkeypatch.setattr(confirm_decode, "named_ayat", lambda rule: real(rule) | {(2, 3)})
    with pytest.raises(ValueError, match="rule|graded"):
        fx.readout(tmp_path)


def test_the_parser_is_used_with_site_files_too(tmp_path, monkeypatch):
    real = confirm_decode.named_ayat
    calls = []

    def spy(rule):
        calls.append(list(rule))
        return real(rule)

    monkeypatch.setattr(confirm_decode, "named_ayat", spy)
    sfx.readout(tmp_path, **world(six=("straddles",)))
    assert calls and all(call == RULE for call in calls)
