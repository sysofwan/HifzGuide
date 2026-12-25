"""The reported lines (per mark, op class, per pair, confirm.1 frame), the rows that still wait,
and a run without ``sites.json`` (#348, PR 3a), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
**Runs without ``sites.json``** (every PR 2 run): the rows that need site files are
``not_yet_available`` with a reason naming ``sites.json`` (G1, G2, X1, X2, S1, S2, S3, S4, A8,
FINAL_WASL, NONE_STRATUM, TASHKEEL_CELL, PER_MARK, PLANTS, TAU_S_REPORTED); the readout opens none
of the site-only frozen inputs then, and PER_PAIR, OP_CLASSES and CONFIRM_1_FRAME (grade rows
only) are computed in every run.

**Rows that still wait, with sites or without**, are named with what they wait for:
``HARAKA_AGREEMENT`` and ``STILL_LEARNING`` name ``metrics.jsonl`` (the arms' training logs, which
nobody opens in this task); ``G7``, ``RESIDUE_TRIGGERS``, ``RULE_2`` .. ``RULE_5`` name ``PR 3b``.

All lines are confirm.1 gating, each model's own graded words, one ``SetDraw`` over the set's
surahs (the PR 2 draw), strict view = the model's ship file (control flag off, labels_sukun flag
on), balanced = the same files' ``shipped_default``.

* **PER_PAIR** ``models[model][scoring]`` (scoring ``strict`` / ``shipped_default``): ``pairs``
  holds every direction of ``truth_sites.TARGET_PAIRS`` as ``"ط→ق"``: ``{point, lower, upper}`` =
  1,000 × words whose ``pairs`` hold ``[a, b]`` ÷ words whose ``letters`` hold ``a``; ``point`` is
  ``None`` when no word carries the letter. ``swaps`` holds the six vowel swaps (``"fatha→damma"``
  ...): 1,000 × swaps ``[a, b, group]`` ÷ Σ ``slots[a]``. ``shown`` = ``{flagged, graded}`` words.
* **OP_CLASSES** ``candidates[arm]`` = ``{removed, added}``, each a dict over ``sub_haraka``,
  ``sub_soft``, ``omit_haraka``, ``sukun``, ``other`` of word counts: words graded by both, strict
  ship view, flagged by h448 and not the candidate (removed) or the reverse (added), classed from
  the FLAGGED side's row: ``tashkeel`` in causes -> ``sub_haraka`` if it has swaps, else
  ``omit_haraka`` if it has drops, else ``sukun``; else ``soft_pair`` -> ``sub_soft``; else ``other``.
* **CONFIRM_1_FRAME** ``models[model]`` = ``{words, flagged, per_1000_words}`` over the graded
  NON-gating confirm.1 words, strict ship view.
* **PER_MARK** (ADR-0011 §5; correct recitation and real mistakes never pooled):
  ``confirm_1.correct_recitation[model].haraka[mark]`` = ``{slots, commit_rate, accuracy}`` from the
  strict flag-off view (labels_sukun: ``checks_sukun_stripped``) with slots = Σ ``drop_slots[mark]``,
  commit_rate = 1 − drops of the mark ÷ slots, accuracy = 1 − swaps from the mark ÷ committed
  slots (slots − drops). ``confirm_1.correct_recitation[model].sukun[case]`` and ``.shaddah
  ["geminate"]`` from ``sukun_slots`` per ``case`` (waqf-final apart from mid-word):
  ``{slots, committed, commit_rate, correct, accuracy}``; correct = ``sukun`` (``held`` for the
  geminate), accuracy = correct ÷ committed. ``takes.correct_recitation[model][mark]`` (mid-word
  correct takes by ``prescribed``) = ``{sites, committed, commit_rate, correct, accuracy}`` with
  correct = committed equals prescribed; ``takes.mistakes[model][mark]`` (mid-word drop takes) =
  ``{sites, committed, commit_rate, followed_text}``. ``panel.correct_recitation`` (owner heard the
  mushaf mark) and ``panel.mistakes`` (heard another mark or sukun) per model and ``prescribed``
  = ``{sites, committed, commit_rate, correct, accuracy}`` with correct = committed equals the
  heard mark; ``unclear`` panel items are in neither. ``mistakes_381`` = ``{kinds: ..., per_mark:
  "not available: #381 verdicts record no heard mark"}`` (a data limit, not a deferral).
"""

from __future__ import annotations

import pytest

from training import verdict_readout_oracle as o
from training import verdict_readout_site_fixtures as sfx
from training import verdict_readout_fixtures as fx
from training import verdict_registry
from tadabur import truth_sites

CONFIRM = fx.CONFIRM_1
UNIVERSE = o.universe_of(o.gating(fx.all_rows()[(CONFIRM, "h448", "strict", "off", "checks")]))
SITE_ROWS = ("G1", "G2", "X1", "X2", "S1", "S2", "S3", "S4", "A8", "FINAL_WASL", "NONE_STRATUM",
             "TASHKEEL_CELL", "PER_MARK", "PLANTS", "TAU_S_REPORTED")
GRADE_ONLY = ("PER_PAIR", "OP_CLASSES", "CONFIRM_1_FRAME")
WAITING = {"HARAKA_AGREEMENT": "metrics.jsonl", "STILL_LEARNING": "metrics.jsonl",
           "G7": "PR 3b", "RESIDUE_TRIGGERS": "PR 3b", "RULE_2": "PR 3b", "RULE_3": "PR 3b",
           "RULE_4": "PR 3b", "RULE_5": "PR 3b"}
OP_CLASSES = ("sub_haraka", "sub_soft", "omit_haraka", "sukun", "other")


def shape(rows):
    """Give the grade rows soft-pair, vowel and tashkeel causes so every line has something to read.
    The rules depend on the word only, so every model classes a word alike."""
    for key, file_rows in rows.items():
        for row in file_rows:
            if row["word"] % 3 == 0:
                row["letters"]["س"] = 1
            if not (row["graded"] and row["flagged"]):
                continue
            kind = (row["word"] * 3 + row["cluster"]) % 5
            row["causes"] = (["tashkeel"] if kind < 3 else ["soft_pair"] if kind == 3
                             else ["other_consonant"])
            if kind == 0:
                row["swaps"], row["drops"] = [["fatha", "damma", 0]], []
            elif kind == 1:
                row["swaps"], row["drops"] = [], [["fatha", 1]]
            elif kind == 2:
                row["swaps"], row["drops"] = [], []
            elif kind == 3:
                row["pairs"] = [["س", "ش"]]


ROWS = fx.all_rows()
shape(ROWS)


def ship(model, scoring="strict"):
    return ROWS[(CONFIRM, model, scoring, fx.SHIP_FLAG[model], "checks")]


def drop_view(model):
    stream = "checks_sukun_stripped" if model == "labels_sukun" else "checks"
    return ROWS[(CONFIRM, model, "strict", "off", stream)]


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return sfx.readout(tmp_path_factory.mktemp("lines"), grade_edit=shape)


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    return sfx.readout(tmp_path_factory.mktemp("bare"), grade_edit=shape, sites=False)


def interval(rows, event, denominator, scale=1000.0):
    graded = [r for r in rows if r["graded"]]
    num, den = o.by_cluster(graded, event), o.by_cluster(graded, denominator)
    total = sum(den.values())
    point = None if total == 0 else scale * sum(num.values()) / total
    reps = scale * o.ratio_replicates(UNIVERSE, num, den)
    return point, *o.bounds(reps)


def test_a_run_without_site_files_names_what_each_site_row_waits_for(bare):
    for row_id in SITE_ROWS:
        row = bare["rows"][row_id]
        assert row["status"] == "not_yet_available" and "sites.json" in row["reason"], row_id
    for row_id in GRADE_ONLY:
        assert bare["rows"][row_id]["status"] == "computed", row_id
    for arm in sfx.ARMS:
        assert not {"G1", "G2", "X1", "X2", "S1", "S3", "S4"} & set(bare["verdicts"][arm])


def test_a_pr2_run_with_no_site_inputs_at_all_still_reads_out(tmp_path):
    out = fx.readout(tmp_path)
    verdict_registry.check_complete(out["rows"])
    for row_id in SITE_ROWS:
        assert out["rows"][row_id]["status"] == "not_yet_available"
        assert "sites.json" in out["rows"][row_id]["reason"]
    assert out["rows"]["H1"]["status"] == "computed"


@pytest.mark.parametrize("row_id", sorted(WAITING))
@pytest.mark.parametrize("run", ["readout", "bare"])
def test_the_rows_that_still_wait_name_their_input(request, run, row_id):
    row = request.getfixturevalue(run)["rows"][row_id]
    assert row["status"] == "not_yet_available" and WAITING[row_id] in row["reason"]


def test_every_registered_row_is_computed_or_named_and_the_registry_is_complete(readout):
    verdict_registry.check_complete(readout["rows"])
    computed = {i for i, row in readout["rows"].items() if row["status"] == "computed"}
    assert computed >= set(SITE_ROWS) | set(GRADE_ONLY)
    assert set(readout["rows"]) - computed == set(WAITING)


def test_the_site_rows_add_their_verdicts_and_the_ship_rule_is_not_among_them(readout):
    for arm in sfx.ARMS:
        assert {"G1", "G2", "X1", "X2", "S1", "S3", "S4"} <= set(readout["verdicts"][arm])
        assert not any(name.startswith("RULE") or name == "G7" for name in readout["verdicts"][arm])


def directed_pairs():
    out = set()
    for label in truth_sites.TARGET_PAIRS:
        a, b = label.split("↔")
        out |= {(a, b), (b, a)}
    return out


@pytest.mark.parametrize("run", ["readout", "bare"])
@pytest.mark.parametrize("scoring", ["strict", "shipped_default"])
def test_per_pair_lines_per_1000_words_and_slots(request, run, scoring):
    value = request.getfixturevalue(run)["rows"]["PER_PAIR"]["value"]["models"]
    for model in sfx.MODELS:
        rows = o.gating(ship(model, scoring))
        got = value[model][scoring]
        assert set(got["pairs"]) == {f"{a}→{b}" for a, b in directed_pairs()}
        for a, b in directed_pairs():
            expected = interval(rows, lambda r, a=a, b=b: float([a, b] in r["pairs"]),
                                lambda r, a=a: float(r["letters"].get(a, 0) > 0))
            line = got["pairs"][f"{a}→{b}"]
            if expected[0] is None:
                assert line["point"] is None
            else:
                assert (line["point"], line["lower"], line["upper"]) == pytest.approx(
                    expected, abs=1e-9)
        assert set(got["swaps"]) == {f"{a}→{b}" for a in sfx.HARAKAS for b in sfx.HARAKAS if a != b}
        for a in sfx.HARAKAS:
            for b in sfx.HARAKAS:
                if a == b:
                    continue
                expected = interval(
                    rows, lambda r, a=a, b=b: float(sum(1 for s in r["swaps"] if s[:2] == [a, b])),
                    lambda r, a=a: float(r["slots"][a]))
                line = got["swaps"][f"{a}→{b}"]
                assert (line["point"], line["lower"], line["upper"]) == pytest.approx(
                    expected, abs=1e-9)
        assert got["shown"] == {"flagged": sum(1 for r in rows if r["graded"] and r["flagged"]),
                                "graded": sum(1 for r in rows if r["graded"])}


def test_per_pair_sees_the_soft_pair_the_fixture_adds(readout):
    line = readout["rows"]["PER_PAIR"]["value"]["models"]["h448"]["strict"]["pairs"]["س→ش"]
    assert line["point"] is not None and line["point"] > 0


def klass(row):
    causes = row["causes"]
    if "tashkeel" in causes:
        return "sub_haraka" if row["swaps"] else "omit_haraka" if row["drops"] else "sukun"
    return "sub_soft" if "soft_pair" in causes else "other"


@pytest.mark.parametrize("run", ["readout", "bare"])
@pytest.mark.parametrize("arm", sfx.ARMS)
def test_op_classes_count_the_flags_each_arm_removes_and_adds_against_h448(request, run, arm):
    got = request.getfixturevalue(run)["rows"]["OP_CLASSES"]["value"]["candidates"][arm]
    removed = dict.fromkeys(OP_CLASSES, 0)
    added = dict.fromkeys(OP_CLASSES, 0)
    for cand, base in o.both_graded(o.gating(ship(arm)), o.gating(ship("h448"))):
        if base["flagged"] and not cand["flagged"]:
            removed[klass(base)] += 1
        elif cand["flagged"] and not base["flagged"]:
            added[klass(cand)] += 1
    assert got == {"removed": removed, "added": added}
    assert sum(removed.values()) > 0 and sum(added.values()) > 0


@pytest.mark.parametrize("run", ["readout", "bare"])
def test_the_confirm_1_frame_reports_the_non_gating_words(request, run):
    value = request.getfixturevalue(run)["rows"]["CONFIRM_1_FRAME"]["value"]["models"]
    for model in sfx.MODELS:
        frame = [r for r in ship(model) if not r["gating"] and r["graded"]]
        flagged = sum(1 for r in frame if r["flagged"])
        assert value[model] == pytest.approx({
            "words": len(frame), "flagged": flagged, "per_1000_words": 1000 * flagged / len(frame)})


# --- PER_MARK ---------------------------------------------------------------------------------

DATA = sfx.Data()
HEARD = {r["site_id"]: r["heard"] for r in sfx.panel_verdicts()}


def rate(num, den):
    return None if den == 0 else num / den


def same(got, expected):
    """Equal field by field, floats approximately, ``None`` only against ``None``."""
    assert set(got) == set(expected)
    for name, value in expected.items():
        if value is None:
            assert got[name] is None, name
        else:
            assert got[name] == pytest.approx(value), name


@pytest.mark.parametrize("model", sfx.MODELS)
def test_per_mark_haraka_lines_come_from_the_flag_off_view(readout, model):
    got = readout["rows"]["PER_MARK"]["value"]["confirm_1"]["correct_recitation"][model]["haraka"]
    rows = [r for r in o.gating(drop_view(model)) if r["graded"]]
    for mark in sfx.HARAKAS:
        slots = sum(r["drop_slots"][mark] for r in rows)
        drops = sum(1 for r in rows for d in r["drops"] if d[0] == mark)
        swaps = sum(1 for r in rows for s in r["swaps"] if s[0] == mark)
        same(got[mark], {
            "slots": slots, "commit_rate": None if slots == 0 else 1 - drops / slots,
            "accuracy": None if slots == drops else 1 - swaps / (slots - drops)})


def group(rows, key):
    out: dict = {}
    for r in rows:
        out.setdefault(key(r), []).append(r)
    return out


def sukun_expected(rows, good):
    committed = [r for r in rows if r["committed"] is not None]
    correct = [r for r in committed if r["committed"] == good]
    return {"slots": len(rows), "committed": len(committed),
            "commit_rate": rate(len(committed), len(rows)), "correct": len(correct),
            "accuracy": rate(len(correct), len(committed))}


@pytest.mark.parametrize("model", sfx.MODELS)
def test_per_mark_sukun_and_shaddah_lines_are_per_case_from_the_slots(readout, model):
    got = readout["rows"]["PER_MARK"]["value"]["confirm_1"]["correct_recitation"][model]
    slots = DATA.rows("sukun_slots", model)
    for case, rows in group([r for r in slots if r["case"] != "geminate"],
                            lambda r: r["case"]).items():
        same(got["sukun"][case], sukun_expected(rows, "sukun"))
    assert set(got["sukun"]) == {"mid_word", "wasl_final", "sakt", "waqf_final"}
    gem = [r for r in slots if r["case"] == "geminate"]
    same(got["shaddah"]["geminate"], sukun_expected(gem, "held"))


@pytest.mark.parametrize("model", sfx.MODELS)
def test_per_mark_takes_keep_correct_takes_and_mistakes_apart(readout, model):
    value = readout["rows"]["PER_MARK"]["value"]["takes"]
    mid = [r for r in DATA.rows("takes", model) if r["stratum"] == "mid_word"]
    for mark, rows in group([r for r in mid if r["intent"] == "correct"],
                            lambda r: r["prescribed"]).items():
        committed = [r for r in rows if r["committed"] is not None]
        correct = [r for r in committed if r["committed"] == mark]
        same(value["correct_recitation"][model][mark], {
            "sites": len(rows), "committed": len(committed),
            "commit_rate": len(committed) / len(rows), "correct": len(correct),
            "accuracy": rate(len(correct), len(committed))})
    for mark, rows in group([r for r in mid if r["intent"] == "drop"],
                            lambda r: r["prescribed"]).items():
        committed = [r for r in rows if r["committed"] is not None]
        same(value["mistakes"][model][mark], {
            "sites": len(rows), "committed": len(committed),
            "commit_rate": len(committed) / len(rows),
            "followed_text": sum(r["followed_text"] for r in rows)})


@pytest.mark.parametrize("model", sfx.MODELS)
def test_per_mark_panel_separates_heard_as_prescribed_from_heard_otherwise(readout, model):
    value = readout["rows"]["PER_MARK"]["value"]["panel"]
    rows = [r for r in DATA.rows("panel", model) if HEARD[r["site_id"]] != "unclear"]
    right = [r for r in rows if HEARD[r["site_id"]] == r["prescribed"]]
    wrong = [r for r in rows if HEARD[r["site_id"]] != r["prescribed"]]
    assert wrong and right
    for label, subset in (("correct_recitation", right), ("mistakes", wrong)):
        for mark, rs in group(subset, lambda r: r["prescribed"]).items():
            committed = [r for r in rs if r["committed"] is not None]
            correct = [r for r in committed if r["committed"] == HEARD[r["site_id"]]]
            same(value[label][model][mark], {
                "sites": len(rs), "committed": len(committed),
                "commit_rate": len(committed) / len(rs), "correct": len(correct),
                "accuracy": rate(len(correct), len(committed))})


def test_per_mark_names_the_381_limit_as_a_data_limit(readout):
    limit = readout["rows"]["PER_MARK"]["value"]["mistakes_381"]
    assert limit["per_mark"] == "not available: #381 verdicts record no heard mark"
    kinds: dict = {}
    for row in sfx.look_verdicts():
        if row["verdict"] == "mistake":
            for kind in row["kinds"]:
                kinds[kind] = kinds.get(kind, 0) + 1
    assert limit["kinds"] == kinds and set(kinds) == {"letter", "haraka"}
