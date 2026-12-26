"""The reported lines (per mark, op class, per pair, confirm.1 frame), the rows that still wait,
and a run without ``sites.json`` (#348, PR 3a), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
**Runs without ``sites.json``** (every PR 2 run): the rows that need site files are
``not_yet_available`` with a reason naming ``sites.json`` (G1, G2, X1, X2, S1, S2, S3, S4, A8,
FINAL_WASL, NONE_STRATUM, TASHKEEL_CELL, PER_MARK, PLANTS, TAU_S_REPORTED, OP_CLASSES: since r30 a
tashkeel flag with no swap or drop is a ``sukun`` only if its ``flag_tashkeel`` file says so, so
OP_CLASSES needs the site files); the readout opens none of the site-only frozen inputs then, and
PER_PAIR (its catch side says it needs ``sites.json``) and CONFIRM_1_FRAME (grade rows only) are
computed in every run.

**Rows that still wait, with sites or without**, are named with what they wait for:
``HARAKA_AGREEMENT`` and ``STILL_LEARNING`` name ``metrics.jsonl`` (the arms' training logs, which
nobody opens in this task); ``G7``, ``RESIDUE_TRIGGERS``, ``RULE_2`` .. ``RULE_5`` name ``PR 3b``.

All lines are confirm.1 gating, each model's own graded words, one ``SetDraw`` over the set's
surahs (the PR 2 draw), strict view = the model's ship file (control flag off, labels_sukun flag
on), balanced = the same files' ``shipped_default``.

* **PER_PAIR catch side (R1.8)**: ``PER_PAIR.value["catch_label"]`` = ``"owner kind; the frozen
  labels do not name the pair or the vowel"``; with ``sites.json``, ``value["models"][model]
  ["catch"][kind][scoring]`` for kind ``letter`` and ``haraka`` (the owner's ``kinds`` of the G1
  mistakes) and scoring ``strict`` / ``shipped_default`` = ``{mistakes, caught, rate_pts, lower,
  upper}``: the G1 retention statistic (HT weights, ``graded`` and the scoring's flag, within-cell
  resampling) over the mistakes that name the kind; without ``sites.json`` ``value["catch"]`` is a
  string naming ``sites.json``. ``value["unavailable"]`` has ``target_pairs`` and ``swap_vs_drop``
  (catch per target pair and direction; vowel swap versus dropped haraka per direction), each a
  non-empty reason naming ``#381``; no line anywhere is classed by a cause taken from base's or
  h448's grade (circular).
* **PER_PAIR** ``models[model][scoring]`` (scoring ``strict`` / ``shipped_default``): ``pairs``
  holds every direction of ``truth_sites.TARGET_PAIRS`` as ``"ط→ق"``: ``{point, lower, upper}`` =
  1,000 × words whose ``pairs`` hold ``[a, b]`` ÷ words whose ``letters`` hold ``a``; ``point`` is
  ``None`` when no word carries the letter. ``swaps`` holds the six vowel swaps (``"fatha→damma"``
  ...): 1,000 × swaps ``[a, b, group]`` ÷ Σ ``slots[a]``. ``shown`` = ``{flagged, graded}`` words.
* **OP_CLASSES** ``candidates[arm]`` = ``{removed, added}``, each a dict over ``sub_haraka``,
  ``sub_soft``, ``omit_haraka``, ``sukun``, ``other`` of word counts: words graded by both, strict
  ship view, flagged by h448 and not the candidate (removed) or the reverse (added), classed from
  the FLAGGED side's row: ``tashkeel`` in causes -> ``sub_haraka`` if it has swaps, else
  ``omit_haraka`` if it has drops, else ``sukun`` ONLY IF that model's ``flag_tashkeel`` row for the
  word holds an error with ``expected`` or ``heard`` ``"sukun"``, else ``other`` (tanween, shaddah,
  madd: R1.9, the old rule called every other tashkeel flag a sukun); a flag without the
  ``tashkeel`` cause: ``soft_pair`` -> ``sub_soft``, else ``other``. The flag_tashkeel row is the
  flagged side's own model's (h448's for a removed flag, the arm's for an added one).
* **CONFIRM_1_FRAME** ``models[model]`` = ``{words, flagged, per_1000_words}`` over the graded
  NON-gating confirm.1 words, strict ship view.
* **PER_MARK** (ADR-0011 §5; correct recitation and real mistakes never pooled):
  ``confirm_1.correct_recitation[model].haraka[mark]`` = ``{slots, commit_rate, accuracy}`` from the
  strict flag-off view (labels_sukun: ``checks_sukun_stripped``) with slots = Σ ``drop_slots[mark]``,
  commit_rate = 1 − drops of the mark ÷ slots, accuracy = 1 − swaps from the mark ÷ (Σ ``slots[mark]``
  − drops) (R1.7: swaps on a protected carrier, such as a waw, are not in ``drop_slots``; the old
  denominator made ``accuracy = -1.0`` possible). The sukun and shaddah per-case lines of the old
  contract came from the removed ``sukun_slots`` files and are not pinned here: where they come
  from now is an open question (see the turn's report). ``takes.correct_recitation[model][mark]`` (mid-word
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
from training import verdict_readout_site_oracle as so
from training import verdict_sites
from training import verdict_readout_site_fixtures as sfx
from training import verdict_readout_fixtures as fx
from training import verdict_registry
from tadabur import truth_sites

CONFIRM = fx.CONFIRM_1
UNIVERSE = o.universe_of(o.gating(fx.all_rows()[(CONFIRM, "h448", "strict", "off", "checks")]))
SITE_ROWS = ("G1", "G2", "X1", "X2", "S1", "S2", "S3", "S4", "A8", "FINAL_WASL", "NONE_STRATUM",
             "TASHKEEL_CELL", "PER_MARK", "PLANTS", "TAU_S_REPORTED", "OP_CLASSES")
GRADE_ONLY = ("PER_PAIR", "CONFIRM_1_FRAME")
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
            elif row["word"] % 2 == 0:  # a swap on a carrier ``drop_slots`` does not count (R1.7)
                row["swaps"] = [["kasra", "fatha", 0]]


ROWS = fx.all_rows()
shape(ROWS)


def ship(model, scoring="strict"):
    return ROWS[(CONFIRM, model, scoring, fx.SHIP_FLAG[model], "checks")]


def errors_of(row):
    """The flag_tashkeel errors the fixture gives a flagged tashkeel word (by what it is)."""
    if row["swaps"]:
        return [["fatha", "damma", 0]]
    if row["drops"]:
        return [["fatha", None, 0]]
    return [["sukun", "fatha", 0]] if row["word"] % 2 == 0 else [["ً", "ٌ", 0]]


def flag_files(files):
    """Every model's flag_tashkeel rows: its graded, flagged words with the tashkeel cause."""
    for model in sfx.FLAG_TASHKEEL_MODELS:
        files[verdict_sites.SiteKey("flag_tashkeel", model, "")].rows[:] = [
            {"key": r["key"], "word": r["word"], "tashkeel_errors": errors_of(r)}
            for r in ship(model) if r["graded"] and r["flagged"] and "tashkeel" in r["causes"]]


def drop_view(model):
    stream = "checks_sukun_stripped" if model == "labels_sukun" else "checks"
    return ROWS[(CONFIRM, model, "strict", "off", stream)]


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return sfx.readout(tmp_path_factory.mktemp("lines"), grade_edit=shape, files_edit=flag_files)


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
        if row["swaps"]:
            return "sub_haraka"
        if row["drops"]:
            return "omit_haraka"
        sukun = any("sukun" in error[:2] for error in errors_of(row))
        return "sukun" if sukun else "other"
    return "sub_soft" if "soft_pair" in causes else "other"


@pytest.mark.parametrize("arm", sfx.ARMS)
def test_op_classes_count_the_flags_each_arm_removes_and_adds_against_h448(readout, arm):
    got = readout["rows"]["OP_CLASSES"]["value"]["candidates"][arm]
    removed = dict.fromkeys(OP_CLASSES, 0)
    added = dict.fromkeys(OP_CLASSES, 0)
    for cand, base in o.both_graded(o.gating(ship(arm)), o.gating(ship("h448"))):
        if base["flagged"] and not cand["flagged"]:
            removed[klass(base)] += 1
        elif cand["flagged"] and not base["flagged"]:
            added[klass(cand)] += 1
    assert got == {"removed": removed, "added": added}
    assert sum(removed.values()) > 0 and sum(added.values()) > 0
    # R1.9: a tashkeel flag with neither a swap nor a drop is a sukun only when its flag_tashkeel
    # row says so; the others (tanween, shaddah, madd) are ``other``.
    assert (removed["sukun"] + added["sukun"] > 0) and (removed["other"] + added["other"] > 0)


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
        eligible = sum(r["slots"][mark] for r in rows)
        drops = sum(1 for r in rows for d in r["drops"] if d[0] == mark)
        swaps = sum(1 for r in rows for s in r["swaps"] if s[0] == mark)
        same(got[mark], {
            "slots": slots, "commit_rate": None if slots == 0 else 1 - drops / slots,
            "accuracy": None if eligible == drops else 1 - swaps / (eligible - drops)})


def test_a_swap_on_a_protected_carrier_cannot_push_haraka_accuracy_below_zero(readout):
    """R1.7: kasra swaps sit on carriers ``drop_slots`` leaves out (``drop_slots["kasra"]`` is 0
    on every row), so dividing them by drop-eligible slots gave a negative accuracy."""
    for model in sfx.MODELS:
        line = readout["rows"]["PER_MARK"]["value"]["confirm_1"]["correct_recitation"][model][
            "haraka"]["kasra"]
        swaps = sum(1 for r in o.gating(drop_view(model)) if r["graded"]
                    for s in r["swaps"] if s[0] == "kasra")
        assert swaps > 0 and line["slots"] == 0
        assert line["accuracy"] is not None and 0.0 <= line["accuracy"] <= 1.0


def group(rows, key):
    out: dict = {}
    for r in rows:
        out.setdefault(key(r), []).append(r)
    return out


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


# --- PER_PAIR's catch side (R1.8) -------------------------------------------------------------

KEY = sfx.look_key()
VERDICT_ROWS = {r["id"]: r for r in sfx.look_verdicts()}
CELLS = so.answered_cells(KEY, {i: r["verdict"] for i, r in VERDICT_ROWS.items()})
CATCH_LABEL = "owner kind; the frozen labels do not name the pair or the vowel"


def catch_expected(model, kind, flag):
    words = {(r["key"], r["word"]): r for r in DATA.rows("look_words", model)}
    num, den = {}, {}
    for row in KEY:
        verdict = VERDICT_ROWS.get(row["id"])
        if (row["stratum"] not in sfx.G1_CELLS or verdict is None
                or verdict["verdict"] != "mistake" or kind not in verdict["kinds"]):
            continue
        word = words[(row["key"], row["word"])]
        den[row["id"]] = row["weight"]
        num[row["id"]] = row["weight"] * float(word["graded"] and word[flag])
    point = 100 * sum(num.values()) / sum(den.values())
    reps = 100 * so.cell_ratio(CELLS, num, den)
    return (len(den), sum(1 for i in den if num[i] > 0), point, *so.interval(point, reps))


@pytest.mark.parametrize("model", sfx.MODELS)
@pytest.mark.parametrize("kind", ["letter", "haraka"])
@pytest.mark.parametrize("scoring,flag", [("strict", "flagged"),
                                          ("shipped_default", "flagged_balanced")])
def test_per_pair_reports_the_catch_rate_by_the_owners_mistake_kind(
        readout, model, kind, scoring, flag):
    got = readout["rows"]["PER_PAIR"]["value"]["models"][model]["catch"][kind][scoring]
    mistakes, caught, point, lower, upper = catch_expected(model, kind, flag)
    assert (got["mistakes"], got["caught"]) == (mistakes, caught) and mistakes > 0
    assert (got["rate_pts"], got["lower"], got["upper"]) == pytest.approx(
        (point, lower, upper), abs=1e-9)


@pytest.mark.parametrize("run", ["readout", "bare"])
def test_per_pair_names_what_the_labels_cannot_support_and_labels_the_rest(request, run):
    value = request.getfixturevalue(run)["rows"]["PER_PAIR"]["value"]
    assert value["catch_label"] == CATCH_LABEL
    assert set(value["unavailable"]) == {"target_pairs", "swap_vs_drop"}
    assert all(isinstance(why, str) and "#381" in why for why in value["unavailable"].values())
    if run == "bare":
        assert isinstance(value["catch"], str) and "sites.json" in value["catch"]
    else:
        assert not any(name in ("pair", "swap", "vowel") for name in value["models"]["h448"]["catch"])


@pytest.mark.parametrize("run", ["readout", "bare"])
def test_every_sub_line_of_the_registry_is_computed_or_named(request, run):
    verdict_registry.check_complete(request.getfixturevalue(run)["rows"])
