"""The word- and slot-level rows of the verdict readout: G3, G8, G9, H4, H5 and the drop rates
(#348, PR 2), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``verdict_readout.run(run_dir)["rows"][id]["value"]``)
-------------------------------------------------------------------------------
Candidates are ``control`` and ``labels_sukun`` against h448, on fresh.confirm.1 gating words
graded by BOTH models (prereg §5.2 "Units and slots"), paired through one draw over all the
set's surahs, ``(key, word)`` identifying a word. Which file a model is read from:

* G8, G9, H4's wrong-vowel term and H5: the model's strict ship view (control flag off,
  labels_sukun flag ON, ``checks``);
* G3, H4's net term and the drop rates: the strict (drop rates also shipped_default) flag-off
  grading; for labels_sukun that is the ``checks_sukun_stripped`` stream (architect r25).

Units: **G8** events = a word whose ``pairs`` hold ``["ط","ق"]``, per 1,000 words with a ط
(``letters``); **G9** = ``len(swaps)`` per 1,000 ``slots``; **G3** = the share of ``drop_slots``
with no drop, in points. ``{"point", "lower", "upper"}`` are candidate − h448 on those units.

* **G8** / **G9** ``candidates[arm]``: the interval, the record's ``margin`` and ``demoted``, and
  ``verdict``: ``pass`` iff upper ≤ margin; ``reported`` (value still computed) when the record
  demotes the bar. Each model's own-set rate and ``graded`` count are in ``models``.
* **G3** ``candidates[arm]``: the interval, ``margin_pts`` = the record's ``g3.m3_pts`` and
  ``verdict``: pass iff lower ≥ −margin_pts.
* **H4** ``candidates[arm]``: ``wrong_vowel`` (G9's measure), ``net`` ((len(swaps) + len(drops))
  per 1,000 ``slots``, interval too), ``gap_closed`` (``point``/``lower``/``upper`` keys: the share
  of the base − h448 gap the candidate closes) and ``outcome`` (prereg §5.1): ``improved`` when
  wrong_vowel's upper < 0 and net's point ≤ 0; ``traded_for_empty_slots`` when upper < 0 and
  net's point > 0; ``worse`` when lower > 0; otherwise ``inconclusive``. No verdict.
* **H5** ``candidates[arm]``: G8's interval and ``outcome`` (amendment A6): ``improved`` when
  upper < 0, ``worse`` when lower > 0, otherwise ``inconclusive``. No verdict.
* **DROP_RATES** ``[model][scoring][mark]``: dropped slots per 1,000 ``drop_slots[mark]`` over
  gating graded words, ``None`` (not 0) without a denominator.
"""

from __future__ import annotations

import copy

import pytest

from training import freeze_fixtures as ff
from training import verdict_readout_fixtures as fx
from training import verdict_readout_oracle as o

CONFIRM = fx.CONFIRM_1
ROWS = fx.all_rows()
OUTCOMES = {"improved", "traded_for_empty_slots", "worse", "inconclusive"}


def rows_of(model, scoring="strict", *, flag=None, stream="checks"):
    return o.gating(ROWS[(CONFIRM, model, scoring, flag or fx.SHIP_FLAG[model], stream)])


def drop_view(model, scoring="strict"):
    stream = "checks_sukun_stripped" if model == "labels_sukun" else "checks"
    return rows_of(model, scoring, flag="off", stream=stream)


H448 = rows_of("h448")
UNIVERSE = o.universe_of(H448)


def paired(cand_rows, event, denominator, *, scale=1000.0, h448=None, universe=UNIVERSE):
    pairs = o.both_graded(cand_rows, h448 or H448)
    return o.paired_rate_difference(universe, pairs, event, denominator, scale=scale)


def commits(row):
    return o.drop_slots(row) - o.drops(row)


def net(row):
    return o.swaps(row) + o.drops(row)


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("slots"))


def value(readout, row_id):
    return readout["rows"][row_id]["value"]


def assert_interval(got, expected):
    assert (got["point"], got["lower"], got["upper"]) == pytest.approx(expected, rel=1e-9)


def test_the_synthetic_rows_distinguish_pairing_on_both_graded_from_each_models_own_words():
    cand = rows_of("control")
    own = o.paired_rate_difference(UNIVERSE, [(r, r) for r in cand], o.swaps, o.slots)
    assert paired(cand, o.swaps, o.slots)[0] != pytest.approx(own[0])


@pytest.mark.parametrize("arm", fx.ARMS)
def test_g9_is_the_wrong_vowel_rate_difference_on_words_graded_by_both(readout, arm):
    got = value(readout, "G9")["candidates"][arm]
    expected = paired(rows_of(arm), o.swaps, o.slots)
    assert_interval(got, expected)
    assert got["margin"] == 5.0 and got["demoted"] is False
    assert expected[2] <= 5.0
    assert got["verdict"] == "pass" == readout["verdicts"][arm]["G9"]
    assert value(readout, "G9")["models"][arm]["graded"] == sum(r["graded"] for r in rows_of(arm))


@pytest.mark.parametrize("arm", fx.ARMS)
def test_g8_is_the_tah_heard_as_qaf_rate_difference_on_words_graded_by_both(readout, arm):
    got = value(readout, "G8")["candidates"][arm]
    expected = paired(rows_of(arm), o.tah_to_qaf, o.has_tah)
    assert_interval(got, expected)
    assert expected[2] <= 5.0
    assert got["verdict"] == "pass" == readout["verdicts"][arm]["G8"]


@pytest.mark.parametrize("arm", fx.ARMS)
def test_g3_is_the_commit_rate_difference_in_points_read_flag_off_and_stripped(readout, arm):
    got = value(readout, "G3")["candidates"][arm]
    expected = paired(drop_view(arm), commits, o.drop_slots, scale=100.0,
                      h448=drop_view("h448"))
    assert_interval(got, expected)
    assert got["margin_pts"] == pytest.approx(5.0)
    assert expected[1] >= -5.0
    assert got["verdict"] == "pass" == readout["verdicts"][arm]["G3"]


def test_g3_fails_when_its_floor_is_tighter_than_the_lower_bound(tmp_path):
    out = fx.readout(tmp_path, rec=fx.record(g3=fx.g3_entry(3.0)))
    for arm in fx.ARMS:
        assert out["rows"]["G3"]["value"]["candidates"][arm]["lower"] < -3.0
        assert out["verdicts"][arm]["G3"] == "fail"


def test_the_stripped_stream_not_the_flag_on_stream_decides_the_44_class_arms_g3_and_drops():
    on = rows_of("labels_sukun")
    stripped = drop_view("labels_sukun")
    assert sum(map(o.drops, on)) != sum(map(o.drops, stripped))


@pytest.mark.parametrize("arm", fx.ARMS)
def test_h4_reads_wrong_vowels_and_the_net_haraka_rate(readout, arm):
    got = value(readout, "H4")["candidates"][arm]
    assert_interval(got["wrong_vowel"], paired(rows_of(arm), o.swaps, o.slots))
    assert_interval(got["net"], paired(drop_view(arm), net, o.slots, h448=drop_view("h448")))
    assert set(got["gap_closed"]) >= {"point", "lower", "upper"}
    assert got["outcome"] == "improved"
    assert "verdict" not in got


@pytest.mark.parametrize("arm", fx.ARMS)
def test_h5_reads_g8s_measure_with_the_three_outcomes_of_amendment_6(readout, arm):
    got = value(readout, "H5")["candidates"][arm]
    assert_interval(got, paired(rows_of(arm), o.tah_to_qaf, o.has_tah))
    assert got["outcome"] == "improved"
    assert "verdict" not in got
    assert "H5" not in readout["verdicts"][arm]


def test_the_drop_rates_are_per_1000_slots_of_the_mark_for_every_model_and_scoring(readout):
    for model in fx.MODELS:
        for scoring in ("strict", "shipped_default"):
            rows = drop_view(model, scoring)
            got = value(readout, "DROP_RATES")[model][scoring]
            for mark in o.HARAKAS:
                slots = sum(r["drop_slots"][mark] for r in rows)
                dropped = sum(d[0] == mark for r in rows for d in r["drops"])
                expected = None if slots == 0 else 1000 * dropped / slots
                assert got[mark] == (pytest.approx(expected) if expected is not None else None)
    assert value(readout, "DROP_RATES")["base"]["strict"]["kasra"] is None


# --- one draw over the set's whole universe ---------------------------------------------------


def test_g8_uses_the_draw_over_every_surah_though_one_has_no_tah_words(tmp_path):
    def no_tah_in_surah_3(rows):
        for key, file_rows in rows.items():
            if key[0] == CONFIRM:
                for row in file_rows:
                    if row["cluster"] == 3:
                        row["letters"] = {"ب": 1}
                        row["pairs"] = []

    out = fx.readout(tmp_path, edit=no_tah_in_surah_3)
    edited = fx.all_rows()
    no_tah_in_surah_3(edited)

    def view(model):
        flag = fx.SHIP_FLAG[model]
        return o.gating(edited[(CONFIRM, model, "strict", flag, "checks")])

    pairs = o.both_graded(view("control"), view("h448"))
    expected = o.paired_rate_difference(UNIVERSE, pairs, o.tah_to_qaf, o.has_tah)
    narrower = o.paired_rate_difference([1, 2, 4, 5, 6], pairs, o.tah_to_qaf, o.has_tah)
    assert expected[1:] != pytest.approx(narrower[1:])
    assert_interval(out["rows"]["G8"]["value"]["candidates"]["control"], expected)


# --- outcomes and verdicts on edited candidates ----------------------------------------------


def _edit_arms(change):
    def edit(rows):
        for key, file_rows in rows.items():
            if key[0] == CONFIRM and key[1] in fx.ARMS:
                for row in file_rows:
                    if row["graded"]:
                        change(row)
    return edit


def _everything_wrong(row):
    row["swaps"] = [["fatha", "damma", 0]]
    row["pairs"] = [["ط", "ق"]] if row["letters"].get("ط") else []


def _drops_everywhere(row):
    row["drops"] = [["fatha", 1]]


def _copy_h448(rows):
    index = {(r["key"], r["word"]): r
             for r in rows[(CONFIRM, "h448", "strict", "off", "checks")]}
    for key, file_rows in rows.items():
        if key[0] == CONFIRM and key[1] in fx.ARMS and key[2] == "strict":
            for row in file_rows:
                row.update(copy.deepcopy(index[(row["key"], row["word"])]))


@pytest.fixture(scope="module")
def worse(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("worse"), edit=_edit_arms(_everything_wrong))


@pytest.fixture(scope="module")
def traded(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("traded"), edit=_edit_arms(_drops_everywhere))


@pytest.fixture(scope="module")
def unchanged(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("unchanged"), edit=_copy_h448)


@pytest.mark.parametrize("arm", fx.ARMS)
def test_a_candidate_with_more_wrong_vowels_and_tah_swaps_is_worse_and_fails_g8_and_g9(worse, arm):
    assert worse["rows"]["H4"]["value"]["candidates"][arm]["outcome"] == "worse"
    assert worse["rows"]["H5"]["value"]["candidates"][arm]["outcome"] == "worse"
    assert worse["verdicts"][arm]["G8"] == "fail"
    assert worse["verdicts"][arm]["G9"] == "fail"


@pytest.mark.parametrize("arm", fx.ARMS)
def test_fewer_wrong_vowels_bought_with_empty_slots_is_traded_not_improved(traded, arm):
    got = traded["rows"]["H4"]["value"]["candidates"][arm]
    assert got["wrong_vowel"]["upper"] < 0 < got["net"]["point"]
    assert got["outcome"] == "traded_for_empty_slots"


@pytest.mark.parametrize("arm", fx.ARMS)
def test_a_candidate_identical_to_h448_is_inconclusive_everywhere(unchanged, arm):
    assert unchanged["rows"]["H4"]["value"]["candidates"][arm]["outcome"] == "inconclusive"
    assert unchanged["rows"]["H5"]["value"]["candidates"][arm]["outcome"] == "inconclusive"
    assert unchanged["verdicts"][arm]["G9"] == "pass"


def test_g8_and_g9_read_their_margins_from_the_record(tmp_path, worse):
    upper8 = worse["rows"]["G8"]["value"]["candidates"]["control"]["upper"]
    upper9 = worse["rows"]["G9"]["value"]["candidates"]["control"]["upper"]
    assert upper8 > 20 and upper9 > 20

    def record(delta):
        return fx.record(g8=fx.hurdle(upper8 + delta), g9=fx.hurdle(upper9 + delta))

    loose = fx.readout(tmp_path / "loose", rec=record(10), edit=_edit_arms(_everything_wrong))
    tight = fx.readout(tmp_path / "tight", rec=record(-10), edit=_edit_arms(_everything_wrong))
    for row_id in ("G8", "G9"):
        assert loose["verdicts"]["control"][row_id] == "pass"
        assert tight["verdicts"]["control"][row_id] == "fail"


def test_a_demoted_bar_is_computed_but_reported_not_judged(tmp_path):
    demoted = ff.hurdle(se_confirm_1=5.0 / 3.6, h448_look_rate=1.0, discordant=100, demoted=True,
                        demotion_reason="its margin exceeds h448's own rate")
    out = fx.readout(tmp_path, rec=fx.record(g9=demoted), edit=_edit_arms(_everything_wrong))
    got = out["rows"]["G9"]["value"]["candidates"]["control"]
    assert got["demoted"] is True and got["upper"] > 5.0
    assert out["verdicts"]["control"]["G9"] == "reported"
    assert out["verdicts"]["control"]["G8"] == "fail"
