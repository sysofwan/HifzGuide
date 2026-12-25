"""The flag-count rows of the verdict readout: H1, H2, H3, G4, G5, G6, the dial rows and the
record's lines (#348, PR 2), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``verdict_readout.run(run_dir)["rows"][id]["value"]``)
-------------------------------------------------------------------------------
Candidates are ``control`` and ``labels_sukun`` at τ = −∞, each read in its own grading: control
flag off, labels_sukun flag ON (prereg §3). Every interval is ``{"point", "lower", "upper"}`` from
one section-7 draw per set over the set's full cluster universe; flags are the strict (G4:
shipped-default, G5: lenient) flags of ``graded`` and ``flagged`` gating words, ratios are of flag
counts over the same pages, so "per page" cancels. ``verdicts[arm][id]`` is ``pass`` or ``fail``.

* **H1** ``candidates[arm]`` = candidate ÷ h448 + ``verdict``: pass iff point ≤ the record's
  ``h1.bar_point`` and upper < ``h1.bar_upper``. ``dial[model][str(tau)]`` for all four models and
  each τ of the record (never a literal): the model's flags kept at τ (flagged and margin > τ) ÷
  h448's flags at τ = −∞.
* **H2** ``labels_sukun_over_control`` (both flag on), ``control_flag_on_over_off`` and
  ``h448_flag_on_over_off``: intervals.
* **H3** ``candidates[arm]``: candidate ÷ base. No verdict.
* **G4** / **G5** ``candidates[arm]`` = ``{candidate_flags, h448_flags, verdict}``, pass iff the
  candidate's count ≤ h448's (shipped-default / lenient).
* **G6** ``candidates[arm]`` = ``{point, lower, upper, margin, verdict}``: qdat shipped-default
  flags per 1,000 graded words (each model over its own graded words), candidate − h448, qdat
  reciters as clusters; pass iff upper ≤ the record's ``g6.margin_per_1000``.
* **GRADED_COVERAGE** ``[model] = {"graded", "gating"}`` word counts of the model's own strict grading.
* **A3** / **A4** echo the record's chosen margins: ``margin_pts`` and the counts they rest on.
"""

from __future__ import annotations

import pytest

from training import verdict_readout_fixtures as fx
from training import verdict_readout_oracle as o

CONFIRM = fx.CONFIRM_1
ROWS = fx.all_rows()


def view(model, scoring, set_name=CONFIRM, flag=None, stream="checks"):
    return o.gating(ROWS[(set_name, model, scoring, flag or fx.SHIP_FLAG[model], stream)])


H448 = view("h448", "strict")
UNIVERSE = o.universe_of(H448)


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("flags"))


def value(readout, row_id):
    return readout["rows"][row_id]["value"]


def assert_interval(got, expected):
    assert (got["point"], got["lower"], got["upper"]) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("arm", fx.ARMS)
def test_h1_is_candidate_over_h448_with_the_signed_bar(readout, arm):
    got = value(readout, "H1")["candidates"][arm]
    expected = o.flag_ratio(UNIVERSE, view(arm, "strict"), H448)
    assert_interval(got, expected)
    point, _, upper = expected
    assert point <= 0.80 and upper < 1.00
    assert got["verdict"] == "pass"
    assert readout["verdicts"][arm]["H1"] == "pass"


def test_the_44_class_arm_is_read_flag_on_and_the_43_class_arm_flag_off(readout):
    flag_on = ROWS[(CONFIRM, "labels_sukun", "strict", "on", "checks")]
    stripped = ROWS[(CONFIRM, "labels_sukun", "strict", "off", "checks_sukun_stripped")]
    assert sum(map(o.flags, o.gating(flag_on))) != sum(map(o.flags, o.gating(stripped)))
    got = value(readout, "H1")["candidates"]["labels_sukun"]
    assert_interval(got, o.flag_ratio(UNIVERSE, o.gating(flag_on), H448))


@pytest.mark.parametrize("arm", fx.ARMS)
def test_h3_is_candidate_over_base_and_has_no_verdict(readout, arm):
    got = value(readout, "H3")["candidates"][arm]
    assert_interval(got, o.flag_ratio(UNIVERSE, view(arm, "strict"), view("base", "strict")))
    assert "verdict" not in got


def test_h2_attributes_the_grading_change_with_the_grading_held_fixed(readout):
    got = value(readout, "H2")

    def on(model):
        return o.gating(ROWS[(CONFIRM, model, "strict", "on", "checks")])

    def off(model):
        return o.gating(ROWS[(CONFIRM, model, "strict", "off", "checks")])

    assert_interval(got["labels_sukun_over_control"],
                    o.flag_ratio(UNIVERSE, on("labels_sukun"), on("control")))
    assert_interval(got["control_flag_on_over_off"],
                    o.flag_ratio(UNIVERSE, on("control"), off("control")))
    assert_interval(got["h448_flag_on_over_off"],
                    o.flag_ratio(UNIVERSE, on("h448"), off("h448")))


@pytest.mark.parametrize("model", fx.MODELS)
@pytest.mark.parametrize("tau", fx.TAUS)
def test_the_dial_keeps_only_flags_whose_margin_exceeds_tau(readout, model, tau):
    got = value(readout, "H1")["dial"][model][str(tau)]
    rows = view(model, "strict")
    expected = o.flag_ratio(UNIVERSE, rows, H448, num_value=lambda r: o.kept(r, tau))
    assert_interval(got, expected)


def test_a_higher_tau_never_keeps_more_flags(readout):
    for model in fx.MODELS:
        points = [value(readout, "H1")["dial"][model][str(tau)]["point"] for tau in fx.TAUS]
        assert points == sorted(points, reverse=True)
        assert points[-1] < value(readout, "H1")["dial"][model]["2"]["point"]


def test_the_dial_taus_come_from_the_record(tmp_path):
    taus = [1, 3, 5]
    rec = fx.record(tau={"values": taus, "no_dial_row": True, "replaced": True,
                         "owner_decision": {"date": "2026-12-24", "values": taus,
                                            "used_381": False}})
    dial = fx.readout(tmp_path, rec=rec)["rows"]["H1"]["value"]["dial"]
    assert set(dial["h448"]) == {"1", "3", "5"}


@pytest.mark.parametrize("arm", fx.ARMS)
@pytest.mark.parametrize("row_id, scoring", [("G4", "shipped_default"), ("G5", "lenient")])
def test_g4_and_g5_compare_flag_counts_with_h448s(readout, arm, row_id, scoring):
    got = value(readout, row_id)["candidates"][arm]
    assert got["candidate_flags"] == sum(map(o.flags, view(arm, scoring)))
    assert got["h448_flags"] == sum(map(o.flags, view("h448", scoring)))
    assert got["candidate_flags"] <= got["h448_flags"]
    assert got["verdict"] == "pass" == readout["verdicts"][arm][row_id]


@pytest.mark.parametrize("arm", fx.ARMS)
def test_g6_is_the_paired_qdat_difference_per_1000_graded_words(readout, arm):
    flag = fx.SHIP_FLAG[arm]
    cand = ROWS[(fx.QDAT, arm, "shipped_default", flag, "checks")]
    h448 = ROWS[(fx.QDAT, "h448", "shipped_default", "off", "checks")]
    universe = o.universe_of(h448)
    graded = lambda r: float(r["graded"])  # noqa: E731
    reps = 1000 * (o.ratio_replicates(universe, o.by_cluster(cand, o.flags),
                                      o.by_cluster(cand, graded))
                   - o.ratio_replicates(universe, o.by_cluster(h448, o.flags),
                                        o.by_cluster(h448, graded)))
    point = 1000 * (sum(map(o.flags, cand)) / sum(map(graded, cand))
                    - sum(map(o.flags, h448)) / sum(map(graded, h448)))
    got = value(readout, "G6")["candidates"][arm]
    assert_interval(got, (point, *o.bounds(reps)))
    assert got["margin"] == 30.0
    assert got["verdict"] == "pass" == readout["verdicts"][arm]["G6"]


def test_graded_coverage_is_each_models_own_graded_over_gating_words(readout):
    for model in fx.MODELS:
        rows = view(model, "strict")
        assert value(readout, "GRADED_COVERAGE")[model] == {
            "graded": sum(row["graded"] for row in rows), "gating": len(rows)}


def test_a3_and_a4_echo_the_margins_the_freeze_chose(readout):
    rec = fx.record()
    assert value(readout, "A3")["margin_pts"] == rec["g1"]["margin_pts"]
    assert value(readout, "A4")["margin_pts"] == rec["g2"]["margin_pts"]
    assert value(readout, "A4")["n_mid_word"] == rec["g2"]["n_mid_word"]


# --- a worse candidate fails the bars, and the bars read their numbers from the record ---------


def _worsen(model):
    def edit(rows):
        for key, file_rows in rows.items():
            if key[1] == model:
                for row in file_rows:
                    if row["graded"]:
                        row["flagged"] = True
    return edit


@pytest.fixture(scope="module")
def worse_control(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("worse"), edit=_worsen("control"))


def test_a_candidate_that_flags_everything_fails_h1_g4_g5_and_g6(worse_control):
    for row_id in ("H1", "G4", "G5", "G6"):
        assert worse_control["verdicts"]["control"][row_id] == "fail", row_id
        assert worse_control["verdicts"]["labels_sukun"][row_id] == "pass", row_id
    assert worse_control["rows"]["H1"]["value"]["candidates"]["control"]["point"] > 1.0


def test_g6_reads_its_margin_from_the_record(tmp_path, worse_control):
    upper = worse_control["rows"]["G6"]["value"]["candidates"]["control"]["upper"]
    assert upper > 10

    def with_margin(margin):
        return fx.record(g6={"se_per_1000": margin / 3.0, "margin_per_1000": margin})

    loose = fx.readout(tmp_path / "loose", rec=with_margin(upper + 10), edit=_worsen("control"))
    tight = fx.readout(tmp_path / "tight", rec=with_margin(upper - 10), edit=_worsen("control"))
    assert loose["verdicts"]["control"]["G6"] == "pass"
    assert tight["verdicts"]["control"]["G6"] == "fail"
