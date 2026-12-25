"""The dial's bars, the displayed-flag lines and the row sub-lines of the verdict readout (#348,
PR 2, Sol r1 findings R1.2 and R1.3), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``verdict_readout.run(run_dir)``)
----------------------------------------------------------
**R1.2, a verdict per frozen dial value.** For ``model`` in h448, control and labels_sukun and
every τ of the record (``record["tau"]["values"]``, never a literal), the dial entry carries the
bar's verdict, judged against the UNDIALED h448 (τ = −∞) on the same draw, with the graded-word
denominators unchanged (a dial only removes flags, prereg §5.4):

* ``H1.dial[model][str(τ)]`` is the interval it already was plus ``verdict``: ``pass`` iff
  point ≤ ``h1.bar_point`` and upper < ``h1.bar_upper``;
* ``G4.dial`` / ``G5.dial`` ``[model][str(τ)]`` = ``{candidate_flags, h448_flags, verdict}``:
  ``candidate_flags`` counts the model's flags kept at τ (flagged and margin > τ) in the
  shipped-default / lenient file, ``h448_flags`` is h448's undialed count, pass iff
  ``candidate_flags <= h448_flags``;
* ``G6.dial[model][str(τ)]`` = ``{point, lower, upper, margin, verdict}``: kept flags per 1,000
  graded qdat words (the model's own graded words), minus h448's undialed rate, pass iff
  upper ≤ ``g6.margin_per_1000``.

``verdicts[arm][id]`` stays the undialed verdict. G3, G8 and G9 do not change with the dial: each
such value says ``invariant_across_dial: True`` and has no ``dial`` of its own.

**R1.3, displayed-flag G8 and G9.** ``G8.displayed[model][str(τ)]`` and ``G9.displayed[...]`` for
the same models and τ: the interval of candidate − h448 on the words graded by both (the ship
views, as G8/G9), where the candidate counts the measure's events only on words still shown as
flagged at τ (``kept``) and h448 counts them on the words it flags undialed, over the same
denominators (ط-words, ``slots``). Reported, so no ``verdict``; a demoted bar still carries it.

**R1.3, sub-lines and the citation.** ``verdict_registry.SUBLINES`` maps a row id to the names
the signed text requires inside its value; ``check_sublines(rows)`` raises ``ValueError`` naming
``"ID.subline"`` when a computed row lacks one, unless the row's ``value["deferred"]`` names it.
``run`` calls it. ``readout["citations"]["dose_response"]`` points at prereg §8's training
dose-response table (``source`` and the three ``weights``), cited and never re-derived.
"""

from __future__ import annotations

import pytest

from training import freeze_fixtures as ff
from training import verdict_readout_fixtures as fx
from training import verdict_readout_oracle as o
from training import verdict_registry

CONFIRM = fx.CONFIRM_1
ROWS = fx.all_rows()
DIAL_MODELS = ("h448", "control", "labels_sukun")


def view(model, scoring, rows=ROWS, set_name=CONFIRM):
    return o.gating(rows[(set_name, model, scoring, fx.SHIP_FLAG[model], "checks")])


H448 = view("h448", "strict")
UNIVERSE = o.universe_of(H448)
QDAT_H448 = ROWS[(fx.QDAT, "h448", "shipped_default", "off", "checks")]
QDAT_UNIVERSE = o.universe_of(QDAT_H448)


def worsen_control(rows):
    for key, file_rows in rows.items():
        if key[1] == "control":
            for row in file_rows:
                row["flagged"] = row["flagged"] or row["graded"]


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("dial"))


@pytest.fixture(scope="module")
def worse_control(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("dial-worse"), edit=worsen_control)


def value(out, row_id):
    return out["rows"][row_id]["value"]


def assert_interval(got, expected):
    assert (got["point"], got["lower"], got["upper"]) == pytest.approx(expected, rel=1e-9)


def edited(change):
    rows = fx.all_rows()
    change(rows)
    return rows


def expected_h1(model, tau, rows=ROWS):
    h448 = view("h448", "strict", rows)
    return o.flag_ratio(o.universe_of(h448), view(model, "strict", rows), h448,
                        num_value=lambda r: o.kept(r, tau))


def expected_h1_verdict(model, tau, rows=ROWS):
    point, _, upper = expected_h1(model, tau, rows)
    return "pass" if point <= 0.80 and upper < 1.00 else "fail"


def expected_flags(model, scoring, tau, rows=ROWS):
    kept = sum(o.kept(r, tau) for r in view(model, scoring, rows))
    return kept, sum(map(o.flags, view("h448", scoring, rows)))


def expected_g6(model, tau, rows=ROWS):
    flag = fx.SHIP_FLAG[model]
    cand = rows[(fx.QDAT, model, "shipped_default", flag, "checks")]
    h448 = rows[(fx.QDAT, "h448", "shipped_default", "off", "checks")]
    graded = lambda r: float(r["graded"])  # noqa: E731
    universe = o.universe_of(h448)
    reps = 1000 * (o.ratio_replicates(universe, o.by_cluster(cand, lambda r: o.kept(r, tau)),
                                      o.by_cluster(cand, graded))
                   - o.ratio_replicates(universe, o.by_cluster(h448, o.flags),
                                        o.by_cluster(h448, graded)))
    point = 1000 * (sum(o.kept(r, tau) for r in cand) / sum(map(graded, cand))
                    - sum(map(o.flags, h448)) / sum(map(graded, h448)))
    return (point, *o.bounds(reps))


# --- the synthetic dial really separates, so a verdict test can fail -------------------------


def test_the_worse_control_scenario_fails_undialed_and_passes_once_the_dial_is_high_enough():
    rows = edited(worsen_control)
    verdicts = {tau: expected_h1_verdict("control", tau, rows) for tau in fx.TAUS}
    assert verdicts == {2: "fail", 4: "pass", 8: "pass"}
    assert expected_flags("control", "shipped_default", 2, rows)[0] > \
        expected_flags("control", "shipped_default", 4, rows)[1]
    assert expected_g6("control", 2, rows)[2] > 30.0 > expected_g6("control", 4, rows)[2]


# --- R1.2: H1 -------------------------------------------------------------------------------


@pytest.mark.parametrize("model", DIAL_MODELS)
@pytest.mark.parametrize("tau", fx.TAUS)
def test_h1_dial_carries_the_bars_verdict_against_undialed_h448(readout, model, tau):
    got = value(readout, "H1")["dial"][model][str(tau)]
    assert_interval(got, expected_h1(model, tau))
    assert got["verdict"] == expected_h1_verdict(model, tau)


@pytest.mark.parametrize("tau", fx.TAUS)
def test_h1_dial_verdict_can_fail_where_the_undialed_bar_fails_and_pass_where_it_clears(
        worse_control, tau):
    rows = edited(worsen_control)
    got = value(worse_control, "H1")["dial"]["control"][str(tau)]
    assert got["verdict"] == expected_h1_verdict("control", tau, rows)
    assert worse_control["verdicts"]["control"]["H1"] == "fail"


# --- R1.2: G4, G5 ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", DIAL_MODELS)
@pytest.mark.parametrize("tau", fx.TAUS)
@pytest.mark.parametrize("row_id, scoring", [("G4", "shipped_default"), ("G5", "lenient")])
def test_g4_and_g5_dial_compare_kept_flags_with_undialed_h448(readout, row_id, scoring,
                                                              model, tau):
    got = value(readout, row_id)["dial"][model][str(tau)]
    kept, h448 = expected_flags(model, scoring, tau)
    assert got == {"candidate_flags": kept, "h448_flags": h448,
                   "verdict": "pass" if kept <= h448 else "fail"}


@pytest.mark.parametrize("row_id, scoring", [("G4", "shipped_default"), ("G5", "lenient")])
def test_g4_and_g5_dial_follow_a_worse_control_across_tau(worse_control, row_id, scoring):
    rows = edited(worsen_control)
    dial = value(worse_control, row_id)["dial"]["control"]
    for tau in fx.TAUS:
        kept, h448 = expected_flags("control", scoring, tau, rows)
        assert dial[str(tau)] == {"candidate_flags": kept, "h448_flags": h448,
                                  "verdict": "pass" if kept <= h448 else "fail"}
    assert {dial[str(tau)]["verdict"] for tau in fx.TAUS} == {"pass", "fail"}
    assert worse_control["verdicts"]["control"][row_id] == "fail"


# --- R1.2: G6 -------------------------------------------------------------------------------


@pytest.mark.parametrize("model", DIAL_MODELS)
@pytest.mark.parametrize("tau", fx.TAUS)
def test_g6_dial_is_the_kept_flag_rate_over_unchanged_graded_words(readout, model, tau):
    got = value(readout, "G6")["dial"][model][str(tau)]
    expected = expected_g6(model, tau)
    assert_interval(got, expected)
    assert got["margin"] == 30.0
    assert got["verdict"] == ("pass" if expected[2] <= 30.0 else "fail")


def test_g6_dial_rescues_an_arm_that_fails_undialed(worse_control):
    rows = edited(worsen_control)
    dial = value(worse_control, "G6")["dial"]["control"]
    assert worse_control["verdicts"]["control"]["G6"] == "fail"
    assert dial["2"]["verdict"] == "fail"
    assert dial["4"]["verdict"] == dial["8"]["verdict"] == "pass"
    assert_interval(dial["4"], expected_g6("control", 4, rows))


# --- R1.2: the dial taus are the record's, and the invariant bars are referenced ----------------


def test_every_dial_row_is_keyed_by_the_records_taus(tmp_path):
    taus = [1, 3, 5]
    rec = fx.record(tau={"values": taus, "no_dial_row": True, "replaced": True,
                         "owner_decision": {"date": "2026-12-24", "values": taus,
                                            "used_381": False}})
    out = fx.readout(tmp_path, rec=rec)
    for row_id in ("H1", "G4", "G5", "G6"):
        dial = value(out, row_id)["dial"]
        for model in DIAL_MODELS:
            assert set(dial[model]) == {"1", "3", "5"}, (row_id, model)
            assert all("verdict" in entry for entry in dial[model].values())
    for row_id in ("G8", "G9"):
        for model in DIAL_MODELS:
            assert set(value(out, row_id)["displayed"][model]) == {"1", "3", "5"}


@pytest.mark.parametrize("row_id", ["G3", "G8", "G9"])
def test_the_bars_the_dial_cannot_change_are_referenced_not_recomputed(readout, row_id):
    got = value(readout, row_id)
    assert got["invariant_across_dial"] is True
    assert "dial" not in got


@pytest.mark.parametrize("row_id", ["H1", "G4", "G5", "G6"])
def test_the_bars_the_dial_moves_do_not_claim_invariance(readout, row_id):
    assert "invariant_across_dial" not in value(readout, row_id)


# --- R1.3: displayed-flag G8 and G9 ---------------------------------------------------------


def displayed_expected(model, tau, measure, denominator):
    pairs = o.both_graded(view(model, "strict"), H448)
    return o.paired_rate_difference_two_events(
        UNIVERSE, pairs, lambda r: measure(r) * o.kept(r, tau), lambda r: measure(r) * o.flags(r),
        denominator)


@pytest.mark.parametrize("model", DIAL_MODELS)
@pytest.mark.parametrize("tau", fx.TAUS)
def test_displayed_g8_counts_tah_swaps_only_on_words_still_flagged(readout, model, tau):
    got = value(readout, "G8")["displayed"][model][str(tau)]
    assert_interval(got, displayed_expected(model, tau, o.tah_to_qaf, o.has_tah))
    assert "verdict" not in got


@pytest.mark.parametrize("model", DIAL_MODELS)
@pytest.mark.parametrize("tau", fx.TAUS)
def test_displayed_g9_counts_wrong_vowels_only_on_words_still_flagged(readout, model, tau):
    got = value(readout, "G9")["displayed"][model][str(tau)]
    assert_interval(got, displayed_expected(model, tau, o.swaps, o.slots))
    assert "verdict" not in got


def test_the_displayed_g9_line_moves_with_tau_and_leaves_the_undialed_bar_behind(readout):
    undialed = value(readout, "G9")["candidates"]["control"]["point"]
    points = [value(readout, "G9")["displayed"]["control"][str(tau)]["point"]
              for tau in fx.TAUS]
    assert len(set(points)) == len(fx.TAUS)
    assert points[-1] != pytest.approx(undialed)


def test_a_demoted_bar_still_reports_its_displayed_line(tmp_path):
    demoted = ff.hurdle(se_confirm_1=5.0 / 3.6, h448_look_rate=1.0, discordant=100,
                           demoted=True, demotion_reason="its margin exceeds h448's own rate")
    out = fx.readout(tmp_path, rec=fx.record(g9=demoted))
    assert out["verdicts"]["control"]["G9"] == "reported"
    got = value(out, "G9")["displayed"]["control"]["4"]
    assert_interval(got, displayed_expected("control", 4, o.swaps, o.slots))


# --- R1.3: required sub-lines, deferrals and the citation -----------------------------------

REQUIRED_SUBLINES = {
    "H1": {"candidates", "dial"}, "G4": {"candidates", "dial"}, "G5": {"candidates", "dial"},
    "G6": {"candidates", "dial"}, "G3": {"candidates", "models", "invariant_across_dial"},
    "G8": {"candidates", "models", "displayed", "invariant_across_dial"},
    "G9": {"candidates", "models", "displayed", "invariant_across_dial"},
    "H4": {"candidates", "models"},
}


@pytest.mark.parametrize("row_id", sorted(REQUIRED_SUBLINES))
def test_the_registry_names_the_sublines_each_row_must_carry(row_id):
    assert REQUIRED_SUBLINES[row_id] <= set(verdict_registry.SUBLINES[row_id])


@pytest.mark.parametrize("row_id", sorted(REQUIRED_SUBLINES))
def test_every_computed_row_carries_its_required_sublines(readout, row_id):
    assert set(value(readout, row_id)) >= set(verdict_registry.SUBLINES[row_id])


def complete_rows():
    return {row_id: {"status": "computed",
                     "value": {name: {} for name in verdict_registry.SUBLINES.get(row_id, ())}}
            for row_id in verdict_registry.ROWS}


def test_check_sublines_names_a_missing_subline_unless_the_row_defers_it():
    rows = complete_rows()
    verdict_registry.check_sublines(rows)
    del rows["G8"]["value"]["displayed"]
    with pytest.raises(ValueError, match=r"G8\.displayed"):
        verdict_registry.check_sublines(rows)
    rows["G8"]["value"]["deferred"] = ["displayed"]
    verdict_registry.check_sublines(rows)


def test_a_subline_added_to_the_registry_but_not_produced_fails_the_run(tmp_path, monkeypatch):
    monkeypatch.setitem(verdict_registry.SUBLINES, "H1",
                        (*verdict_registry.SUBLINES["H1"], "zz_new_line"))
    with pytest.raises(ValueError, match=r"H1\.zz_new_line"):
        fx.readout(tmp_path)


def test_the_readout_cites_the_signed_dose_response_table(readout):
    cited = readout["citations"]["dose_response"]
    assert "clean-tlog-preregistration.md" in cited["source"] and "§8" in cited["source"]
    assert cited["weights"] == [1.0, 0.5, 0.25]
