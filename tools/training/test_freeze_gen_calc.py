"""The closed-form numbers of the clean-tlog freeze (#409, round 1), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
``training.freeze_calc`` holds one pure function per record section, each citing the signed
text it follows (architect r26 §12 as amended by principal r12; the signed documents win):

* ``g2_s4(n_mid_word) -> (g2, s4)`` -- amendment A4: margin -20 pts for ``100 <= n < 160`` and
  -15 pts from 160; SE = sqrt(0.40 / n); ``p_pass = Phi(|margin| / 100 / SE - 1.96)``; S4's
  ceiling is ``floor(0.05 n)`` (prereg §5.3). ``n`` outside 100-200 is refused.
* ``x1_section(discordant) -> dict`` -- prereg §5.3 and §6: ``k`` is the smallest integer >= 3
  with ``P(Bin(d, 1/2) <= floor((d + k) / 2)) >= 0.85``; ``p_pass`` is that probability.
* ``g1_section(report, *, blocks, listening_minutes=None, owner_amendment=None) -> dict`` --
  amendment A3. ``report`` is :func:`tadabur.look_mistake_power.power_check`'s output.
* ``hurdle_section(sizing, bar) -> dict`` for G8 and G9, read from the committed
  ``docs/substitution-sizing.json`` (prereg §5.2 and §6): never recomputed.
* ``planning_closures(sizing) -> {"h4", "h5"}`` -- the gap closure that gives 80% power:
  ``(1.96 + 0.8416) x SE_confirm / gap`` (prereg §5.2, "about 21%"; r26 §5).
* ``power_section(per_bar, *, demoted, h4, h5)`` -- prereg §6: the product runs over the bars
  not demoted; only G8 and G9 can be demoted.
* ``flag_cause_split(rows)`` -- prereg §6 / disclosure 5, from the committed look frame rows.
* ``s1_population(sites, rows)`` and ``s1_section(population_n)`` -- prereg §5.3 line 240-248
  with principal r12 §5: the **harness** engine. A panel site counts when the mushaf prescribes
  a haraka, the owner heard a haraka, and base's or h448's kept **strict** grade lists a
  ``dropped`` slot of the prescribed mark in the site's word.
* ``statistics_section()`` -- prereg §7: B = 10,000 and the verdict seed's integer.

The bootstrap sections (H1, G6) live in ``test_freeze_gen_bootstrap.py``. G3 and S3 (approved by
the owner on 2026-12-24) live in ``test_freeze_gen_g3.py`` and ``test_freeze_gen_s3.py``, the pins
in ``test_freeze_gen_pins.py``, G2's n from the take log in ``test_freeze_gen_g2_log.py``; the
input section is in ``test_freeze_gen_inputs.py``.
"""

from __future__ import annotations

import hashlib
import math
from statistics import NormalDist

import pytest

from training import freeze_calc
from training import freeze_fixtures as fixtures
from training import freeze_record

NORMAL = NormalDist()
CONFIRM_1_SCALE = math.sqrt(2828 / 5428)
SUKUN_PIN = "18d300b4f9fe15da9cf50108695849fc7c7c44fd"
REGRESSION_PIN = "028bc513eeb233caa7240a5c37c423da59f3d9d7"


def _accepted(**sections) -> None:
    """Put ``sections`` into the fixture record, re-price it, and require the schema's assent."""
    record = fixtures.valid_record()
    record.update(sections)
    fixtures.reprice(record)
    assert freeze_record.validate(record) is None


# --- G2 and S4 (amendment A4) ---------------------------------------------------------------


@pytest.mark.parametrize(("n", "margin_pts"), [(100, -20), (159, -20), (160, -15), (200, -15)])
def test_g2_margin_follows_n_with_its_step_at_160(n, margin_pts):
    g2, _ = freeze_calc.g2_s4(n)

    assert g2["n_mid_word"] == n
    assert g2["margin_pts"] == margin_pts
    assert g2["planning_discordant_per_100"] == 40


@pytest.mark.parametrize(("n", "p_pass"), [(100, 0.8854), (200, 0.9184)])
def test_g2_power_is_the_normal_approximation_at_the_planning_se(n, p_pass):
    # n=100: 0.20 / sqrt(0.40/100) - 1.96 = 1.2023, Phi = 0.8854; n=200: 0.15 / 0.04472 - 1.96
    # = 1.3941, Phi = 0.9184 (both above the 0.85 floor, as amendment A4 says).
    g2, _ = freeze_calc.g2_s4(n)

    assert g2["p_pass"] == pytest.approx(p_pass, abs=5e-4)


@pytest.mark.parametrize(("n", "ceiling"), [(100, 5), (159, 7), (160, 8), (197, 9), (200, 10)])
def test_s4_mirrors_g2s_n_with_a_ceiling_of_five_percent_rounded_down(n, ceiling):
    _, s4 = freeze_calc.g2_s4(n)

    assert s4 == {"n": n, "ceiling_sites": ceiling}


@pytest.mark.parametrize("n", [0, 99, 201])
def test_a_site_count_outside_the_recordable_range_is_refused(n):
    with pytest.raises(ValueError, match="100"):
        freeze_calc.g2_s4(n)


@pytest.mark.parametrize("n", [100, 159, 160, 200])
def test_the_g2_and_s4_sections_pass_the_schema(n):
    g2, s4 = freeze_calc.g2_s4(n)
    record = fixtures.valid_record()
    record["power"]["per_bar"]["G2"] = g2["p_pass"]

    _accepted(g2=g2, s4=s4, power=record["power"])


# --- X1 (prereg §5.3, §6) ------------------------------------------------------------------


@pytest.mark.parametrize(("discordant", "k", "p_pass"), [
    (0, 3, 1.0),            # no discordant take: every count passes
    (1, 3, 1.0),
    (4, 3, 15 / 16),        # P(Bin(4) <= 3)
    (6, 3, 57 / 64),        # P(Bin(6) <= 4) = 0.8906
    (8, 3, 219 / 256),      # P(Bin(8) <= 5) = 0.8555: just over the floor at k = 3
    (9, 3, 466 / 512),      # P(Bin(9) <= 6)
    (10, 4, 968 / 1024),    # k = 3 gives 848/1024 = 0.828 < 0.85; k = 4 gives P(Bin(10) <= 7)
    (11, 3, 1816 / 2048),   # P(Bin(11) <= 7) = 0.8867
    (12, 4, 3797 / 4096),   # k = 3 gives 0.806; k = 4 gives P(Bin(12) <= 8)
])
def test_x1_k_is_the_smallest_integer_from_three_that_the_exact_sign_test_passes(
        discordant, k, p_pass):
    section = freeze_calc.x1_section(discordant)

    assert section["discordant_base_h448"] == discordant
    assert section["k"] == k
    assert section["p_pass"] == pytest.approx(p_pass, abs=1e-12)


def test_x1_k_is_minimal_and_passes_for_every_count_up_to_sixty():
    # The signed definition, spelled out in exact fractions: independent of the code under test.
    for d in range(61):
        k = freeze_calc.x1_section(d)["k"]
        passes = [sum(math.comb(d, i) for i in range(0, (d + j) // 2 + 1)) / 2**d >= 0.85
                  for j in range(3, k + 1)]
        assert passes[-1], d
        assert not any(passes[:-1]), d


def test_x1_refuses_a_negative_count():
    with pytest.raises(ValueError, match="discordant"):
        freeze_calc.x1_section(-1)


def test_the_x1_section_passes_the_schema():
    record = fixtures.valid_record()
    section = {**freeze_calc.x1_section(10),
               "engine": record["x1"]["engine"], "sites": record["x1"]["sites"]}
    record["power"]["per_bar"]["X1"] = section["p_pass"]

    _accepted(x1=section, power=record["power"])


# --- G1 (amendment A3) ----------------------------------------------------------------------


def _report(**overrides) -> dict:
    """``look_mistake_power.power_check``'s keys, with the #381 pilot's committed numbers."""
    report = {"n": 42, "x": 40, "se_bootstrap": 0.03, "se_binomial": 0.04, "se": 0.04,
              "p10": 0.7294, "p15": 0.9711, "stop": True, "block_boundary": True,
              "answered": 150, "drawn": 150}
    report.update(overrides)
    return report


def test_g1_copies_the_power_check_and_chooses_minus_15_when_ten_points_fail():
    g1 = freeze_calc.g1_section(_report(), blocks=0)

    assert g1["cells"] == ["consonant", "shaddah", "skipped", "unrecorded"]
    assert (g1["n"], g1["x"]) == (42, 40)
    assert (g1["se_bootstrap"], g1["se_binomial"]) == (0.03, 0.04)
    assert (g1["p_10"], g1["p_15"]) == (0.7294, 0.9711)
    assert g1["margin_pts"] == -15
    assert g1["stop_reason"] == "power"
    assert g1["blocks"] == 0
    assert g1["listening_minutes"] is None
    assert g1["owner_amendment"] is None


@pytest.mark.parametrize(("p10", "p15", "margin_pts"), [
    (0.85, 0.99, -10),         # the floor is inclusive at ten points
    (0.99, 0.99, -10),
    (0.8499, 0.85, -15),       # and at fifteen
    (0.5, 0.9, -15),
])
def test_g1_margin_follows_the_first_power_check_that_reaches_85_percent(p10, p15, margin_pts):
    assert freeze_calc.g1_section(_report(p10=p10, p15=p15), blocks=1)["margin_pts"] == margin_pts


@pytest.mark.parametrize(("bootstrap", "binomial"), [(0.05, 0.04), (0.03, 0.04)])
def test_g1_uses_the_larger_of_its_two_standard_errors(bootstrap, binomial):
    larger = max(bootstrap, binomial)

    g1 = freeze_calc.g1_section(
        _report(se_bootstrap=bootstrap, se_binomial=binomial, se=larger), blocks=0)

    assert g1["se_used"] == larger


def test_g1_that_no_power_check_supports_needs_a_dated_owner_amendment():
    report = _report(p10=0.5, p15=0.84, stop=False)

    with pytest.raises(ValueError, match="owner amendment"):
        freeze_calc.g1_section(report, blocks=2, listening_minutes=250)


def test_g1_records_the_owner_amendment_and_its_margin():
    amendment = {"date": "2026-12-24", "margin_pts": -20, "reason": "owner chose -20 pts"}

    g1 = freeze_calc.g1_section(_report(p10=0.5, p15=0.84, stop=False), blocks=2,
                                listening_minutes=250, owner_amendment=amendment)

    assert g1["margin_pts"] == -20
    assert g1["owner_amendment"] == amendment
    assert g1["stop_reason"] == "cap"


def test_g1_without_a_power_stop_is_a_cap_stop_and_needs_the_minutes_listened():
    report = _report(stop=False)

    with pytest.raises(ValueError, match="listening_minutes"):
        freeze_calc.g1_section(report, blocks=2)
    g1 = freeze_calc.g1_section(report, blocks=2, listening_minutes=250)
    assert (g1["stop_reason"], g1["listening_minutes"]) == ("cap", 250)


def test_g1_cannot_be_built_from_a_check_with_no_standard_error():
    with pytest.raises(ValueError, match="se"):
        freeze_calc.g1_section(_report(se=None, se_bootstrap=None), blocks=0)


@pytest.mark.parametrize(("p10", "p15"), [(0.9, 0.99), (0.5, 0.9)])
def test_the_g1_section_passes_the_schema(p10, p15):
    g1 = freeze_calc.g1_section(_report(p10=p10, p15=p15), blocks=1)
    record = fixtures.valid_record()
    record["power"]["per_bar"]["G1"] = p10 if g1["margin_pts"] == -10 else p15

    _accepted(g1=g1, power=record["power"])


# --- G8 and G9 from the committed sizing (prereg §5.2, §6) ----------------------------------


def _guard(*, se_look=10.0, discordant=19, h448_rate=40.0, margin=None, demoted=False) -> dict:
    se_confirm = se_look * CONFIRM_1_SCALE
    return {"demoted": demoted, "difference": {"discordant": discordant, "se": se_look},
            "discordant": discordant, "h448_rate": h448_rate,
            "m": 3.6 * se_confirm if margin is None else margin,
            "se_confirm": se_confirm, "se_look": se_look}


def _sizing(*, g8=None, g9=None, **overrides) -> dict:
    sizing = {
        "seed": "clean-tlog-substitution-sizing-2026-12", "replicates": 10000,
        "pin_commit": SUKUN_PIN, "regression_commit": REGRESSION_PIN,
        "confirm_scale": CONFIRM_1_SCALE, "margin_factor": 3.6, "min_discordant": 10,
        "populations": {"gating": {
            "guards": {"G8": g8 or _guard(), "G9": g9 or _guard(se_look=0.5, h448_rate=7.9,
                                                                 discordant=520)},
            "models": {
                "base": {"strict": {"pooled_swaps": {"per_1000": 2.6},
                                    "pairs": {"ط→ق": {"per_1000": 15.5}}}},
                "h448": {"strict": {"pooled_swaps": {"per_1000": 7.8},
                                    "pairs": {"ط→ق": {"per_1000": 39.4}}}},
            }}},
    }
    sizing.update(overrides)
    return sizing


def test_a_hurdle_is_read_from_the_sizing_not_recomputed():
    section = freeze_calc.hurdle_section(_sizing(), "G8")

    assert section["se_look"] == 10.0
    assert section["se_confirm_1"] == pytest.approx(10.0 * CONFIRM_1_SCALE, rel=1e-12)
    assert section["margin"] == pytest.approx(3.6 * 10.0 * CONFIRM_1_SCALE, rel=1e-12)
    assert section["h448_look_rate"] == 40.0
    assert section["discordant"] == 19
    assert section["demoted"] is False
    assert section["demotion_reason"] is None
    # P(pass | no change) = Phi(3.6 - 1.96) = Phi(1.64) = 0.9495, by construction.
    assert section["p_pass"] == pytest.approx(0.9495, abs=1e-4)


def test_g8_and_g9_read_their_own_guard_entries():
    sizing = _sizing(g8=_guard(se_look=10.0), g9=_guard(se_look=0.5, h448_rate=7.9))

    assert freeze_calc.hurdle_section(sizing, "G9")["se_look"] == 0.5
    assert freeze_calc.hurdle_section(sizing, "G9")["h448_look_rate"] == 7.9


def test_a_bar_that_is_not_g8_or_g9_is_refused():
    with pytest.raises(ValueError, match="G8"):
        freeze_calc.hurdle_section(_sizing(), "G3")


@pytest.mark.parametrize("guard", [
    _guard(discordant=9, demoted=True),                       # fewer than 10 words differ
    _guard(se_look=10.0, h448_rate=20.0, demoted=True),       # margin 25.98 exceeds h448's rate
])
def test_a_demoted_hurdle_records_why(guard):
    section = freeze_calc.hurdle_section(_sizing(g8=guard), "G8")

    assert section["demoted"] is True
    assert isinstance(section["demotion_reason"], str) and section["demotion_reason"].strip()
    assert section["p_pass"] == pytest.approx(0.9495, abs=1e-4)


@pytest.mark.parametrize("guard", [
    _guard(discordant=9, demoted=False),                      # the rule demotes it, the file does not
    _guard(h448_rate=40.0, demoted=True),                     # the file demotes what the rule keeps
    _guard(margin=30.0),                                      # m is not 3.6 x se_confirm
])
def test_a_sizing_entry_that_contradicts_the_signed_rules_is_refused(guard):
    with pytest.raises(ValueError, match="G8"):
        freeze_calc.hurdle_section(_sizing(g8=guard), "G8")


@pytest.mark.parametrize("override", [
    {"pin_commit": "0" * 40}, {"regression_commit": "0" * 40}, {"margin_factor": 3.0},
    {"confirm_scale": 0.8}, {"min_discordant": 5},
])
def test_a_sizing_run_that_is_not_the_signed_one_is_refused(override):
    key = next(iter(override))

    with pytest.raises(ValueError, match=key):
        freeze_calc.hurdle_section(_sizing(**override), "G8")


@pytest.mark.parametrize("bar", ["G8", "G9"])
def test_a_hurdle_section_passes_the_schema(bar):
    section = freeze_calc.hurdle_section(_sizing(), bar)
    record = fixtures.valid_record()
    record["power"]["per_bar"][bar] = section["p_pass"]

    _accepted(**{bar.lower(): section, "power": record["power"]})


# --- H4 and H5's planning closure (prereg §5.2 and §6; r26 §5) -------------------------------


def test_the_planning_closures_are_the_gap_share_that_gives_eighty_percent_power():
    # H4: 2.8016 x 0.39 / (7.8 - 2.6) = 0.2101;  H5: 2.8016 x 7 / (39.4 - 15.5) = 0.8206.
    sizing = _sizing(g9=_guard(se_look=0.39 / CONFIRM_1_SCALE),
                     g8=_guard(se_look=7.0 / CONFIRM_1_SCALE))

    closures = freeze_calc.planning_closures(sizing)

    assert closures["h4"] == pytest.approx(0.2101, abs=2e-3)
    assert closures["h5"] == pytest.approx(0.8206, abs=2e-3)


def test_a_gap_that_is_not_positive_has_no_closure():
    sizing = _sizing()
    sizing["populations"]["gating"]["models"]["h448"]["strict"]["pooled_swaps"]["per_1000"] = 2.0

    with pytest.raises(ValueError, match="gap"):
        freeze_calc.planning_closures(sizing)


# --- the power table (prereg §6) -------------------------------------------------------------

PER_BAR = {"G1": 0.5, "G2": 0.5, "G3": 0.5, "G6": 0.5, "G8": 0.5, "G9": 0.5, "X1": 0.5}


def test_the_product_runs_over_every_bar_when_none_is_demoted():
    power = freeze_calc.power_section(PER_BAR, demoted=(), h4=0.2, h5=0.8)

    assert power["product"] == pytest.approx(0.5**7, rel=1e-12)
    assert power["per_bar"] == PER_BAR
    assert (power["h4"], power["h5"]) == (0.2, 0.8)


@pytest.mark.parametrize(("demoted", "bars"), [(("G8",), 6), (("G8", "G9"), 5), (("G9",), 6)])
def test_a_demoted_bar_stays_in_the_table_and_leaves_the_product(demoted, bars):
    power = freeze_calc.power_section(PER_BAR, demoted=demoted, h4=0.2, h5=0.8)

    assert power["product"] == pytest.approx(0.5**bars, rel=1e-12)
    assert set(power["per_bar"]) == set(PER_BAR)


def test_only_g8_and_g9_can_be_demoted_out_of_the_product():
    with pytest.raises(ValueError, match="G1"):
        freeze_calc.power_section(PER_BAR, demoted=("G1",), h4=0.2, h5=0.8)


def test_a_power_table_without_every_margin_bar_is_refused():
    with pytest.raises(ValueError, match="X1"):
        freeze_calc.power_section({k: v for k, v in PER_BAR.items() if k != "X1"},
                                  demoted=(), h4=0.2, h5=0.8)


def test_the_power_section_passes_the_schema():
    per_bar = {bar: 0.9 for bar in PER_BAR}

    power = freeze_calc.power_section(per_bar, demoted=(), h4=0.21, h5=0.82)

    record = fixtures.valid_record()
    assert freeze_record.validate({**record, "power": power}) is None


# --- the flag-cause split (prereg §6 and disclosure 5) ---------------------------------------


def _row(h448_causes, *, h448_flagged=True, base_flagged=False, base_graded=True) -> dict:
    return {"key": "k", "word": 1,
            "h448": {"causes": list(h448_causes), "flagged": h448_flagged, "graded": True},
            "base": {"causes": [], "flagged": base_flagged, "graded": base_graded}}


def test_the_cause_split_counts_words_by_h448s_causes_and_base_s_flag():
    rows = [
        *[_row(["other_consonant"]) for _ in range(3)],                     # h448-only
        *[_row(["other_consonant"], base_flagged=True) for _ in range(2)],  # both flag
        _row(["tashkeel"]),                                                 # h448-only
        _row(["tashkeel"], base_flagged=True),
        _row(["other_consonant", "tashkeel"]),                              # h448-only, mixed
        _row(["soft_pair"], base_graded=False),                             # base never graded it
        _row(["skipped"], base_flagged=True),
        *[_row([], h448_flagged=False, base_flagged=True) for _ in range(5)],
    ]

    split = freeze_calc.flag_cause_split(rows)

    # 10 words h448 flags: 5 carry only other_consonant, 2 only tashkeel; 6 are not base-flagged,
    # and 3 of those carry only other_consonant. A word base did not grade is not base-flagged.
    assert split == {"other_consonant_only_share": 0.5, "tashkeel_only_share": 0.2,
                     "h448_only_words": 6, "h448_only_other_consonant_only": 3}


def test_a_frame_with_no_h448_flag_has_no_split():
    with pytest.raises(ValueError, match="flag"):
        freeze_calc.flag_cause_split([_row([], h448_flagged=False)])


def test_the_cause_split_passes_the_schema():
    split = freeze_calc.flag_cause_split([_row(["other_consonant"]), _row(["tashkeel"])])

    _accepted(flag_cause_split=split)


# --- S1: the harness engine (prereg line 248, principal r12 §5) ----------------------------


def _site(site_id, key, word, prescribed, heard) -> dict:
    return {"id": site_id, "key": key, "word": word, "prescribed": prescribed, "heard": heard}


def _slots(model, scoring, key, word, *outcomes) -> dict:
    return {"model": model, "scoring": scoring, "key": key, "word": word,
            "slot_outcomes": [{"mark": mark, "outcome": outcome} for mark, outcome in outcomes]}


def test_s1_counts_a_site_when_either_model_drops_the_prescribed_mark_in_strict():
    sites = [
        _site("A", "k1", 3, "fatha", "fatha"),    # base drops it: counted
        _site("B", "k1", 5, "fatha", "fatha"),    # only h448 drops it: counted
        _site("C", "k2", 1, "damma", "damma"),    # both drop it: counted once
        _site("D", "k2", 2, "kasra", "kasra"),    # dropped only under shipped_default: no
        _site("E", "k3", 1, "fatha", "sukun"),    # the owner heard sukun: no
        _site("F", "k3", 2, "fatha", "unclear"),  # unclear: no
        _site("G", "k4", 1, "sukun", "fatha"),    # the mushaf has no haraka: no
        _site("H", "k4", 2, "fatha", "fatha"),    # the dropped slot is another mark: no
        _site("I", "k5", 1, "kasra", "kasra"),    # no grade of the word: no
        _site("J", "k5", 2, "damma", "kasra"),    # heard a different haraka: still a haraka
        _site("K", "k6", 1, "fatha", "fatha"),    # swapped, not dropped: no
    ]
    rows = [
        _slots("base", "strict", "k1", 3, ("fatha", "dropped")),
        _slots("h448", "strict", "k1", 3, ("fatha", "no_reported_error")),
        _slots("base", "strict", "k1", 5, ("fatha", "no_reported_error")),
        _slots("h448", "strict", "k1", 5, ("fatha", "dropped")),
        _slots("base", "strict", "k2", 1, ("damma", "dropped")),
        _slots("h448", "strict", "k2", 1, ("damma", "dropped")),
        _slots("base", "shipped_default", "k2", 2, ("kasra", "dropped")),
        _slots("base", "strict", "k2", 2, ("kasra", "no_reported_error")),
        _slots("base", "strict", "k3", 1, ("fatha", "dropped")),
        _slots("base", "strict", "k3", 2, ("fatha", "dropped")),
        _slots("base", "strict", "k4", 1, ("fatha", "dropped")),
        _slots("base", "strict", "k4", 2, ("damma", "dropped")),
        _slots("base", "strict", "k5", 2, ("damma", "dropped")),
        _slots("h448", "strict", "k6", 1, ("fatha", "swapped")),
    ]

    assert freeze_calc.s1_population(sites, rows) == 4   # A, B, C and J


def test_s1_has_no_population_without_sites():
    assert freeze_calc.s1_population([], []) == 0


@pytest.mark.parametrize(("n", "ceiling", "demoted"), [
    (0, 0, True), (8, 0, True), (19, 1, True), (20, 2, False), (94, 9, False),
])
def test_s1_ceiling_is_ten_percent_rounded_down_and_it_is_demoted_under_twenty(
        n, ceiling, demoted):
    assert freeze_calc.s1_section(n) == {
        "population_n": n, "ceiling_items": ceiling, "demoted": demoted, "engine": "harness"}


def test_the_s1_section_passes_the_schema():
    _accepted(s1=freeze_calc.s1_section(8))


# --- statistics (prereg §7) ------------------------------------------------------------------


def test_the_statistics_section_is_the_signed_one_with_the_verdict_seed_integer():
    expected_seed = int.from_bytes(
        hashlib.sha256(b"clean-tlog-verdict-2026-12").digest()[:8], "big")

    section = freeze_calc.statistics_section()

    assert section["seed_int"] == expected_seed
    assert {k: v for k, v in section.items() if k != "seed_int"} == {
        k: v for k, v in fixtures.valid_record()["statistics"].items() if k != "seed_int"}
    assert freeze_calc.VERDICT_SEED_INT == expected_seed


def test_the_statistics_section_passes_the_schema():
    _accepted(statistics=freeze_calc.statistics_section())
