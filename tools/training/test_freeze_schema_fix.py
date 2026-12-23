"""The freeze record schema corrected before the generator (#409) is written against it.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (principal r12 §1, §4, §5, §6; pre-registration §6 and line 248)
-----------------------------------------------------------------------------------------
* ``power.per_bar`` holds exactly the bars with a margin: G1, G2, G3, G6, G8, G9, X1. H1 has a
  bar but no margin, so it is neither in the 0.85 floor nor in the product.
* ``power.product`` is the product of ``power.per_bar`` over the bars not demoted. Only G8 and
  G9 can be demoted; a demoted bar stays in ``per_bar`` and leaves the product. The comparison
  has a tolerance, so the same product computed in another order is accepted.
* ``statistics.clusters.qdat`` is required and is ``"reciter"``.
* ``g3.se3_look`` is required, and ``g3.se3 == g3.se3_look * sqrt(2828 / 5428)``.
* ``s1.engine`` is required and is ``"harness"``.
* A per-bar power equal to its section's ``p_pass`` (G2, G3, G8, G9, X1; G6 has no ``p_pass``)
  is already pinned in ``test_freeze_record.py``.

Each rule is broken alone: the test repairs every other identity the edit would disturb, so the
refusal can only come from the rule under test, and it must name the rule's key.
"""

from __future__ import annotations

import math

import pytest

from training import freeze_fixtures as fixtures
from training import freeze_record

CONFIRM_1_SCALE = math.sqrt(2828 / 5428)
MARGIN_BARS = ("G1", "G2", "G3", "G6", "G8", "G9", "X1")


def _demoted_hurdle() -> dict:
    """A G8/G9 entry the signed rule demotes: fewer than 10 discordant words."""
    return fixtures.hurdle(discordant=5, demoted=True, demotion_reason="fewer than 10 discordant")


def _refused(record: dict, pattern: str) -> None:
    with pytest.raises(ValueError, match=pattern):
        freeze_record.validate(record)


def _accepted(record: dict) -> None:
    assert freeze_record.validate(record) is None


def _product(record: dict, *, leaving_out: tuple[str, ...] = ()) -> float:
    per_bar = record["power"]["per_bar"]
    return math.prod(p for bar, p in per_bar.items() if bar not in leaving_out)


# --- the fixture is the corrected record ----------------------------------------------------------


def test_the_valid_record_prices_exactly_the_bars_with_a_margin():
    record = fixtures.valid_record()

    assert tuple(record["power"]["per_bar"]) == MARGIN_BARS
    assert tuple(fixtures.BAR_NAMES) == MARGIN_BARS
    _accepted(record)


# --- H1 is not in the power floor or the product ----------------------------------------------------


@pytest.mark.parametrize("bar", MARGIN_BARS)
def test_a_bar_with_a_margin_must_have_its_power_recorded(bar):
    record = fixtures.valid_record()
    del record["power"]["per_bar"][bar]
    fixtures.reprice(record)

    _refused(record, rf"power\.per_bar\.{bar}")


def test_h1_power_is_refused_in_per_bar_even_when_it_would_clear_the_floor():
    record = fixtures.valid_record()
    record["power"]["per_bar"]["H1"] = 0.9

    _refused(record, r"power\.per_bar\.H1")


# --- power.product is the product over the bars not demoted ------------------------------------------


@pytest.mark.parametrize("product", [0.5, 0.9 ** 8, 0.0, 1.0, 0.9 ** 7 + 0.01, 0.9 ** 7 * 1.01])
def test_a_product_that_is_not_the_product_of_per_bar_is_refused(product):
    record = fixtures.valid_record()
    record["power"]["product"] = product

    _refused(record, r"power\.product")


def test_the_product_is_accepted_however_the_same_floats_are_multiplied():
    record = fixtures.valid_record()
    record["power"]["per_bar"].update(G1=0.9, G2=0.91, G3=0.93, G6=0.97, G8=0.88, G9=0.86, X1=0.99)
    for bar, section in {"G2": "g2", "G3": "g3", "G8": "g8", "G9": "g9", "X1": "x1"}.items():
        record[section]["p_pass"] = record["power"]["per_bar"][bar]
    record["g1"].update(p_10=0.9)
    reversed_order = 1.0
    for p in reversed(list(record["power"]["per_bar"].values())):
        reversed_order *= p
    record["power"]["product"] = reversed_order

    _accepted(record)


@pytest.mark.parametrize("bar", ["G8", "G9"])
def test_a_demoted_hurdle_leaves_the_product_but_stays_in_per_bar(bar):
    record = fixtures.valid_record()
    record[bar.lower()] = _demoted_hurdle()
    record["power"]["product"] = _product(record, leaving_out=(bar,))

    assert bar in record["power"]["per_bar"]
    _accepted(record)


@pytest.mark.parametrize("bar", ["G8", "G9"])
def test_a_product_that_still_counts_a_demoted_hurdle_is_refused(bar):
    record = fixtures.valid_record()
    record[bar.lower()] = _demoted_hurdle()
    record["power"]["product"] = _product(record)

    _refused(record, r"power\.product")


def test_a_product_that_leaves_out_a_hurdle_that_is_not_demoted_is_refused():
    record = fixtures.valid_record()
    record["power"]["product"] = _product(record, leaving_out=("G8",))

    _refused(record, r"power\.product")


def test_both_hurdles_demoted_leave_the_product_of_the_other_five():
    record = fixtures.valid_record()
    record["g8"] = _demoted_hurdle()
    record["g9"] = _demoted_hurdle()
    record["power"]["product"] = _product(record, leaving_out=("G8", "G9"))

    _accepted(record)


@pytest.mark.parametrize("bar", ["G1", "G2", "G3", "G6", "X1"])
def test_a_bar_that_cannot_be_demoted_is_always_in_the_product(bar):
    record = fixtures.valid_record()
    record["power"]["product"] = _product(record, leaving_out=(bar,))

    _refused(record, r"power\.product")


# --- statistics.clusters.qdat is "reciter" -------------------------------------------------------------


def test_the_qdat_cluster_unit_is_required():
    record = fixtures.valid_record()
    del record["statistics"]["clusters"]["qdat"]

    _refused(record, r"statistics\.clusters\.qdat")


@pytest.mark.parametrize("unit", ["surah", "site", "ayah", "Reciter", "reciter ", "", None, 161])
def test_the_qdat_cluster_unit_is_reciter_and_nothing_else(unit):
    record = fixtures.valid_record()
    record["statistics"]["clusters"]["qdat"] = unit

    _refused(record, r"statistics\.clusters\.qdat")


# --- g3.se3_look is required and se3 is its confirm.1 projection ------------------------------------------


def _with_g3_se3(record: dict, se3: float) -> dict:
    """Set ``g3.se3`` and keep ``m3_pts`` on its own identity, so only the se3 rule can break."""
    g3 = record["g3"]
    g3["se3"] = se3
    g3["m3_pts"] = g3["gap_pts"] + 3.6 * se3
    return record


def test_g3_se3_look_is_required():
    record = fixtures.valid_record()
    del record["g3"]["se3_look"]

    _refused(record, r"g3\.se3_look")


def test_g3_se3_look_must_be_a_number():
    record = fixtures.valid_record()
    record["g3"]["se3_look"] = "0.9"

    _refused(record, r"g3\.se3_look")


def test_g3_se3_is_se3_look_projected_to_confirm_1():
    record = fixtures.valid_record()
    record["g3"]["se3_look"] = 0.4
    _with_g3_se3(record, 0.4 * CONFIRM_1_SCALE)

    _accepted(record)


@pytest.mark.parametrize("factor", [1.0, 0.5, 1.01, 0.99, math.sqrt(5428 / 2828), 2828 / 5428])
def test_a_g3_se3_that_is_not_se3_look_times_the_projection_is_refused(factor):
    record = fixtures.valid_record()
    _with_g3_se3(record, record["g3"]["se3_look"] * factor)

    _refused(record, r"g3\.se3(?!_)")


# --- s1.engine is the harness -----------------------------------------------------------------------------


def test_s1_engine_is_required():
    record = fixtures.valid_record()
    del record["s1"]["engine"]

    _refused(record, r"s1\.engine")


@pytest.mark.parametrize("engine", ["site_outcomes", "committed_text", "Harness", "", None, 1])
def test_s1_engine_is_the_harness_and_nothing_else(engine):
    record = fixtures.valid_record()
    record["s1"]["engine"] = engine

    _refused(record, r"s1\.engine")


# --- R1.1: G6's optional p_pass agrees with its bar power ------------------------------------------


def test_an_absent_g6_p_pass_is_accepted():
    record = fixtures.valid_record()
    assert "p_pass" not in record["g6"]

    _accepted(record)


def test_a_g6_p_pass_matching_its_bar_power_is_accepted():
    record = fixtures.valid_record()
    record["g6"]["p_pass"] = record["power"]["per_bar"]["G6"]

    _accepted(record)


def test_a_g6_p_pass_that_disagrees_with_its_bar_power_is_refused():
    record = fixtures.valid_record()
    record["g6"]["p_pass"] = 0.1

    _refused(record, r"power\.per_bar\.G6")


def test_a_g6_p_pass_must_be_a_number():
    record = fixtures.valid_record()
    record["g6"]["p_pass"] = "0.9"

    _refused(record, r"g6\.p_pass")


# --- R1.2: the product comparison tolerates a provably different float ---------------------------


def test_a_product_one_ulp_away_from_the_computed_one_is_accepted():
    record = fixtures.valid_record()
    expected = _product(record)
    record["power"]["product"] = math.nextafter(expected, math.inf)

    assert record["power"]["product"] != expected
    _accepted(record)
