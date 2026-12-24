"""G1's power in the table follows the margin the record carries (#409, reviewer r1 R1.4).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``clean_tlog_freeze.assemble_record``; amendment A3)
------------------------------------------------------------------------------
A3: ``P(m) = Phi(m / SE - 1.96)`` with ``SE`` the larger of the bootstrap and binomial SEs
(``g1.se_used``). ``power.per_bar.G1`` is the power of the margin the record carries:
the report's ``p_10`` for -10, its ``p_15`` for -15, and for an owner-amended margin
``Phi(|margin_pts| / 100 / se_used - 1.96)``, never ``p_15``. The joint product uses it.

Hand-worked (the reviewer's case): ``se_used = 0.075``, so ``p_10 = Phi(0.10 / 0.075 - 1.96) =
Phi(-0.6267) = 0.2654`` and ``p_15 = Phi(0.04) = 0.5160``, both under the 0.85 floor; a dated owner
amendment of -25 points gives ``Phi(0.25 / 0.075 - 1.96) = Phi(1.3733) = 0.9152``; a -30 point one
gives ``Phi(2.04) = 0.9793``.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import pytest

from training import clean_tlog_freeze, freeze_calc
from training import freeze_fixtures as fixtures

NORMAL = NormalDist()
REQUIRED = ("generator", "documents", "pins", "keepers", "inputs", "decode", "preconditions",
            "h1", "g1", "g2", "g3", "g6", "g8", "g9", "x1", "s1", "s3", "s4",
            "flag_cause_split", "a8")
SE = 0.075
G1_REMEDY = {"kind": "owner_amendment", "bar": "G1", "commit": "a" * 40, "date": "2026-12-24"}


def _g1(margin_pts: int) -> dict:
    return {**fixtures.valid_record()["g1"],
            "se_bootstrap": SE, "se_binomial": 0.04, "se_used": SE,
            "p_10": NORMAL.cdf(0.10 / SE - 1.96), "p_15": NORMAL.cdf(0.15 / SE - 1.96),
            "margin_pts": margin_pts, "stop_reason": "cap", "listening_minutes": 240,
            "owner_amendment": {"date": "2026-12-24", "margin_pts": margin_pts,
                                "reason": "the power check supports neither -10 nor -15"}}


def _assemble(g1: dict, remedies=()) -> dict:
    template = fixtures.valid_record()
    sections = {name: template[name] for name in REQUIRED}
    sections["g1"] = g1
    sections["g6"] = {**template["g6"], "p_pass": NORMAL.cdf(3.0 - 1.96)}
    return clean_tlog_freeze.assemble_record(
        sections, frozen_on="2026-12-24", h4=0.21, h5=0.85, remedies=remedies)


@pytest.mark.parametrize("margin_pts, expected", [(-25, 0.9152), (-30, 0.9793)])
def test_an_amended_margin_is_priced_at_that_margin(margin_pts, expected):
    record = _assemble(_g1(margin_pts))

    assert record["power"]["per_bar"]["G1"] == pytest.approx(
        NORMAL.cdf(abs(margin_pts) / 100 / SE - 1.96), rel=1e-12)
    assert record["power"]["per_bar"]["G1"] == pytest.approx(expected, abs=1e-4)


def test_the_amended_g1_power_is_not_p_15_and_does_not_trip_the_floor():
    record = _assemble(_g1(-25))     # no G1 remedy: the amended power is above 0.85

    assert record["g1"]["p_15"] == pytest.approx(0.5160, abs=1e-4)
    assert record["power"]["per_bar"]["G1"] > 0.85


def test_the_joint_product_uses_the_amended_power():
    record = _assemble(_g1(-25))

    per_bar = record["power"]["per_bar"]
    assert record["power"]["product"] == pytest.approx(math.prod(per_bar.values()), rel=1e-12)
    assert record["power"]["product"] > 0.5160 * math.prod(
        value for bar, value in per_bar.items() if bar != "G1")


def test_a_remedy_naming_g1_does_not_change_the_amended_power():
    plain = _assemble(_g1(-25))
    remedied = _assemble(_g1(-25), remedies=[G1_REMEDY])

    assert remedied["power"] == plain["power"]


def test_the_automatic_margins_keep_the_reports_probabilities():
    ten = fixtures.valid_record()["g1"]                       # p_10 0.9 at -10
    assert _assemble(ten)["power"]["per_bar"]["G1"] == ten["p_10"]

    fifteen = {**ten, "p_10": 0.8, "p_15": 0.95, "margin_pts": -15, "owner_amendment": None}
    assert _assemble(fifteen)["power"]["per_bar"]["G1"] == 0.95


def test_the_g1_section_for_an_amendment_is_what_g1_section_gives():
    report = {"se_bootstrap": SE, "se_binomial": 0.04, "p10": NORMAL.cdf(0.10 / SE - 1.96),
              "p15": NORMAL.cdf(0.15 / SE - 1.96), "n": 100, "x": 50, "stop": False}
    amendment = {"date": "2026-12-24", "margin_pts": -25, "reason": "owner amendment"}

    g1 = freeze_calc.g1_section(report, blocks=2, listening_minutes=240,
                                owner_amendment=amendment)

    assert (g1["margin_pts"], g1["se_used"]) == (-25, SE)
