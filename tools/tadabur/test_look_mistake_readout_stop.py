"""The readout decision's A3 gate: no margin before the stop boundary is reached (#381)."""

from __future__ import annotations

from tadabur import look_mistake_readout as readout
from tadabur.look_mistake_power import STOP_N, STOP_P15


def test_a_high_p_value_before_stop_takes_no_margin_and_claims_no_freeze():
    power = {"n": 42, "x": 40, "p10": 0.99, "p15": 0.99, "stop": False}
    decision = readout.scale_up_decision(power)
    assert decision["stop"] is False
    assert decision["check_10_passes"] is False and decision["check_15_passes"] is False
    assert decision["g1_margin_pts"] is None
    assert decision["extension_1_needed"] is True
    text = readout.render_markdown(readout.build_readout([], {}, power))
    assert "freeze takes" not in text


def test_stop_below_the_minimum_n_takes_no_margin():
    power = {"n": STOP_N - 1, "x": 0, "p10": 0.99, "p15": 0.99, "stop": True}
    decision = readout.scale_up_decision(power)
    assert decision["stop"] is False
    assert decision["g1_margin_pts"] is None
    assert decision["extension_1_needed"] is True


def test_the_decision_reports_the_canonical_stop_constants():
    decision = readout.scale_up_decision(
        {"n": STOP_N, "x": 0, "p10": STOP_P15, "p15": STOP_P15, "stop": True})
    assert decision["bar"] == STOP_P15 and decision["minimum_n"] == STOP_N
    assert decision["stop"] is True
    assert decision["g1_margin_pts"] == 10
