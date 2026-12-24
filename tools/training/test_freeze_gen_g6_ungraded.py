"""G6 accepts an item neither model graded a word of (#409, reviewer r1 R1.5).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``freeze_calc.g6_section``; prereg §5.2 G6, §6 line 289)
----------------------------------------------------------------------------------
G6 is the difference of pooled flags per 1,000 graded words, base minus h448, in a reciter-clustered
draw. ``aug_readout_metrics.false_flag_terms`` gives a word that was not graded no denominator;
nothing requires each model to grade something in every item. So an item with ``(flagged,
graded) == (0, 0)`` for a model is accepted and adds nothing to that model's draw. The section
refuses only when a **pooled** denominator is zero, or when a draw's denominator is zero (an
undefined replicate): ``ValueError`` matching "g6" for both.

Hand-worked (reviewer's case). Reciter A has two items: base ``(0, 0)`` and ``(0, 10)``, h448
``(1, 10)`` and ``(0, 10)``. Reciter B has one: base ``(1, 10)``, h448 ``(0, 10)``. A draw of
two reciters is AA, BB (probability 1/4 each) or AB / BA (1/2), and per 1,000 words:

* AA: base 0 / 20, h448 2 / 40: 0 - 50 = -50;  BB: base 2 / 20, h448 0 / 20: 100 - 0 = 100;
* AB: base 1 / 20 = 50, h448 1 / 30 = 33.33: 16.67.

The mean is 20.83, the second moment 3263.9, so SE = sqrt(2829.9) = 53.2 flags per 1,000;
``margin_per_1000 = 3.0 x SE`` and ``p_pass = Phi(3.0 - 1.96) = 0.8508``.
"""

from __future__ import annotations

import pytest

from training import freeze_calc
from training import freeze_fixtures as fixtures
from training import freeze_record

TOLERANCE = 0.05


def _item(reciter, base, h448) -> dict:
    return {"reciter": reciter, "base": base, "h448": h448}


def _reviewers_items() -> list[dict]:
    return [_item("A", (0, 0), (1, 10)), _item("A", (0, 10), (0, 10)),
            _item("B", (1, 10), (0, 10))]


def test_an_item_with_no_graded_word_is_accepted_and_the_se_is_the_hand_worked_one():
    g6 = freeze_calc.g6_section(_reviewers_items())

    assert g6["se_per_1000"] == pytest.approx(53.2, rel=TOLERANCE)
    assert g6["margin_per_1000"] == pytest.approx(3.0 * g6["se_per_1000"], rel=1e-12)
    assert g6["p_pass"] == pytest.approx(0.8508, abs=1e-4)


def test_the_ungraded_item_adds_nothing_to_the_draw():
    # Reciter A's two items pooled into one item give the same cluster sums, so the same draw.
    pooled = [_item("A", (0, 10), (1, 20)), _item("B", (1, 10), (0, 10))]

    assert freeze_calc.g6_section(_reviewers_items()) == freeze_calc.g6_section(pooled)


def test_item_order_does_not_matter():
    items = _reviewers_items()

    assert freeze_calc.g6_section(items) == freeze_calc.g6_section(list(reversed(items)))


def test_the_section_with_an_ungraded_item_passes_the_schema():
    g6 = freeze_calc.g6_section(_reviewers_items())
    record = fixtures.valid_record()
    record["g6"] = g6
    record["power"]["per_bar"]["G6"] = g6["p_pass"]

    assert freeze_record.validate(fixtures.reprice(record)) is None


def test_a_pooled_denominator_of_zero_is_refused():
    items = [_item("A", (0, 0), (1, 10)), _item("B", (0, 0), (0, 10))]

    with pytest.raises(ValueError, match="g6"):
        freeze_calc.g6_section(items)


def test_a_draw_with_no_graded_word_for_a_model_is_an_undefined_replicate():
    # Base graded words only in reciter A: every draw of B, B has no base denominator.
    items = [_item("A", (1, 10), (1, 10)), _item("B", (0, 0), (0, 10))]

    with pytest.raises(ValueError, match="g6"):
        freeze_calc.g6_section(items)
