"""The within-cell draw of the verdict readout's #340 and #381 rows (#348, PR 3a), written before
the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``training.verdict_stats.UnitDraw``; prereg §7: #340 and #381 are
"resampled within HT cell")
-------------------------------------------------------------------------------------------
``UnitDraw(cells)`` takes ``{cell name: iterable of unit ids}`` and builds ONE draw of B =
10,000 replicates over every unit of every cell, as ``verdict_readout_site_oracle`` defines it:
one ``numpy.random.default_rng(SEED_INT)``; the cells in sorted order of their names; for each
cell, ``n`` units (sorted by id) drawn with replacement, ``integers(0, n, size=(B, n))``. Every
statistic and every model of the set is evaluated against this one draw.
``ratios(num, den)`` takes per-unit dicts (absent units count zero) and returns each replicate's
Σnum / Σden, ``nan`` where the denominator is not positive. A unit outside the draw, or a unit
listed in two cells, is a ``ValueError``. ``SetDraw`` (the cluster draw) is unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

from training import verdict_readout_site_oracle as so
from training import verdict_stats

CELLS = {"b": ["u3", "u1", "u2", "u9"], "a": ["v2", "v1"], "c": ["w1"]}
NUM = {"u1": 2.0, "u2": 1.0, "u9": 4.0, "v1": 3.0, "w1": 1.5}
DEN = {"u1": 1.0, "u2": 1.0, "u3": 1.0, "u9": 2.0, "v1": 1.0, "v2": 1.0, "w1": 1.0}


def test_the_draw_is_the_oracles_whatever_the_order_the_cells_and_units_arrive_in():
    draw = verdict_stats.UnitDraw(CELLS)
    expected = so.cell_ratio({cell: sorted(units) for cell, units in CELLS.items()}, NUM, DEN)
    np.testing.assert_allclose(draw.ratios(NUM, DEN), expected, rtol=0, atol=1e-12)
    shuffled = verdict_stats.UnitDraw({"c": ["w1"], "a": ["v1", "v2"], "b": ["u9", "u2", "u1", "u3"]})
    np.testing.assert_array_equal(shuffled.ratios(NUM, DEN), draw.ratios(NUM, DEN))


def test_it_uses_the_verdict_seed_and_ten_thousand_replicates():
    ratios = verdict_stats.UnitDraw(CELLS).ratios(NUM, DEN)
    assert ratios.shape == (verdict_stats.REPLICATES,) == (10_000,)
    assert so.SEED_INT == verdict_stats.SEED_INT


def test_two_instances_agree_and_each_call_reuses_the_one_draw():
    first, second = verdict_stats.UnitDraw(CELLS), verdict_stats.UnitDraw(CELLS)
    np.testing.assert_array_equal(first.ratios(NUM, DEN), second.ratios(NUM, DEN))
    np.testing.assert_array_equal(first.ratios(NUM, DEN), first.ratios(NUM, DEN))
    # Two statistics on different unit subsets are evaluated on the same replicates.
    alone = {"u1": 1.0}
    both = first.ratios({"u1": 1.0, "v1": 1.0}, {"u1": 1.0, "v1": 1.0})
    only = first.ratios(alone, alone)
    assert np.all(both[~np.isnan(both)] == 1.0) and set(np.unique(only[~np.isnan(only)])) == {1.0}
    assert np.isnan(only).any() and not np.isnan(both).all()


def test_a_replicate_without_a_positive_denominator_is_undefined_not_zero():
    draw = verdict_stats.UnitDraw(CELLS)
    ratios = draw.ratios({"u1": 1.0}, {"u1": 1.0})
    assert np.isnan(ratios).any()
    assert np.all(np.isnan(draw.ratios(NUM, {})))


def test_a_unit_outside_the_draw_or_in_two_cells_is_refused():
    draw = verdict_stats.UnitDraw(CELLS)
    with pytest.raises(ValueError, match="u404"):
        draw.ratios({"u404": 1.0}, DEN)
    with pytest.raises(ValueError, match="u404"):
        draw.ratios(NUM, {"u404": 1.0})
    with pytest.raises(ValueError, match="cell"):
        verdict_stats.UnitDraw({"a": ["x", "y"], "b": ["y"]})


def test_the_bounds_of_a_unit_draw_use_the_adverse_endpoint_like_the_cluster_draw():
    ratios = verdict_stats.UnitDraw(CELLS).ratios({"u1": 1.0}, {"u1": 1.0})
    lower, upper = verdict_stats.bounds(ratios)
    assert (lower, upper) == (float("-inf"), float("inf"))
