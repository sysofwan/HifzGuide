"""Section 7's statistics for the verdict readout (#348, PR 2), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
``training.verdict_stats`` is the readout's only source of replicates and bounds:

* ``REPLICATES == 10_000``, ``SEED == "clean-tlog-verdict-2026-12"``, ``SEED_INT`` the first 8
  bytes of the seed's SHA-256 read big-endian. Neither ``acceptance_stats.SEED`` nor
  ``substitution_sizing.SEED`` is ever used (architect r24 §6).
* ``SetDraw(universe)`` is ONE draw per evaluation set over that set's FULL cluster universe
  (every surah of confirm.1 gating, every reciter of qdat, ...): ``counts[r, k]`` counts how often
  replicate ``r`` drew the ``k``-th cluster of the sorted universe. A statistic over a subset (the
  ط words, the words graded by both models) is evaluated on that same draw, with zero totals for
  the clusters it lacks, so every statistic and model share the draw's replicates.
* ``SetDraw.ratios(num, den)`` takes ``{cluster: total}`` mappings and returns each replicate's
  Σnum / Σden, ``nan`` where the denominator is zero. A cluster outside the universe is refused
  (``ValueError``), never dropped.
* ``bounds(replicates)`` is ``(lower, upper)``: type-7 2.5th and 97.5th percentiles, an undefined
  replicate taking the adverse endpoint (−∞ in the lower bound, +∞ in the upper).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from training import acceptance_stats
from training import verdict_readout_oracle as oracle
from training import verdict_stats

UNIVERSE = (1, 2, 3, 4, 5, 6)


def test_the_replicates_and_the_seed_are_section_7s():
    assert verdict_stats.REPLICATES == 10_000
    assert verdict_stats.SEED == "clean-tlog-verdict-2026-12"
    digest = hashlib.sha256(b"clean-tlog-verdict-2026-12").digest()
    assert verdict_stats.SEED_INT == int.from_bytes(digest[:8], "big")


def test_the_draw_is_the_seeded_clustered_resample_of_the_sorted_universe():
    draw = verdict_stats.SetDraw(tuple(reversed(UNIVERSE)))
    assert tuple(draw.universe) == UNIVERSE
    assert np.array_equal(draw.counts, oracle.counts(UNIVERSE))
    assert draw.counts.shape == (10_000, 6)
    assert (draw.counts.sum(axis=1) == 6).all()


def test_the_draw_does_not_use_the_acceptance_rules_seed():
    other = acceptance_stats.Resample.by_cluster(list(range(6)), replicates=10_000).counts
    assert not np.array_equal(verdict_stats.SetDraw(UNIVERSE).counts, other)


def test_ratios_match_the_oracle():
    num = {1: 3.0, 2: 0.0, 4: 5.0, 6: 1.0}
    den = {1: 10.0, 2: 4.0, 3: 6.0, 4: 8.0, 5: 2.0, 6: 9.0}
    got = verdict_stats.SetDraw(UNIVERSE).ratios(num, den)
    np.testing.assert_allclose(got, oracle.ratio_replicates(UNIVERSE, num, den), rtol=1e-12)


def test_a_subset_statistic_uses_the_full_universe_draw_not_its_own():
    # Cluster 3 has no ط words: a draw over the clusters that do would differ from the set's draw.
    num = {1: 2.0, 2: 1.0, 4: 3.0, 5: 1.0, 6: 2.0}
    den = {1: 5.0, 2: 4.0, 4: 6.0, 5: 3.0, 6: 5.0}
    full = verdict_stats.SetDraw(UNIVERSE).ratios(num, den)
    narrower = verdict_stats.SetDraw(tuple(sorted(den))).ratios(num, den)
    assert not np.allclose(np.nan_to_num(full), np.nan_to_num(narrower))
    np.testing.assert_allclose(full, oracle.ratio_replicates(UNIVERSE, num, den), rtol=1e-12)


def test_two_statistics_of_one_set_are_evaluated_on_the_same_replicates():
    draw = verdict_stats.SetDraw(UNIVERSE)
    ones = {cluster: 1.0 for cluster in UNIVERSE}
    twice = {cluster: 2.0 for cluster in UNIVERSE}
    assert np.array_equal(draw.ratios(twice, twice), draw.ratios(ones, ones))
    assert draw.ratios(ones, ones).tolist() == [1.0] * 10_000


def test_a_cluster_outside_the_universe_is_refused_not_dropped():
    with pytest.raises(ValueError, match="cluster"):
        verdict_stats.SetDraw(UNIVERSE).ratios({9: 1.0}, {1: 1.0})


def test_a_zero_denominator_replicate_is_undefined_not_zero():
    draw = verdict_stats.SetDraw((1, 2))
    got = draw.ratios({1: 1.0}, {1: 1.0})
    never_drew_one = draw.counts[:, 0] == 0
    assert never_drew_one.any()
    assert np.isnan(got[never_drew_one]).all()
    assert (got[~never_drew_one] == 1.0).all()


def test_bounds_are_type_7_percentiles():
    values = np.random.default_rng(7).normal(size=10_000)
    lower, upper = verdict_stats.bounds(values)
    assert lower == pytest.approx(np.percentile(values, 2.5))
    assert upper == pytest.approx(np.percentile(values, 97.5))


def test_a_few_undefined_replicates_move_the_bounds_to_the_adverse_endpoint_value():
    values = np.random.default_rng(8).normal(size=10_000)
    values[:100] = np.nan
    lower, upper = verdict_stats.bounds(values)
    assert (lower, upper) == pytest.approx(oracle.bounds(values))
    assert np.isfinite(lower) and np.isfinite(upper)
    assert lower < np.nanpercentile(values, 2.5)
    assert upper > np.nanpercentile(values, 97.5)


def test_many_undefined_replicates_make_the_bounds_infinite_on_both_sides():
    values = np.random.default_rng(9).normal(size=10_000)
    values[:300] = np.nan
    lower, upper = verdict_stats.bounds(values)
    assert lower == -np.inf
    assert upper == np.inf
