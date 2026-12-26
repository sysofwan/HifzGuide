"""Section 7's clustered percentile bootstrap for the clean-tlog verdict readout (#348, PR 2).

One draw per evaluation set over that set's full cluster universe; every statistic and model of
the set is evaluated on the same replicates.  The seed, replicate count and adverse-endpoint rule
are the signed pre-registration's, never ``acceptance_stats.SEED`` or
``substitution_sizing.SEED``.
"""

from __future__ import annotations

import hashlib
from fractions import Fraction

import numpy as np

from training import acceptance_stats

REPLICATES = 10_000
SEED = "clean-tlog-verdict-2026-12"
SEED_INT = int.from_bytes(hashlib.sha256(SEED.encode("utf-8")).digest()[:8], "big")


class SetDraw:
    """One clustered bootstrap draw over a set's full, sorted cluster universe."""

    def __init__(self, universe):
        self.universe = tuple(sorted(set(universe)))
        self._position = {cluster: index for index, cluster in enumerate(self.universe)}
        resample = acceptance_stats.Resample.by_cluster(
            tuple(range(len(self.universe))),
            replicates=REPLICATES, seed=SEED_INT,
        )
        self.counts = resample.counts

    def _totals(self, per_cluster) -> np.ndarray:
        unknown = sorted(set(per_cluster) - set(self._position), key=repr)
        if unknown:
            raise ValueError(
                f"cluster {unknown[0]!r} is outside the draw universe {self.universe!r}"
            )
        vector = np.zeros(len(self.universe), dtype=float)
        for cluster, total in per_cluster.items():
            vector[self._position[cluster]] = float(total)
        return self.counts @ vector

    def ratios(self, num, den) -> np.ndarray:
        """Each replicate's Σnum / Σden, ``nan`` where the denominator is zero."""
        top = self._totals(num)
        bottom = self._totals(den)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                bottom > 0, top / np.where(bottom > 0, bottom, 1.0), np.nan
            )


class UnitDraw:
    """One within-cell bootstrap draw over every unit of every cell (prereg §7).

    Cells are resampled independently: cells in sorted order of their names, their unit ids
    sorted, each cell drawing ``n`` units with replacement per replicate from one seeded
    generator. Every statistic evaluated on the draw shares these replicates.
    """

    def __init__(self, cells):
        ordered = {cell: sorted(set(units)) for cell, units in cells.items()}
        seen: dict = {}
        for cell in sorted(ordered):
            for unit in ordered[cell]:
                if unit in seen:
                    raise ValueError(
                        f"unit {unit!r} is listed in cell {seen[unit]!r} and in cell {cell!r}"
                    )
                seen[unit] = cell
        self.cells = tuple(sorted(ordered))
        self._units = {cell: tuple(ordered[cell]) for cell in self.cells}
        self._known = set(seen)
        self._counts: dict = {}
        rng = np.random.default_rng(SEED_INT)
        for cell in self.cells:
            units = self._units[cell]
            size = len(units)
            if size == 0:
                self._counts[cell] = np.zeros((REPLICATES, 0), dtype=np.int64)
                continue
            draws = rng.integers(0, size, size=(REPLICATES, size))
            self._counts[cell] = np.stack(
                [(draws == k).sum(axis=1) for k in range(size)], axis=1
            )

    def _vector(self, per_unit: dict, units) -> np.ndarray:
        return np.array([float(per_unit.get(unit, 0.0)) for unit in units], dtype=float)

    def ratios(self, num, den) -> np.ndarray:
        """Each replicate's Σnum / Σden over the cell draws, ``nan`` where the denominator is 0."""
        for per_unit in (num, den):
            unknown = sorted((unit for unit in per_unit if unit not in self._known), key=repr)
            if unknown:
                raise ValueError(f"unit {unknown[0]!r} is outside the draw")
        top = np.zeros(REPLICATES, dtype=float)
        bottom = np.zeros(REPLICATES, dtype=float)
        for cell in self.cells:
            units = self._units[cell]
            if not units:
                continue
            counts = self._counts[cell]
            top = top + counts @ self._vector(num, units)
            bottom = bottom + counts @ self._vector(den, units)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                bottom > 0, top / np.where(bottom > 0, bottom, 1.0), np.nan
            )


def bounds(replicates: np.ndarray) -> tuple[float, float]:
    """Type-7 2.5th/97.5th percentiles; an undefined replicate is the adverse endpoint."""
    values = np.asarray(replicates, dtype=float)
    return (
        acceptance_stats.lower_bound(values),
        acceptance_stats.upper_bound(values),
    )


def gap_within_ceiling(hits_a, n_a, hits_b, n_b, ceiling_pts) -> bool:
    """True iff ``hits_a/n_a - hits_b/n_b <= ceiling_pts / 100``, in exact rationals.

    The ceiling is read as ``Fraction(str(value))``, never as a binary float, so an inclusive
    boundary is decided exactly (r1 R1.10).
    """
    if n_a == 0 or n_b == 0:
        return False
    gap = Fraction(hits_a, n_a) - Fraction(hits_b, n_b)
    return gap <= Fraction(str(ceiling_pts)) / 100
