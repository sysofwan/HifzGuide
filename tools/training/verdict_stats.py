"""Section 7's clustered percentile bootstrap for the clean-tlog verdict readout (#348, PR 2).

One draw per evaluation set over that set's full cluster universe; every statistic and model of
the set is evaluated on the same replicates.  The seed, replicate count and adverse-endpoint rule
are the signed pre-registration's, never ``acceptance_stats.SEED`` or
``substitution_sizing.SEED``.
"""

from __future__ import annotations

import hashlib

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


def bounds(replicates: np.ndarray) -> tuple[float, float]:
    """Type-7 2.5th/97.5th percentiles; an undefined replicate is the adverse endpoint."""
    values = np.asarray(replicates, dtype=float)
    return (
        acceptance_stats.lower_bound(values),
        acceptance_stats.upper_bound(values),
    )
