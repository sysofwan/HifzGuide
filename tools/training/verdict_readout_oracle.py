"""An independent, plain-Python oracle for the verdict readout tests (#348, PR 2).

Test support, not production code. It restates prereg §7's statistics and §5's units in the
simplest form (loops and one ``numpy`` matrix product) so a test compares the readout with a
second reading of the signed text, never with the readout's own helpers. The draw is rebuilt
from the seed string here, not taken from ``acceptance_stats``.
"""

from __future__ import annotations

import hashlib

import numpy as np

REPLICATES = 10_000
SEED = "clean-tlog-verdict-2026-12"
SEED_INT = int.from_bytes(hashlib.sha256(SEED.encode("utf-8")).digest()[:8], "big")
HARAKAS = ("fatha", "damma", "kasra")


def counts(universe) -> np.ndarray:
    """``counts[r, k]``: how often replicate ``r`` drew the ``k``-th cluster of the sorted
    universe (one draw of ``len(universe)`` clusters with replacement per replicate)."""
    size = len(set(universe))
    draws = np.random.default_rng(SEED_INT).integers(0, size, size=(REPLICATES, size))
    return np.stack([(draws == k).sum(axis=1) for k in range(size)], axis=1)


def totals(universe, per_cluster: dict) -> np.ndarray:
    """Each replicate's sum of a per-cluster quantity (absent clusters count zero)."""
    order = sorted(set(universe))
    vector = np.array([float(per_cluster.get(cluster, 0.0)) for cluster in order])
    return counts(universe) @ vector


def ratio_replicates(universe, num: dict, den: dict) -> np.ndarray:
    top, bottom = totals(universe, num), totals(universe, den)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(bottom > 0, top / np.where(bottom > 0, bottom, 1.0), np.nan)


def bounds(replicates: np.ndarray) -> tuple[float, float]:
    """Type-7 2.5th and 97.5th percentiles; an undefined replicate is the adverse endpoint
    (-inf in the lower bound, +inf in the upper)."""
    low = np.where(np.isnan(replicates), -np.inf, replicates)
    high = np.where(np.isnan(replicates), np.inf, replicates)
    return float(np.percentile(low, 2.5)), float(np.percentile(high, 97.5))


def by_cluster(rows, value) -> dict:
    out: dict = {}
    for row in rows:
        out[row["cluster"]] = out.get(row["cluster"], 0.0) + value(row)
    return out


def universe_of(rows) -> list:
    return sorted({row["cluster"] for row in rows})


def gating(rows):
    return [row for row in rows if row["gating"]]


def flags(row) -> float:
    return float(row["graded"] and row["flagged"])


def kept(row, tau: float) -> float:
    return float(row["graded"] and row["flagged"] and row["margin"] > tau)


def both_graded(left, right):
    """The (left, right) rows of the words graded by both, paired on (key, word)."""
    index = {(row["key"], row["word"]): row for row in right}
    return [(row, index[(row["key"], row["word"])]) for row in left
            if row["graded"] and index[(row["key"], row["word"])]["graded"]]


def tah_to_qaf(row) -> float:
    return float(["ط", "ق"] in row["pairs"])


def has_tah(row) -> float:
    return float(row["letters"].get("ط", 0) > 0)


def swaps(row) -> float:
    return float(len(row["swaps"]))


def slots(row) -> float:
    return float(sum(row["slots"].values()))


def drops(row) -> float:
    return float(len(row["drops"]))


def drop_slots(row) -> float:
    return float(sum(row["drop_slots"].values()))


def paired_rate_difference(universe, pairs, event, denominator, *, scale=1000.0):
    """candidate − h448 of Σevent/Σdenominator on the paired (candidate, h448) rows, with its
    point and percentile bounds on one draw over ``universe``."""
    cand = [pair[0] for pair in pairs]
    h448 = [pair[1] for pair in pairs]
    cn, cd = by_cluster(cand, event), by_cluster(cand, denominator)
    hn, hd = by_cluster(h448, event), by_cluster(h448, denominator)
    point = scale * (sum(cn.values()) / sum(cd.values()) - sum(hn.values()) / sum(hd.values()))
    reps = scale * (ratio_replicates(universe, cn, cd) - ratio_replicates(universe, hn, hd))
    return (point, *bounds(reps))


def flag_ratio(universe, numerator_rows, denominator_rows, num_value=flags, den_value=flags):
    """Σ numerator flags ÷ Σ denominator flags: point and bounds on one draw."""
    num = by_cluster(numerator_rows, num_value)
    den = by_cluster(denominator_rows, den_value)
    point = sum(num.values()) / sum(den.values())
    return (point, *bounds(ratio_replicates(universe, num, den)))


def paired_rate_difference_two_events(universe, pairs, candidate_event, h448_event, denominator, *,
                                      scale=1000.0):
    """Like ``paired_rate_difference`` but each side counts its own event (the displayed-flag
    lines: the candidate's events only where its flag is still shown, h448's undialed)."""
    cand = [pair[0] for pair in pairs]
    h448 = [pair[1] for pair in pairs]
    cn, cd = by_cluster(cand, candidate_event), by_cluster(cand, denominator)
    hn, hd = by_cluster(h448, h448_event), by_cluster(h448, denominator)
    point = scale * (sum(cn.values()) / sum(cd.values()) - sum(hn.values()) / sum(hd.values()))
    reps = scale * (ratio_replicates(universe, cn, cd) - ratio_replicates(universe, hn, hd))
    return (point, *bounds(reps))
