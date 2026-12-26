"""A plain restatement of the site rows' statistics for the PR 3a tests (#348).

Test support, not production code. Like ``verdict_readout_oracle`` it rebuilds each draw from
the seed string and evaluates the registered statistic in loops, so a test compares the readout
with a second reading of the signed text and never with the readout's own helpers.

The within-cell draw (prereg §7: #340 and #381 are "resampled within HT cell") is DEFINED here,
and ``test_verdict_sites_draw`` pins it for ``verdict_stats.UnitDraw``: one
``numpy.random.default_rng(SEED_INT)``; the cells in sorted order of their names; for each cell,
``n`` units sorted by id are drawn with replacement, ``integers(0, n, size=(REPLICATES, n))``.
"""

from __future__ import annotations

import numpy as np

from training import verdict_readout_oracle as o

REPLICATES = o.REPLICATES
SEED_INT = o.SEED_INT


def cell_counts(cells: dict) -> dict:
    """``counts[cell][r, k]``: how often replicate ``r`` drew the ``k``-th (sorted) unit."""
    rng = np.random.default_rng(SEED_INT)
    out = {}
    for cell in sorted(cells):
        size = len(set(cells[cell]))
        draws = rng.integers(0, size, size=(REPLICATES, size))
        out[cell] = np.stack([(draws == k).sum(axis=1) for k in range(size)], axis=1)
    return out


def cell_totals(cells: dict, per_unit: dict) -> np.ndarray:
    """Each replicate's sum of a per-unit quantity over every cell's draw."""
    counts = cell_counts(cells)
    total = np.zeros(REPLICATES)
    for cell, units in cells.items():
        vector = np.array([float(per_unit.get(unit, 0.0)) for unit in sorted(set(units))])
        total = total + counts[cell] @ vector
    return total


def cell_ratio(cells: dict, num: dict, den: dict) -> np.ndarray:
    top, bottom = cell_totals(cells, num), cell_totals(cells, den)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(bottom > 0, top / np.where(bottom > 0, bottom, 1.0), np.nan)


def interval(point: float, replicates: np.ndarray) -> tuple:
    return (point, *o.bounds(replicates))


# --- G1 and its cells (#381) ------------------------------------------------------------------


def answered_cells(key_rows, verdicts) -> dict:
    cells: dict = {}
    for row in key_rows:
        if row["id"] in verdicts:
            cells.setdefault(row["stratum"], []).append(row["id"])
    return {cell: sorted(ids) for cell, ids in cells.items()}


def caught(row, tau=None) -> float:
    ok = row["graded"] and row["flagged"]
    return float(ok and (tau is None or row["margin"] > tau))


def retention_terms(key_rows, verdicts, words, strata, tau=None):
    """``(num, den)`` per unit id: Σ weight·mistake·caught and Σ weight·mistake."""
    num, den = {}, {}
    for row in key_rows:
        if row["stratum"] not in strata or row["id"] not in verdicts:
            continue
        mistake = float(verdicts[row["id"]] == "mistake")
        weight = row["weight"] * mistake
        den[row["id"]] = weight
        num[row["id"]] = weight * caught(words[(row["key"], row["word"])], tau)
    return num, den


def retention_difference(key_rows, verdicts, cells, strata, cand_words, h448_words,
                         tau=None, scale=100.0):
    """candidate − h448 retention (candidate optionally dialled at ``tau``), point and bounds."""
    cn, cd = retention_terms(key_rows, verdicts, cand_words, strata, tau)
    hn, hd = retention_terms(key_rows, verdicts, h448_words, strata, None)
    point = scale * (sum(cn.values()) / sum(cd.values()) - sum(hn.values()) / sum(hd.values()))
    reps = scale * (cell_ratio(cells, cn, cd) - cell_ratio(cells, hn, hd))
    return interval(point, reps)


# --- G2 (#341) --------------------------------------------------------------------------------


def take_flag(row, tau=None) -> float:
    return caught(row, tau)


def site_net(rows_by_site, tau=None) -> dict:
    """Per site: flagged on the drop take − flagged on the correct take (ungraded = not flagged)."""
    return {site: take_flag(takes["drop"], tau) - take_flag(takes["correct"], tau)
            for site, takes in rows_by_site.items()}


def by_site(rows, stratum="mid_word") -> dict:
    out: dict = {}
    for row in rows:
        if row["stratum"] == stratum:
            out.setdefault(row["site_id"], {})[row["intent"]] = row
    return out


def net_difference(universe, cand_net: dict, h448_net: dict, *, scale=100.0):
    """candidate − h448 mean net catch over the sites in ``cand_net`` (the same sites in both)."""
    den = {site: 1.0 for site in cand_net}
    point = scale * (sum(cand_net.values()) / len(cand_net)
                     - sum(h448_net.values()) / len(h448_net))
    reps = scale * (o.ratio_replicates(universe, cand_net, den)
                    - o.ratio_replicates(universe, h448_net, den))
    return interval(point, reps)
