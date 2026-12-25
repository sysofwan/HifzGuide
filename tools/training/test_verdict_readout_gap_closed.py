"""H4's ``gap_closed`` against the oracle (#348, PR 2).

The formula is the orchestrator's 2026-12-25 definition: ``(h448 - candidate) /
(h448 - base)`` on G9's measure, each difference on the words graded by both of its two models,
one shared draw per set; a replicate whose base gap is <= 0 is undefined and a non-positive
point base gap makes the value null with a reason.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from training import verdict_readout_fixtures as fx
from training import verdict_readout_oracle as o

CONFIRM = fx.CONFIRM_1
ROWS = fx.all_rows()


def rows_of(model, scoring="strict", *, flag=None, stream="checks"):
    return o.gating(ROWS[(CONFIRM, model, scoring, flag or fx.SHIP_FLAG[model], stream)])


H448 = rows_of("h448")
UNIVERSE = o.universe_of(H448)


def difference(candidate_rows):
    pairs = o.both_graded(candidate_rows, H448)
    cand = [pair[0] for pair in pairs]
    h448 = [pair[1] for pair in pairs]
    cn, cd = o.by_cluster(cand, o.swaps), o.by_cluster(cand, o.slots)
    hn, hd = o.by_cluster(h448, o.swaps), o.by_cluster(h448, o.slots)
    point = 1000.0 * (sum(cn.values()) / sum(cd.values())
                      - sum(hn.values()) / sum(hd.values()))
    reps = 1000.0 * (o.ratio_replicates(UNIVERSE, cn, cd)
                     - o.ratio_replicates(UNIVERSE, hn, hd))
    return point, reps


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("gap"))


@pytest.mark.parametrize("arm", fx.ARMS)
def test_h4_gap_closed_matches_the_oracle_share_of_the_base_h448_gap(readout, arm):
    got = readout["rows"]["H4"]["value"]["candidates"][arm]["gap_closed"]
    cand_point, cand_reps = difference(rows_of(arm))
    base_point, base_reps = difference(rows_of("base"))
    cand_gap_point, cand_gap_reps = -cand_point, -cand_reps
    base_gap_point, base_gap_reps = -base_point, -base_reps
    assert base_gap_point > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        replicates = np.where(
            base_gap_reps > 0,
            cand_gap_reps / np.where(base_gap_reps > 0, base_gap_reps, 1.0),
            np.nan,
        )
    expected = (cand_gap_point / base_gap_point, *o.bounds(replicates))
    assert (got["point"], got["lower"], got["upper"]) == pytest.approx(expected, rel=1e-9)
    assert "h448 - candidate" in got["formula"]
    assert "h448 - base" in got["formula"]


def test_a_non_positive_point_base_gap_is_null_with_a_reason(tmp_path):
    def copy_h448_into_base(rows):
        source = rows[(CONFIRM, "h448", "strict", "off", "checks")]
        rows[(CONFIRM, "base", "strict", "off", "checks")] = copy.deepcopy(source)

    out = fx.readout(tmp_path, edit=copy_h448_into_base)
    for arm in fx.ARMS:
        gap = out["rows"]["H4"]["value"]["candidates"][arm]["gap_closed"]
        assert gap["point"] is None
        assert gap["lower"] is None
        assert gap["upper"] is None
        assert gap["reason"].strip()
        assert "h448 - candidate" in gap["formula"]
