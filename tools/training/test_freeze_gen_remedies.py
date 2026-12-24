"""Owner remedies in the freeze: the S3 window and remedy dates (#409, round 2 corrections).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (architect r27 M1, M4 and §5)
-----------------------------------------------------
* **M1.** ``clean_tlog_freeze.assemble_record`` refuses, with a ``ValueError`` naming ``s3``, a
  record whose ``s3.unseen_slots`` is 100 to 400 inclusive unless ``remedies`` holds an
  ``owner_amendment`` whose ``bar`` is ``"S3"``. ``freeze_calc.s3_section`` may accept the remedy,
  but nothing else ties it to the record, and the schema cannot check it (its locked tests set
  ``unseen_slots`` to 199 and 200 directly, without remedies). A remedy for another bar does not
  count. A count outside the window needs none.
* **M4.** A remedy whose date is not a calendar date (``2026-13-40`` has the right shape) is
  refused wherever a remedy is read: ``s3_section``'s ``owner_remedy`` (``ValueError`` matching
  "owner remedy") and ``assemble_record``'s ``remedies`` (``ValueError`` naming the date).

The sections come from the schema fixture, so each test breaks one thing.
"""

from __future__ import annotations

from statistics import NormalDist

import pytest

from training import clean_tlog_freeze, freeze_calc
from training import freeze_fixtures as fixtures

REQUIRED = ("generator", "documents", "pins", "keepers", "inputs", "decode", "preconditions",
            "h1", "g1", "g2", "g3", "g6", "g8", "g9", "x1", "s1", "s3", "s4",
            "flag_cause_split", "a8")
REMEDY = {"kind": "owner_amendment", "bar": "S3", "commit": "a" * 40, "date": "2026-12-24"}


def _sections(unseen_slots: int) -> dict:
    template = fixtures.valid_record()
    sections = {name: template[name] for name in REQUIRED}
    sections["g6"] = {**template["g6"], "p_pass": NormalDist().cdf(3.0 - 1.96)}
    sections["s3"] = {**template["s3"], "unseen_slots": unseen_slots,
                      "demoted": unseen_slots < 200}
    return sections


def _assemble(unseen_slots: int, remedies=()) -> dict:
    return clean_tlog_freeze.assemble_record(
        _sections(unseen_slots), frozen_on="2026-12-24", h4=0.21, h5=0.85, remedies=remedies)


@pytest.mark.parametrize("unseen_slots", [100, 150, 199, 200, 400])
def test_a_projection_in_the_window_needs_an_s3_remedy_in_the_record(unseen_slots):
    with pytest.raises(ValueError, match="s3"):
        _assemble(unseen_slots)


@pytest.mark.parametrize("unseen_slots", [100, 199, 200, 400])
def test_the_s3_remedy_lets_the_window_through_and_is_recorded(unseen_slots):
    record = _assemble(unseen_slots, remedies=[REMEDY])

    assert record["remedies"] == [REMEDY]
    assert record["s3"]["unseen_slots"] == unseen_slots


@pytest.mark.parametrize("unseen_slots", [0, 99, 401, 1919])
def test_a_count_outside_the_window_needs_no_remedy(unseen_slots):
    assert _assemble(unseen_slots)["remedies"] == []


@pytest.mark.parametrize("remedy", [
    {**REMEDY, "bar": "G3"},
    {key: value for key, value in REMEDY.items() if key != "bar"},
    {**REMEDY, "kind": "note"},
])
def test_a_remedy_that_is_not_an_owner_amendment_for_s3_does_not_lift_the_window(remedy):
    with pytest.raises(ValueError):
        _assemble(150, remedies=[remedy])


# --- M4 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("date", ["2026-13-40", "2026-02-30", "2026-00-10"])
def test_s3_refuses_a_remedy_dated_with_a_day_that_does_not_exist(date):
    with pytest.raises(ValueError, match="owner remedy"):
        freeze_calc.s3_section(50, look_gating=100, confirm_1_gating=400,
                               owner_remedy={**REMEDY, "date": date})


@pytest.mark.parametrize("date", ["2026-13-40", "2026-02-30"])
def test_assembly_refuses_a_remedy_dated_with_a_day_that_does_not_exist(date):
    with pytest.raises(ValueError, match="date"):
        _assemble(1919, remedies=[{**REMEDY, "date": date}])
