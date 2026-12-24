"""The schema fields the owner's G3 and S3 choices add to ``clean-tlog-freeze/1`` (#409, round 2).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (owner approval of 2026-12-24; principal r12 wins over architect r26)
----------------------------------------------------------------------------------------------
* ``g3.gap_basis`` is required and is ``"own_set"``: the gap is each model's commit rate over its
  own graded words.
* ``g3.se3_basis`` is required and is ``"both_graded"``: the SE is the paired SE on the words both
  models graded.
* ``g3.gap_pts_both_graded`` and ``g3.m3_pts_both_graded`` are required numbers, reported beside
  the signed values and never gated.
* ``s3.basis`` is required and is ``"fresh_look_gating_scaled"``; ``s3.look_count`` is a required
  integer (the fresh.look unseen-slot count the projection scales).

Two identities are deliberately left to the generator, so the generator's tests enforce them:
``m3_pts_both_graded == gap_pts_both_graded + 3.6 x se3`` (the locked ``test_freeze_schema_fix``
edits ``se3`` and ``m3_pts`` alone) and ``unseen_slots == floor(look_count x 5428 / 2828)`` (the
200-slot demotion boundary is not reachable from a count, and ``test_freeze_record`` sets it
directly). The existing rules (``g3.se3``, ``g3.m3_pts``, ``s3.demoted``) stay as they are.
"""

from __future__ import annotations

import pytest

from training import freeze_fixtures as fixtures
from training import freeze_record


def _refused(record: dict, dotted: str) -> None:
    with pytest.raises(ValueError, match=dotted.replace(".", r"\.")):
        freeze_record.validate(record)


def test_the_fixture_carries_the_approved_g3_and_s3_fields():
    record = fixtures.valid_record()

    assert (record["g3"]["gap_basis"], record["g3"]["se3_basis"]) == ("own_set", "both_graded")
    assert record["s3"]["basis"] == "fresh_look_gating_scaled"
    assert freeze_record.validate(record) is None


@pytest.mark.parametrize("key", ["gap_basis", "se3_basis", "gap_pts_both_graded",
                                 "m3_pts_both_graded"])
def test_a_g3_section_without_an_approved_field_is_refused(key):
    record = fixtures.valid_record()
    del record["g3"][key]

    _refused(record, f"g3.{key}")


@pytest.mark.parametrize("key, value", [
    ("gap_basis", "both_graded"), ("gap_basis", ""), ("gap_basis", None),
    ("se3_basis", "own_set"), ("se3_basis", ""), ("se3_basis", None)])
def test_a_g3_basis_other_than_the_approved_one_is_refused(key, value):
    record = fixtures.valid_record()
    record["g3"][key] = value

    _refused(record, f"g3.{key}")


@pytest.mark.parametrize("key", ["gap_pts_both_graded", "m3_pts_both_graded"])
@pytest.mark.parametrize("value", ["0.1", None, True])
def test_the_reported_both_graded_values_must_be_numbers(key, value):
    record = fixtures.valid_record()
    record["g3"][key] = value

    _refused(record, f"g3.{key}")


@pytest.mark.parametrize("key", ["basis", "look_count"])
def test_an_s3_section_without_an_approved_field_is_refused(key):
    record = fixtures.valid_record()
    del record["s3"][key]

    _refused(record, f"s3.{key}")


@pytest.mark.parametrize("basis", ["labelled_sites_scaled", "fresh_look", "", None])
def test_an_s3_basis_other_than_the_approved_one_is_refused(basis):
    record = fixtures.valid_record()
    record["s3"]["basis"] = basis

    _refused(record, "s3.basis")


@pytest.mark.parametrize("value", [1000.0, "1000", None, True])
def test_the_s3_look_count_must_be_an_integer(value):
    record = fixtures.valid_record()
    record["s3"]["look_count"] = value

    _refused(record, "s3.look_count")
