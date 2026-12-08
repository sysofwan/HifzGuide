"""The clean tlog arms' Tadabur side: the exposure use ``clean_tlog.training`` (PRD #333 S4, #346),
written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* ``tadabur.exposure.CLEAN_TLOG_TRAINING == "clean_tlog.training"`` is a declared use, a PRD use
  and a training-and-tuning use, so it gets exactly the exclusions ``aug.training`` gets: the
  sealed panel's reciters, the bias score half's reciters, and every row that is or is tied to a
  recording of ``TRAINING_BARRED_USES`` (which holds ``planted_edit.eval``).
* The committed registry holds the use as a shard use: h448's own 345 ``--stream-shards``
  (``H448_STREAM_SHARDS``), membership ``exact``, not a shared baseline. The arms stream h448's
  shards, so no Tadabur recording is new to the model, but the exposure is recorded under its
  own id, never merged into ``aug.training`` (the record of C95's run).
"""

from __future__ import annotations

import pytest

from tadabur import exposure
from tadabur.exposure import (
    AUG_CONTROL,
    AUG_TRAINING,
    CLEAN_TLOG_TRAINING,
    H448_STREAM_SHARDS,
    PLANTED_EDIT_EVAL,
    PRD_USES,
    SEALED_PANEL,
    TRAINING_AND_TUNING_USES,
    TRAINING_BARRED_USES,
    USES,
    RowExclusion,
    excluded_reciters,
    load_registry,
    write_empty,
    write_use,
)
from tadabur.shard_reader import parse_shard_spec
from tadabur.test_exposure import _copied_registry, _row


def test_the_use_is_declared_under_its_id():
    assert CLEAN_TLOG_TRAINING == "clean_tlog.training"
    assert CLEAN_TLOG_TRAINING in USES


def test_the_use_gets_the_training_exclusions_of_the_augmentation_arms():
    assert CLEAN_TLOG_TRAINING in PRD_USES
    assert CLEAN_TLOG_TRAINING in TRAINING_AND_TUNING_USES
    assert CLEAN_TLOG_TRAINING not in (AUG_TRAINING, AUG_CONTROL)


def test_its_excluded_reciters_are_the_augmentation_arms(tmp_path):
    _copied_registry(tmp_path)
    write_use(SEALED_PANEL, [_row("p.wav", shard=39, row=0, reciter=77)], tmp_path)
    for use in load_registry(tmp_path).missing():
        write_empty(use, tmp_path)
    registry = load_registry(tmp_path)

    assert 77 in excluded_reciters(CLEAN_TLOG_TRAINING, registry)
    assert (excluded_reciters(CLEAN_TLOG_TRAINING, registry)
            == excluded_reciters(AUG_TRAINING, registry))
    assert (excluded_reciters(CLEAN_TLOG_TRAINING)
            == excluded_reciters(AUG_TRAINING))  # the committed registry


def test_it_drops_every_barred_recording_including_the_planted_edits_evaluation_half(tmp_path):
    _copied_registry(tmp_path)  # a truth site at (3, 7) with a probable copy at (21, 5)
    write_use(PLANTED_EDIT_EVAL, [_row("plant.wav", shard=50, row=2, reciter=13)], tmp_path)
    for use in load_registry(tmp_path).missing():
        write_empty(use, tmp_path)
    registry = load_registry(tmp_path)
    assert PLANTED_EDIT_EVAL in TRAINING_BARRED_USES

    exclusion = RowExclusion.for_use(CLEAN_TLOG_TRAINING, registry)

    rows = [((21, 4), {"reciter_id": 12}), ((21, 5), {"reciter_id": 12}),
            ((50, 2), {"reciter_id": 13}), ((22, 3), {"reciter_id": 14})]
    assert [source for source, row in rows if exclusion.keeps(source, row)] == [(21, 4), (22, 3)]
    assert exclusion.report()["excluded_by"][PLANTED_EDIT_EVAL] == 1
    assert exclusion.recordings == RowExclusion.for_use(AUG_TRAINING, registry).recordings


def test_the_committed_registry_records_the_use_over_h448s_own_shards():
    registry = load_registry()

    assert CLEAN_TLOG_TRAINING not in registry.missing()
    use = registry.shard_uses[CLEAN_TLOG_TRAINING]
    assert list(use.shards) == parse_shard_spec(H448_STREAM_SHARDS)
    assert len(use.shards) == 345
    assert use.membership == "exact"
    assert not use.shared_baseline
    # "the same exclusions as aug.training" is the acceptance's claim: pin the admitted rows,
    # not only that no excluded reciter is among them.
    aug = registry.shard_uses[AUG_TRAINING]
    assert use.shards == aug.shards
    assert use.rows_per_reciter == aug.rows_per_reciter
    assert CLEAN_TLOG_TRAINING not in registry.recordings
    exposure.require_complete(registry)


def test_the_committed_use_admits_no_excluded_reciter():
    registry = load_registry()

    admitted = set(registry.shard_uses[CLEAN_TLOG_TRAINING].rows_per_reciter)
    assert admitted
    assert not admitted & excluded_reciters(CLEAN_TLOG_TRAINING, registry)


@pytest.mark.parametrize("other", [AUG_TRAINING, AUG_CONTROL])
def test_the_use_is_a_record_of_its_own_not_a_copy_of_the_augmentation_runs(other):
    registry = load_registry()

    assert registry.shard_uses[other] is not registry.shard_uses[CLEAN_TLOG_TRAINING]
    assert registry.shard_uses[CLEAN_TLOG_TRAINING].note != registry.shard_uses[other].note
