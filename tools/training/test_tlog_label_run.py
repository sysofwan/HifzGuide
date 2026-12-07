"""The real-run driver: the walk prefix, the sealed-row guard, per-shard resume and the label set
(``tlog_label_run.run_labels``; #342 labeller-run, PR b).

Committed before the code and **locked**: later turns may add tests but never weaken or rewrite
these. Architect r9 R1/R2/R4/R5 and principal r4. Pinned here, on ``tlog_label_run_fixtures``'
world (ten v2 rows in three shards, a schedule of width 2, a fake teacher, identifier and stream):

* ``MAX_WALK_ROWS`` is :data:`tadabur.tlog_fresh.WALK_CONSUMED_ROWS` (149,543). ``walk_prefix(rows,
  schedule, n)`` is the first ``n`` rows of :func:`tadabur.tlog_schedule.interleave_order` and
  refuses ``n < 1``, ``n`` above the rows and ``n`` above ``MAX_WALK_ROWS``.
* ``require_label_rows(rows, *, v2_rows, sealed_keys)`` refuses (``ValueError`` naming the key) a row
  that is not a ``tlog.training.v2`` row or whose key is a sealed (fresh/old look or confirm) key.
* ``run_labels(*, v2_rows, sealed_keys, schedule, n, config, decoder, identify, reference_of, stream,
  load_audio, cache_dir, groups_dir, out_dir, phonetizer_version, code_commit) -> manifest path``
  labels exactly the walk prefix, **one shard at a time** (``stream(f"data/{shard_file}.parquet",
  cache_dir)`` yields the shard's rows in order, each ``{"audio": {"bytes": ...}}``; the bytes must hash
  to the row's ``audio_sha256`` before ``load_audio(bytes)`` decodes them; rows outside the prefix are
  skipped unread), keeps each finished shard in ``groups_dir`` (the resume unit) and then writes one
  ``tlog_labels.write_label_set``: base teacher the only parent, ``inputs`` and ``parameters`` as
  pinned below. Every prefix row has exactly one record, in shard-then-row order. A sealed or
  non-v2 prefix row refuses before any shard is opened or clip decoded.
* resume: a rerun with the same ``groups_dir`` decodes nothing it already finished and writes
  identical bytes; a group written for other inputs (config, rows, audio digests, teacher
  fingerprint) is refused with ``ValueError``, never reused; a killed run leaves only finished groups
  (no temporary files).
"""

from __future__ import annotations

import json
from itertools import islice
from pathlib import Path

import pytest

from tadabur import tlog_fresh, tlog_ident, tlog_pool, tlog_schedule
from tadabur.tlog_index import sha256_file
from training import lineage
from training import tlog_label_run as run
from training import tlog_label_run_fixtures as fx
from training import tlog_labels

CONFIG = run.RunConfig(unsure_margin=1.0, max_sukun_frames=2, hop_samples=fx.HOP,
                       d_max_seconds=fx.D_MAX)


def _run(world, tmp_path, **overrides):
    return run.run_labels(**{**world.kwargs(tmp_path, CONFIG), **overrides})


def _records(manifest_path):
    return list(tlog_labels.read_label_set(manifest_path))


def _keys(records):
    return [(r["key"]["split"], r["key"]["shard_file"], r["key"]["row"]) for r in records]


def _group_files(directory):
    return sorted(p for p in Path(directory).rglob("*") if p.is_file())


# --- the walk prefix ------------------------------------------------------------------------------


def test_the_prefix_cap_is_the_frozen_walks_consumed_head():
    assert run.MAX_WALK_ROWS == tlog_fresh.WALK_CONSUMED_ROWS == 149_543


@pytest.mark.parametrize("n", [1, 4, 9, 10])
def test_the_walk_prefix_is_the_first_rows_of_the_frozen_interleave(n):
    world = fx.World()

    prefix = run.walk_prefix(world.v2_rows, world.schedule, n)

    assert prefix == list(islice(tlog_schedule.interleave_order(world.v2_rows, world.schedule), n))


@pytest.mark.parametrize("n", [0, -1, 11])
def test_a_prefix_outside_the_rows_is_refused(n):
    world = fx.World()

    with pytest.raises(ValueError):
        run.walk_prefix(world.v2_rows, world.schedule, n)


def test_a_prefix_beyond_the_frozen_head_is_refused_even_when_the_rows_could_hold_it(monkeypatch):
    world = fx.World()
    monkeypatch.setattr(run, "MAX_WALK_ROWS", 5)

    assert len(run.walk_prefix(world.v2_rows, world.schedule, 5)) == 5
    with pytest.raises(ValueError):
        run.walk_prefix(world.v2_rows, world.schedule, 6)


# --- the sealed-row guard ---------------------------------------------------------------------------


def test_rows_of_the_v2_set_that_are_not_sealed_pass():
    world = fx.World()

    run.require_label_rows(world.prefix, v2_rows=world.v2_rows, sealed_keys=world.sealed_keys)


def test_a_row_that_is_not_a_v2_row_is_refused_by_key():
    world = fx.World()
    foreign = {"split": "clean", "shard_file": "clean-12345-of-00411", "row": 7}

    with pytest.raises(ValueError, match="clean-12345-of-00411"):
        run.require_label_rows([*world.prefix, foreign], v2_rows=world.v2_rows,
                               sealed_keys=world.sealed_keys)


def test_a_sealed_key_is_refused_even_if_it_is_also_a_v2_row():
    world = fx.World()
    sealed = tlog_pool.row_key(world.prefix[3])

    with pytest.raises(ValueError, match=world.prefix[3]["shard_file"]):
        run.require_label_rows(world.prefix, v2_rows=world.v2_rows, sealed_keys={sealed})


def test_a_sealed_prefix_row_stops_the_run_before_any_shard_is_opened(tmp_path):
    world = fx.World()
    sealed = {tlog_pool.row_key(world.prefix[2])}

    with pytest.raises(ValueError):
        _run(world, tmp_path, sealed_keys=sealed)

    assert world.stream.opened == [] and world.teacher.whole_calls == []
    assert not (tmp_path / "labels").exists()


def test_a_sealed_row_outside_the_prefix_does_not_stop_the_run(tmp_path):
    world = fx.World()
    outside = {tlog_pool.row_key(world.order[9])}

    _run(world, tmp_path, sealed_keys=outside)


# --- the label set ------------------------------------------------------------------------------------


def test_every_prefix_row_has_one_record_in_shard_then_row_order(tmp_path):
    world = fx.World()

    manifest = _run(world, tmp_path)

    records = _records(manifest)
    assert _keys(records) == sorted(tlog_pool.row_key(row) for row in world.prefix)
    assert (tmp_path / "labels" / tlog_labels.label_shard_path("clean", "clean-00000-of-00411")
            ).is_file()


def test_a_row_outside_the_prefix_is_never_read_or_decoded_though_its_shard_is_streamed(tmp_path):
    world = fx.World()
    outside = tlog_pool.row_key(world.order[9])

    manifest = _run(world, tmp_path)

    assert outside not in _keys(_records(manifest))
    assert 9 not in world.decoded_clip_ids()
    assert f"data/{outside[1]}.parquet" in world.stream.opened


def test_the_skips_and_the_labelled_clips_are_counted_by_reason(tmp_path):
    world = fx.World()

    statistics = tlog_labels.read_label_manifest(_run(world, tmp_path))["statistics"]

    assert statistics["skipped"] == {
        "not_identified": 4, "phonetizer_fallback": 1, "broken_window_pass": 1,
        "too_few_frames": 1}
    assert statistics["words"] == {"agree": 4}
    assert statistics["sites"]["wasl_final"] == {"labelled": 2}


def test_only_clips_that_could_be_identified_reach_the_window_pass(tmp_path):
    world = fx.World()

    _run(world, tmp_path)

    assert {0, 1, 6}.issubset(world.decoded_clip_ids())  # good, flip, broken
    assert {2, 9}.isdisjoint(world.decoded_clip_ids())  # over D_max, outside the prefix
    assert len(world.teacher.window_calls) == 2 * 3  # good, flip and broken: two windows each


def test_the_manifest_records_the_inputs_the_arms_check_and_the_prefix_facts(tmp_path):
    world = fx.World()

    manifest = tlog_labels.read_label_manifest(_run(world, tmp_path))
    inputs = manifest["inputs"]

    assert inputs["row_set"] == tlog_labels.PROVENANCE_SLICE == "tlog.training.v2"
    assert inputs["rows_sha256"] == tlog_pool.rows_digest(world.v2_rows)
    assert inputs["labelled_rows_sha256"] == tlog_pool.rows_digest(world.prefix)
    assert inputs["walk_rows"] == fx.PREFIX
    assert inputs["window"] == {"seconds": 5.0, "hop_samples": fx.HOP}
    assert inputs["phonetizer_version"] == "1.0.0"
    _hex64(inputs["schedule_sha256"])
    assert inputs["posteriors"]["protocol"] == "whole-item"
    assert inputs["posteriors"]["model_ref"] == lineage.base_parent()["path"]
    assert inputs["posteriors"]["fingerprint"] == world.teacher.fingerprint("whole-spans").as_dict()


def _hex64(value):
    assert len(value) == 64 and set(value) <= set("0123456789abcdef")
    return value


def test_the_identification_digest_is_the_sha256_of_the_ident_rows_used_in_prefix_order(tmp_path):
    import hashlib

    world = fx.World()
    manifest = tlog_labels.read_label_manifest(_run(world, tmp_path))

    lines = "".join(
        json.dumps(world.identify.answers[tlog_pool.row_key(row)], sort_keys=True,
                   ensure_ascii=False) + "\n"
        for row in world.prefix if tlog_pool.row_key(row) in world.identify.answers)

    assert manifest["inputs"]["identification_sha256"] == hashlib.sha256(
        lines.encode("utf-8")).hexdigest()


def test_the_manifest_records_the_run_parameters_and_the_windows_only_flip_recipe(tmp_path):
    world = fx.World()

    parameters = tlog_labels.read_label_manifest(_run(world, tmp_path))["parameters"]

    assert parameters["unsure_margin"] == 1.0 and parameters["max_sukun_frames"] == 2
    assert parameters["flip_recipe"] == f"windows:5.0s/hop{fx.HOP}/clean/edge-words-excluded"
    assert parameters["window_agreement"] == {"seconds": 5.0, "hop_samples": fx.HOP}


def test_the_set_descends_from_the_base_teacher_alone_and_passes_the_lineage_guard(tmp_path):
    world = fx.World()
    manifest_path = _run(world, tmp_path)

    manifest = tlog_labels.read_label_manifest(manifest_path)
    provenance = json.loads((manifest_path.parent / lineage.FILENAME).read_text(encoding="utf-8"))

    assert [parent["name"] for parent in manifest["parents"]] == ["muaalem-base"]
    assert manifest["parents"][0]["hub_revision"] == tlog_ident.BASE_REVISION
    assert manifest["code_commit"] == "b" * 40
    lineage.require_clean(provenance)
    lineage.require_clean(manifest)


def test_a_clip_whose_audio_does_not_match_its_recorded_digest_refuses_the_run(tmp_path):
    world = fx.World()
    world.prefix[0]["audio_sha256"] = "00" * 32

    with pytest.raises(ValueError, match="clean"):
        _run(world, tmp_path)


def test_a_shard_that_lacks_a_prefix_row_refuses_the_run(tmp_path):
    world = fx.World()
    missing = tlog_pool.row_key(world.order[7])  # the last row of its shard, inside the prefix
    world.stream.rows = [row for row in world.v2_rows if tlog_pool.row_key(row) != missing]

    with pytest.raises(ValueError):
        _run(world, tmp_path)


# --- determinism and resume ---------------------------------------------------------------------------


def test_two_runs_write_identical_bytes(tmp_path):
    first = _run(fx.World(), tmp_path / "a")
    second = _run(fx.World(), tmp_path / "b")

    assert sha256_file(first) == sha256_file(second)
    names = sorted(p.relative_to(first.parent) for p in first.parent.rglob("*.jsonl.gz"))
    assert names and all(sha256_file(first.parent / n) == sha256_file(second.parent / n)
                         for n in names)


def test_a_killed_run_keeps_only_the_shards_it_finished_and_a_rerun_finishes_the_rest(tmp_path):
    world = fx.World()
    failing_shard = fx.SHARDS[2][1]  # the walk's third shard
    world.stream.fail_on = failing_shard

    with pytest.raises(RuntimeError):
        _run(world, tmp_path)

    finished = _group_files(tmp_path / "groups")
    assert finished and not any(path.name.endswith(".tmp") for path in finished)
    assert len(finished) < 3
    assert not (tmp_path / "labels").exists()
    done = {path.name for path in finished}

    world.stream.fail_on = None
    world.teacher.whole_calls.clear()
    manifest = _run(world, tmp_path)

    assert {path.name for path in _group_files(tmp_path / "groups")} >= done
    assert len(_group_files(tmp_path / "groups")) == 3
    reference = _run(fx.World(), tmp_path / "fresh")
    assert sha256_file(manifest) == sha256_file(reference)


def test_a_finished_shard_is_not_decoded_again_on_resume(tmp_path):
    world = fx.World()
    _run(world, tmp_path)
    world.teacher.whole_calls.clear()
    world.teacher.window_calls.clear()
    world.identify.calls.clear()

    again = _run(world, tmp_path, out_dir=tmp_path / "labels-again")

    assert world.teacher.whole_calls == [] and world.teacher.window_calls == []
    assert world.identify.calls == []
    assert len(_records(again)) == fx.PREFIX


@pytest.mark.parametrize("change", [
    {"config": run.RunConfig(unsure_margin=0.5, max_sukun_frames=2, hop_samples=fx.HOP,
                             d_max_seconds=fx.D_MAX)},
    {"config": run.RunConfig(unsure_margin=1.0, max_sukun_frames=3, hop_samples=fx.HOP,
                             d_max_seconds=fx.D_MAX)},
    {"config": run.RunConfig(unsure_margin=1.0, max_sukun_frames=2, hop_samples=2 * fx.HOP,
                             d_max_seconds=fx.D_MAX)},
], ids=["unsure-margin", "sukun-cap", "hop"])
def test_a_group_written_under_another_config_is_refused_not_reused(tmp_path, change):
    world = fx.World()
    _run(world, tmp_path)
    world.teacher.whole_calls.clear()
    world.stream.opened.clear()

    with pytest.raises(ValueError):
        _run(world, tmp_path, out_dir=tmp_path / "labels-again", **change)

    assert world.teacher.whole_calls == [] and world.stream.opened == []


def test_a_group_written_for_another_audio_digest_is_refused_not_reused(tmp_path):
    world = fx.World()
    _run(world, tmp_path)
    world.v2_rows[3]["audio_sha256"] = world.v2_rows[3]["audio_sha256"][::-1]
    world.stream.opened.clear()

    with pytest.raises(ValueError):
        _run(world, tmp_path, out_dir=tmp_path / "labels-again")

    assert world.stream.opened == []  # refused from the rows' digest, before any download


def test_a_group_written_under_another_teacher_fingerprint_is_refused_not_reused(tmp_path):
    world = fx.World()
    _run(world, tmp_path)
    original = world.teacher.fingerprint

    def other(mode):
        import dataclasses

        return dataclasses.replace(original(mode), batch_size=8)

    world.teacher.fingerprint = other

    with pytest.raises(ValueError):
        _run(world, tmp_path, out_dir=tmp_path / "labels-again")


def test_a_published_set_is_never_overwritten(tmp_path):
    world = fx.World()
    _run(world, tmp_path)

    with pytest.raises(ValueError):
        _run(world, tmp_path)
