"""Acceptance tests for clean-tlog S1, phase 1: the exposure seam for the fresh slices (#337).

Committed before the code exists and **locked**: later turns may add tests but never weaken or
rewrite these. Synthetic pools and tmp registries only; no real tlog row is carved.

Contract this file pins
-----------------------
``tadabur.exposure`` gains:

* ``TLOG_FRESH_USES = {"tlog.fresh.look", "tlog.fresh.confirm.1", "tlog.fresh.confirm.2"}``: clip uses
  (members of ``CLIP_USES`` and ``EXTERNAL_USES``), **not** members of ``TLOG_USES``, which stays the
  five old roles.
* ``TLOG_TRAINING_V2 = "tlog.training.v2"``: a second row-set use. ``ROW_SET_USES`` is
  ``{TLOG_TRAINING, TLOG_TRAINING_V2}`` and both are in ``EXTERNAL_USES``; the loader and
  ``write_row_set_use`` still refuse any other name. The old ``tlog.training.rows.json`` is kept.
* ``write_empty`` records each new use as unused; ``missing()`` lists each until its file is written;
  ``check_disjoint`` refuses each like every external use. The committed registry holds an (empty)
  file for each, so ``require_complete`` passes before the real carve.
* ``check_row_set_disjoint``'s default ``eval_groups`` is ``tlog_tranches.split_groups()`` (the old
  five) **plus** ``tlog_fresh.fresh_groups()``, both looked up at call time. A row of a fresh slice, or
  in a fresh slice's group, collides with the fresh uses: by ``audio_path`` and ``audio_sha256`` through
  the clip uses, by ``group_key`` through the groups.

``tadabur.tlog_fresh`` gains ``fresh_groups(fresh_dir=FRESH_DIR) -> {use: {group_key}}``, keyed
``tlog.fresh.<short>`` for each of the three roles: the ``group_key``s of ``<fresh_dir>/<short>.jsonl``,
and an empty set for a role whose manifest does not exist yet (nothing is carved before the real
carve); ``training_v2_rows(pool_rows, fresh_rows) -> list`` (the pool rows whose key is in no fresh
row, in row-key order), ``training_v2_predicate(amendment_sha256) -> {"text", "code"}`` (the text holds
the SHA-256; the code is ``tadabur.tlog_fresh.training_v2_rows``) and
``load_training_v2_rows(registry=None, *, pool_rows=None, fresh_dir=FRESH_DIR, repo=ROOT)``: the
verified rows, refused (``ValueError`` naming ``predicate``, ``count``, ``rows_sha256`` or ``pool``)
unless the use's predicate is ``training_v2_predicate`` of the fresh ``meta.json``'s
``amendment_sha256``, every fresh manifest row is a pool row, and the count and hash match.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tadabur import exposure, tlog_fresh, tlog_pool, tlog_tranches
from tadabur.exposure import ExposureOverlap, load_registry, require_complete
from tadabur.nonpro_sources import TLOG
from tadabur.test_tlog_fresh import BOUNDS, SALT, _key, _schedule, _walk_head, _world

ROOT = Path(__file__).resolve().parents[2]
FRESH_USES = {"tlog.fresh.look", "tlog.fresh.confirm.1", "tlog.fresh.confirm.2"}
SHORT = {"tlog.fresh.look": "look", "tlog.fresh.confirm.1": "confirm.1",
         "tlog.fresh.confirm.2": "confirm.2"}
AMENDMENT_SHA = "d" * 64


# --- the vocabulary -----------------------------------------------------------------------------


def test_the_fresh_clip_uses_are_external_evaluation_uses_apart_from_the_old_five():
    assert exposure.TLOG_FRESH_USES == FRESH_USES
    assert FRESH_USES <= exposure.CLIP_USES and FRESH_USES <= exposure.EXTERNAL_USES
    assert not FRESH_USES & exposure.TLOG_USES
    assert exposure.TLOG_USES == {f"tlog.{role}" for role in
                                  ("look", "confirm.1", "confirm.2", "confirm.3", "confirm.4")}


def test_a_second_row_set_use_is_admitted_and_only_that_one():
    assert exposure.TLOG_TRAINING_V2 == "tlog.training.v2"
    assert exposure.ROW_SET_USES == {exposure.TLOG_TRAINING, exposure.TLOG_TRAINING_V2}
    assert exposure.TLOG_TRAINING_V2 in exposure.EXTERNAL_USES
    assert exposure.TLOG_TRAINING_V2 not in exposure.CLIP_USES | exposure.TLOG_USES


def _row_set(**overrides) -> exposure.RowSetExposure:
    fields = {"overlay_commit": "b" * 40, "predicate": tlog_fresh.training_v2_predicate(AMENDMENT_SHA),
              "count": 3, "rows_sha256": "c" * 64}
    fields.update(overrides)
    return exposure.RowSetExposure(**fields)


def test_both_row_set_uses_round_trip_side_by_side_in_one_registry(tmp_path):
    old = exposure.RowSetExposure("a" * 40, dict(tlog_pool.TRAINING_PREDICATE), 5, "e" * 64)
    new = _row_set()
    exposure.write_row_set_use(exposure.TLOG_TRAINING, old, tmp_path)
    exposure.write_row_set_use(exposure.TLOG_TRAINING_V2, new, tmp_path)
    assert (tmp_path / "tlog.training.v2.rows.json").is_file()
    assert load_registry(tmp_path).row_sets == {exposure.TLOG_TRAINING: old,
                                                exposure.TLOG_TRAINING_V2: new}


@pytest.mark.parametrize("name", ["tlog.look", "tlog.fresh.look", "tlog.training.v3"])
def test_any_other_row_set_name_is_still_refused(name, tmp_path):
    with pytest.raises(ValueError):
        exposure.write_row_set_use(name, _row_set(), tmp_path)
    (tmp_path / f"{name}.rows.json").write_text(json.dumps(
        {"overlay_commit": "b" * 40, "predicate": {"text": "t", "code": "c"}, "count": 1,
         "rows_sha256": "c" * 64}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_registry(tmp_path)


@pytest.mark.parametrize("use", sorted(FRESH_USES | {"tlog.training.v2"}))
def test_each_new_use_is_missing_until_written_and_empty_is_unused(use, tmp_path):
    exposure.write_use(exposure.LABEL_WAQF_EVENTS,
                       [exposure.Exposure("w.wav", 1, 1, 1, None, None, None)], tmp_path)
    assert use in load_registry(tmp_path).missing()
    exposure.write_empty(use, tmp_path)
    registry = load_registry(tmp_path)
    assert use not in registry.missing()
    if use in FRESH_USES:
        assert registry.clips[use] == ()
    else:
        assert registry.row_sets[use].count == 0


@pytest.mark.parametrize("use", sorted(FRESH_USES | {"tlog.training.v2"}))
@pytest.mark.parametrize("position", ["first", "last"])
def test_check_disjoint_refuses_each_new_use_in_any_context(use, position, tmp_path):
    exposure.write_use(exposure.LABEL_WAQF_EVENTS,
                       [exposure.Exposure("w.wav", 1, 1, 1, None, None, None)], tmp_path)
    exposure.write_empty(use, tmp_path)
    registry = load_registry(tmp_path)
    args = (use, exposure.LABEL_WAQF_EVENTS) if position == "first" else (
        exposure.LABEL_WAQF_EVENTS, use)
    with pytest.raises(ValueError):
        exposure.check_disjoint(*args, registry=registry)


# --- the committed registry ---------------------------------------------------------------------


def test_the_committed_registry_holds_the_new_uses_and_stays_complete():
    registry = load_registry()
    require_complete(registry)
    assert set(registry.row_sets) == {exposure.TLOG_TRAINING, exposure.TLOG_TRAINING_V2}
    assert set(registry.clips) == ({exposure.NONPRO_EVALUATION} | exposure.TLOG_USES
                                   | exposure.TLOG_FRESH_USES)


def test_the_old_training_use_file_is_kept_as_provenance():
    path = Path(__file__).parent / "exposure" / "tlog.training.rows.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["count"] == 426_825
    assert load_registry().row_sets[exposure.TLOG_TRAINING].count == 426_825


def test_the_readme_documents_the_new_uses():
    readme = (Path(__file__).parent / "exposure" / "README.md").read_text(encoding="utf-8")
    for use in (*sorted(FRESH_USES), "tlog.training.v2"):
        assert use in readme


def test_the_default_fresh_groups_are_keyed_by_the_three_fresh_uses():
    assert set(tlog_fresh.fresh_groups()) == FRESH_USES


# --- the fresh groups ---------------------------------------------------------------------------


def _manifest(rows) -> str:
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)


def test_fresh_groups_read_each_manifests_group_keys_and_an_absent_one_is_empty(tmp_path):
    (tmp_path / "look.jsonl").write_text(_manifest(
        [{"group_key": "g1"}, {"group_key": "g1"}, {"group_key": "g2"}]), encoding="utf-8")
    (tmp_path / "confirm.2.jsonl").write_text(_manifest([{"group_key": "g9"}]), encoding="utf-8")
    assert tlog_fresh.fresh_groups(tmp_path) == {
        "tlog.fresh.look": {"g1", "g2"}, "tlog.fresh.confirm.1": set(),
        "tlog.fresh.confirm.2": {"g9"}}


# --- check_row_set_disjoint against the fresh roles ---------------------------------------------


def _clip(row: dict) -> exposure.ClipExposure:
    return exposure.ClipExposure(TLOG.repo, TLOG.revision, row["audio_path"], "1:1",
                                 row["audio_sha256"], "unknown")


@pytest.fixture
def carved_world(tmp_path):
    """A synthetic pool carved with a test salt, its fresh clip uses written to a tmp registry."""
    pool = _world()
    consumed = _walk_head(pool, _schedule(pool))
    carved = tlog_fresh.carve(pool, consumed, salt=SALT, bounds=BOUNDS)
    for role, rows in carved.items():
        exposure.write_clip_use(f"tlog.{role}", [_clip(row) for row in rows], tmp_path)
    sliced = {_key(row) for rows in carved.values() for row in rows}
    groups = {f"tlog.{role}": {row["group_key"] for row in rows} for role, rows in carved.items()}
    remaining = [row for row in pool if _key(row) not in sliced]
    return pool, carved, remaining, groups, load_registry(tmp_path)


def test_training_v2_rows_pass_the_check_against_every_fresh_use(carved_world):
    _, carved, remaining, groups, registry = carved_world
    assert all(carved.values()) and remaining
    exposure.check_row_set_disjoint(remaining, registry=registry, eval_groups=groups)


@pytest.mark.parametrize("kind", ["audio_path", "audio_sha256", "group_key"])
def test_the_old_training_rows_are_refused_against_the_fresh_uses(carved_world, kind):
    pool, carved, _, groups, registry = carved_world
    if kind == "audio_path":
        rows, kwargs = pool, {"eval_groups": {}}
    elif kind == "audio_sha256":
        # same checksum, another path: only the checksum can collide
        rows = [{**row, "audio_path": f"other-{index}.flac"} for index, row in enumerate(pool)]
        kwargs = {"eval_groups": {}}
    else:
        # a fresh slice's group with a fresh path and checksum: only the group can collide
        victim = carved["fresh.confirm.1"][0]
        rows = [{**victim, "audio_path": "unseen.flac", "audio_sha256": "f" * 64}]
        kwargs = {"eval_groups": groups}
    with pytest.raises(ExposureOverlap, match=kind):
        exposure.check_row_set_disjoint(rows, registry=registry, **kwargs)


def test_a_collision_names_the_fresh_use_it_hits(carved_world):
    pool, carved, _, groups, registry = carved_world
    victim = carved["fresh.confirm.2"][0]
    with pytest.raises(ExposureOverlap, match="tlog.fresh.confirm.2"):
        exposure.check_row_set_disjoint([victim], registry=registry, eval_groups={})
    with pytest.raises(ExposureOverlap, match="tlog.fresh.confirm.2"):
        exposure.check_row_set_disjoint(
            [{**victim, "audio_path": "unseen.flac", "audio_sha256": "f" * 64}],
            registry=registry, eval_groups=groups)


def test_the_default_eval_groups_are_the_old_split_groups_plus_the_fresh_groups(
        carved_world, monkeypatch):
    """Looked up at call time: both sources are substituted here."""
    _, carved, remaining, groups, registry = carved_world
    monkeypatch.setattr(tlog_tranches, "split_groups", lambda: {"tlog.look": {"old-group"}})
    monkeypatch.setattr(tlog_fresh, "fresh_groups", lambda *a, **k: groups)
    fresh_member = {**remaining[0], "group_key": carved["fresh.look"][0]["group_key"]}
    old_member = {**remaining[0], "group_key": "old-group"}
    exposure.check_row_set_disjoint(remaining, registry=registry)
    with pytest.raises(ExposureOverlap, match="group_key"):
        exposure.check_row_set_disjoint([fresh_member], registry=registry)
    with pytest.raises(ExposureOverlap, match="group_key"):
        exposure.check_row_set_disjoint([old_member], registry=registry)


# --- training v2: its rows and its loader -------------------------------------------------------


def test_training_v2_rows_are_the_pool_rows_in_no_fresh_row_in_key_order(carved_world):
    pool, carved, remaining, _, _ = carved_world
    fresh = [row for rows in carved.values() for row in rows]
    assert tlog_fresh.training_v2_rows(list(reversed(pool)), fresh) == remaining
    assert tlog_fresh.training_v2_rows(pool, []) == sorted(pool, key=_key)


def test_the_predicate_names_its_code_and_cites_the_amendment_by_sha():
    predicate = tlog_fresh.training_v2_predicate(AMENDMENT_SHA)
    assert set(predicate) == {"text", "code"}
    assert predicate["code"] == "tadabur.tlog_fresh.training_v2_rows"
    assert AMENDMENT_SHA in predicate["text"]
    assert tlog_fresh.training_v2_predicate("e" * 64) != predicate


@pytest.fixture
def v2_world(tmp_path, carved_world):
    """A fresh directory (manifests + meta) and a registry whose v2 use matches them."""
    pool, carved, remaining, _, _ = carved_world
    fresh_dir = tmp_path / "fresh"
    fresh_dir.mkdir()
    for role, rows in carved.items():
        (fresh_dir / f"{role.removeprefix('fresh.')}.jsonl").write_text(
            _manifest([{"split": r["split"], "shard_file": r["shard_file"], "row": r["row"],
                        "group_key": r["group_key"]} for r in rows]), encoding="utf-8")
    (fresh_dir / "meta.json").write_text(json.dumps({"amendment_sha256": AMENDMENT_SHA}),
                                         encoding="utf-8")
    use = _row_set(overlay_commit=tlog_pool.overlay_data_commit(), count=len(remaining),
                   rows_sha256=tlog_pool.rows_digest(remaining))
    registry_dir = tmp_path / "registry"
    registry_dir.mkdir()
    return pool, remaining, fresh_dir, registry_dir, use


def _registry(registry_dir: Path, use: exposure.RowSetExposure):
    exposure.write_row_set_use(exposure.TLOG_TRAINING_V2, use, registry_dir)
    return load_registry(registry_dir)


def test_the_loader_returns_the_verified_v2_rows(v2_world):
    pool, remaining, fresh_dir, registry_dir, use = v2_world
    rows = tlog_fresh.load_training_v2_rows(_registry(registry_dir, use), pool_rows=pool,
                                            fresh_dir=fresh_dir)
    assert [_key(row) for row in rows] == [_key(row) for row in remaining]


@pytest.mark.parametrize(("change", "word"), [
    ({"count": 1}, "count"), ({"rows_sha256": "0" * 64}, "rows_sha256"),
    ({"predicate": {"text": "t", "code": "c"}}, "predicate"),
    ({"predicate": tlog_fresh.training_v2_predicate("e" * 64)}, "predicate"),
])
def test_the_loader_refuses_a_count_hash_or_predicate_that_does_not_match(
        v2_world, change, word):
    pool, _, fresh_dir, registry_dir, use = v2_world
    registry = _registry(registry_dir, _row_set(**{
        "overlay_commit": use.overlay_commit, "count": use.count, "rows_sha256": use.rows_sha256,
        "predicate": dict(use.predicate), **change}))
    with pytest.raises(ValueError, match=word):
        tlog_fresh.load_training_v2_rows(registry, pool_rows=pool, fresh_dir=fresh_dir)


def test_the_loader_refuses_a_fresh_row_that_is_not_in_the_pool(v2_world):
    pool, _, fresh_dir, registry_dir, use = v2_world
    foreign = {"split": "clean", "shard_file": "clean-00099-of-00411", "row": 1,
               "group_key": "foreign"}
    with open(fresh_dir / "look.jsonl", "a", encoding="utf-8") as stream:
        stream.write(json.dumps(foreign) + "\n")
    with pytest.raises(ValueError, match="pool"):
        tlog_fresh.load_training_v2_rows(_registry(registry_dir, use), pool_rows=pool,
                                         fresh_dir=fresh_dir)


def test_the_loader_needs_the_use_to_be_written(v2_world):
    pool, _, fresh_dir, registry_dir, _ = v2_world
    exposure.write_empty(exposure.TLOG_TRAINING, registry_dir)
    with pytest.raises(exposure.ExposureIncomplete):
        tlog_fresh.load_training_v2_rows(load_registry(registry_dir), pool_rows=pool,
                                         fresh_dir=fresh_dir)


# --- sealed refusals (reviewer r1, R1.4) --------------------------------------------------------


def test_a_sealed_fresh_confirm_refusal_discloses_no_path_group_or_label(carved_world):
    from tadabur.test_tlog_fresh import LABEL_SENTINEL, PATH_SENTINEL

    _, carved, _, groups, registry = carved_world
    victim = carved["fresh.confirm.2"][0]
    with pytest.raises(ExposureOverlap) as by_path:
        exposure.check_row_set_disjoint([victim], registry=registry, eval_groups={})
    leaked = f"{PATH_SENTINEL}-group"
    sealed_groups = {use: ({leaked} | set(members) - {victim["group_key"]}
                           if use == "tlog.fresh.confirm.2" else set(members))
                     for use, members in groups.items()}
    row = {**victim, "group_key": leaked, "audio_path": "unseen.flac", "audio_sha256": "f" * 64}
    with pytest.raises(ExposureOverlap) as by_group:
        exposure.check_row_set_disjoint([row], registry=registry, eval_groups=sealed_groups)
    for error in (by_path.value, by_group.value):
        assert "tlog.fresh.confirm.2" in str(error)
        assert PATH_SENTINEL not in str(error) and LABEL_SENTINEL not in str(error)
