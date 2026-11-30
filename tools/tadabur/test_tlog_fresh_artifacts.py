"""Acceptance tests for clean-tlog S1, phase 2: the REAL fresh slices and what they register (#337).

Committed before the real carve and **locked**: later turns may add tests but never weaken or
rewrite these. Phase 1 (``test_tlog_fresh.py``, ``test_tlog_fresh_exposure.py``) pinned the tooling
on synthetic pools; this file pins the committed artifacts the real run produces from the real
pool, under ``docs/tlog-fresh-slices-amendment.md`` (SHA-256 ``07238cc7...5768422``). Nothing here
decodes or reads audio. It stays red until the carve, the base-teacher identification (cuda-dev)
and ``python -m tadabur.tlog_fresh manifests`` have landed their files.

The salt. The amendment draws ``u'`` from ``sha256("tlog-fresh-2026-11:" + group_key)`` and the
tooling joins its ``salt`` argument and the group key with one ``:`` (``u_prime``), so the CLI's
``--salt`` is ``tlog-fresh-2026-11`` **without** the trailing colon. ``test_u_is_the_amendments_
salted_draw`` recomputes ``u'`` from the amendment's own formula, independently of ``tlog_fresh``,
so a doubled colon cannot pass.

Contract this file pins (all paths under ``tools/tadabur``)
------------------------------------------------------------
* ``tlog/fresh/{look,confirm.1,confirm.2}.jsonl``: one manifest row per carved row, exactly
  ``tlog_tranches.MANIFEST_FIELDS`` plus ``u`` (the exact integer draw), in row-key order.
* ``tlog/fresh/meta.json``: ``amendment_sha256``, ``salt``, ``bounds`` (``["7/200", "21/200",
  "7/40"]``), ``pool`` (426,825 rows, ``rows_sha256``), ``schedule_sha256``, ``consumed_files`` (name
  -> SHA-256), ``consumed_paths`` (repo path + SHA-256), ``walk_length``, ``training_v2`` (``count``,
  ``rows_sha256``), ``model``/``revision`` of the base teacher, ``split_counts`` (role -> split ->
  rows) and ``roles`` (role -> ``tranche_summary``: ``rows``, ``gating``).
* ``tlog/fresh/provenance.json`` (the manifests' record) and ``tlog/fresh/ident/provenance.json``
  (the identification run's own record, committed here because ``runs/`` and scratch are not):
  both clean under ``training.lineage.require_clean``, a ``tlog`` ``label`` run whose only parent is
  the Muaalem base at ``tlog_ident.BASE_REVISION``.
* ``exposure/tlog.fresh.{look,confirm.1,confirm.2}.clips.jsonl`` hold the manifests' clips and
  ``exposure/tlog.training.v2.rows.json`` the pool minus the slices, with the predicate citing the
  amendment's SHA-256; ``tlog.training.rows.json`` is untouched.
* No S1 artifact names a consumed ``meta`` file or its checkpoint fields.

**Sealed discipline.** ``fresh.confirm.*`` are sealed: a row's label, decode, audio path and
``group_key`` (the group's smallest audio path) never reach a failure message. Every check below
reduces to a boolean plus a count before it asserts, so pytest has nothing to echo.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest

from tadabur import exposure, tlog_fresh, tlog_ident, tlog_pool, tlog_schedule, tlog_tranches
from tadabur.exposure import ExposureOverlap, load_registry, require_complete
from tadabur.tlog_index import read_jsonl, sha256_file
from training import lineage

ROOT = Path(__file__).resolve().parents[2]
TADABUR = Path(__file__).parent
FRESH = TADABUR / "tlog" / "fresh"
EXPOSURE = TADABUR / "exposure"

AMENDMENT = ROOT / "docs" / "tlog-fresh-slices-amendment.md"
AMENDMENT_SHA256 = "07238cc79701b1e3674e02a16399fbc93f428e0a172a17fe9bb80665f5768422"
SCHEDULE_SHA256 = "8669ceca5ec67215a5c0147e97c0f74c97e5b20d29c8b1446cd8212feb8e134d"
CONSUMED_SHA256 = {
    "consonant2.jsonl.gz": "5e95c3c06f498768323781fc04b4394093233c2a7717ae193f80feda87929238",
    "consonant3.jsonl.gz": "abc3e168632b0c83ca0f49c7a0da3b59dbd1ce0506bb75476c5391265837d222",
}
POOL_ROWS = 426_825
POOL_ROWS_SHA256 = "6a608bc72ffa54bebe7402c6ff91bfbb72f89866c469822729761d0facf7cb58"
SALT = "tlog-fresh-2026-11"
BOUNDS = ("7/200", "21/200", "7/40")  # 0.035, 0.105, 0.175
FRESH_ROLES = ("fresh.look", "fresh.confirm.1", "fresh.confirm.2")
SHORT = {role: role.removeprefix("fresh.") for role in FRESH_ROLES}
USE = {role: f"tlog.{role}" for role in FRESH_ROLES}
SEALED_ROLES = ("fresh.confirm.1", "fresh.confirm.2")
MANIFEST_KEYS = {*tlog_tranches.MANIFEST_FIELDS, "u"}
TEXT_SUFFIXES = {".json", ".jsonl"}


def require(condition: bool, message: str) -> None:
    """Assert ``condition`` with a counts-only ``message``: a bool leaves pytest nothing to echo."""
    assert bool(condition), message


def key_of(row) -> tuple[str, str, int]:
    return row["split"], row["shard_file"], row["row"]


def cut_of(bound: str) -> int:
    fraction = Fraction(bound)
    return fraction.numerator * 2**64 // fraction.denominator


# --- the real artifacts, read once --------------------------------------------------------------


@pytest.fixture(scope="module")
def meta() -> dict:
    return json.loads((FRESH / "meta.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def manifests() -> dict[str, list[dict]]:
    return {role: read_jsonl(FRESH / f"{SHORT[role]}.jsonl") for role in FRESH_ROLES}


@pytest.fixture(scope="module")
def pool() -> list[dict]:
    """The committed ``tlog.training`` rows, verified against their use (one overlay pass)."""
    return tlog_pool.load_training_rows()


@pytest.fixture(scope="module")
def fresh_keys(manifests) -> dict[str, set]:
    return {role: {key_of(row) for row in rows} for role, rows in manifests.items()}


@pytest.fixture(scope="module")
def v2_rows(pool, manifests) -> list[dict]:
    return tlog_fresh.load_training_v2_rows(pool_rows=pool)


# --- presence, the amendment and the pins -------------------------------------------------------


def test_every_committed_artifact_exists():
    expected = [FRESH / f"{SHORT[role]}.jsonl" for role in FRESH_ROLES] + [
        FRESH / "meta.json", FRESH / "provenance.json", FRESH / "ident" / "provenance.json"]
    present = sorted(path for path in FRESH.rglob("*") if path.is_file())
    require(present == sorted(expected),
            f"fresh/ holds {len(present)} files, not the {len(expected)} expected ones")


def test_the_amendment_is_the_approved_document_this_run_cites():
    assert sha256_file(AMENDMENT) == AMENDMENT_SHA256
    assert tlog_fresh.require_approved_amendment(AMENDMENT) == AMENDMENT_SHA256


def test_meta_records_the_doc_salt_bounds_and_every_input_pin(meta):
    assert meta["amendment_sha256"] == AMENDMENT_SHA256
    assert meta["salt"] == SALT
    assert meta["bounds"] == list(BOUNDS)
    assert meta["pool"] == {"rows": POOL_ROWS, "rows_sha256": POOL_ROWS_SHA256}
    assert meta["schedule_sha256"] == SCHEDULE_SHA256 == sha256_file(tlog_schedule.SCHEDULE_PATH)
    assert meta["consumed_files"] == CONSUMED_SHA256
    assert meta["walk_length"] == tlog_fresh.WALK_CONSUMED_ROWS == 149_543
    assert meta["model"] == tlog_ident.BASE_MODEL
    assert meta["revision"] == tlog_ident.BASE_REVISION


def test_the_consumed_key_files_are_cited_by_repo_path_and_their_own_sha256_only(meta):
    cited = {entry["path"]: entry["sha256"] for entry in meta["consumed_paths"]}
    assert cited == {f"tools/tadabur/tlog/consumed/{name}": digest
                     for name, digest in CONSUMED_SHA256.items()}
    for name, digest in CONSUMED_SHA256.items():
        assert sha256_file(tlog_fresh.CONSUMED_DIR / name) == digest


def test_meta_counts_per_role_and_split_are_the_manifests_own(meta, manifests):
    counted = {role: dict(Counter(row["split"] for row in rows)) for role, rows in manifests.items()}
    recorded = {role: {split: n for split, n in splits.items() if n}
                for role, splits in meta["split_counts"].items()}
    require(set(meta["split_counts"]) == set(FRESH_ROLES), "split_counts roles differ")
    require(recorded == counted, f"split_counts differ: recorded {recorded}, counted {counted}")
    for role, rows in manifests.items():
        require(meta["roles"][role]["rows"] == len(rows),
                f"{role}: meta rows {meta['roles'][role]['rows']} != {len(rows)} manifest rows")
        require(len(rows) > 0, f"{role}: empty manifest")


def test_the_realised_slices_are_near_the_amendments_expected_sizes(manifests):
    """§3 expects ~9.7k / ~19.4k / ~19.4k rows; a wide band catches a wrong salt form or bound."""
    sizes = {role: len(rows) for role, rows in manifests.items()}
    require(9_000 <= sizes["fresh.look"] <= 10_500, f"look holds {sizes['fresh.look']} rows")
    for role in SEALED_ROLES:
        require(18_000 <= sizes[role] <= 21_000, f"{role} holds {sizes[role]} rows")


# --- the manifests -------------------------------------------------------------------------------


def test_each_manifest_row_has_exactly_the_manifest_fields_plus_u_in_row_key_order(manifests):
    for role, rows in manifests.items():
        require(all(set(row) == MANIFEST_KEYS for row in rows), f"{role}: a row has other fields")
        keys = [key_of(row) for row in rows]
        require(keys == sorted(keys) and len(set(keys)) == len(keys),
                f"{role}: rows are not unique and in row-key order")


def test_u_is_the_amendments_salted_draw(manifests):
    """``u'`` = first 8 bytes of ``sha256("tlog-fresh-2026-11:" + group_key)``, recomputed here."""
    for role, rows in manifests.items():
        wrong = sum(
            row["u"] != int.from_bytes(hashlib.sha256(
                ("tlog-fresh-2026-11:" + row["group_key"]).encode("utf-8")).digest()[:8], "big")
            for row in rows)
        require(wrong == 0, f"{role}: {wrong} rows carry a u that is not the amendment's draw")


def test_each_row_falls_in_its_roles_half_open_range(manifests):
    cuts = [cut_of(bound) for bound in BOUNDS]
    lows = [0, *cuts[:-1]]
    for (role, rows), low, high in zip(manifests.items(), lows, cuts):
        outside = sum(not (low <= row["u"] < high) for row in rows)
        require(outside == 0, f"{role}: {outside} rows are outside [{low}, {high})")


def test_the_manifests_are_exactly_the_carve_of_the_real_pool(pool, manifests):
    """Recompute the amendment's rule on the real pool: the committed slices are its output."""
    schedule = tlog_schedule.read_schedule()
    consumed = tlog_fresh.walk_head_keys(pool, schedule, tlog_fresh.WALK_CONSUMED_ROWS)
    carved = tlog_fresh.carve(pool, consumed, salt=SALT, bounds=[Fraction(b) for b in BOUNDS])
    for role in FRESH_ROLES:
        expected = {key_of(row): (row["group_key"], row["u"]) for row in carved[role]}
        committed = {key_of(row): (row["group_key"], row["u"]) for row in manifests[role]}
        require(len(expected) == len(committed),
                f"{role}: carve gives {len(expected)} rows, manifest {len(committed)}")
        require(expected == committed, f"{role}: the manifest is not the carve's rows, groups, u")


def test_a_group_with_any_consumed_row_is_never_sliced(pool, manifests):
    schedule = tlog_schedule.read_schedule()
    consumed = tlog_fresh.walk_head_keys(pool, schedule, tlog_fresh.WALK_CONSUMED_ROWS)
    consumed_groups = {row["group_key"] for row in pool if key_of(row) in consumed}
    for role, rows in manifests.items():
        in_consumed_group = sum(row["group_key"] in consumed_groups for row in rows)
        in_consumed_row = sum(key_of(row) in consumed for row in rows)
        require(in_consumed_group == 0 and in_consumed_row == 0,
                f"{role}: {in_consumed_group} rows in consumed groups, {in_consumed_row} consumed")


def test_a_slice_takes_every_pool_row_of_its_groups(pool, manifests):
    by_group = Counter(row["group_key"] for row in pool)
    for role, rows in manifests.items():
        taken = Counter(row["group_key"] for row in rows)
        short = sum(by_group[group] != count for group, count in taken.items())
        require(short == 0, f"{role}: {short} groups are not taken whole")


def test_the_slices_are_pairwise_disjoint_by_row_and_by_group(manifests, fresh_keys):
    groups = {role: {row["group_key"] for row in rows} for role, rows in manifests.items()}
    for first in FRESH_ROLES:
        for second in FRESH_ROLES:
            if first < second:
                shared_rows = len(fresh_keys[first] & fresh_keys[second])
                shared_groups = len(groups[first] & groups[second])
                require(shared_rows == 0 and shared_groups == 0,
                        f"{first}/{second}: {shared_rows} shared rows, {shared_groups} groups")


def test_the_slices_share_no_group_with_an_old_tlog_role(manifests):
    old = {group for members in tlog_tranches.split_groups().values() for group in members}
    for role, rows in manifests.items():
        shared = sum(row["group_key"] in old for row in rows)
        require(shared == 0, f"{role}: {shared} rows are in a group an old tlog role holds")


def test_every_slice_row_is_a_pool_row(pool, fresh_keys):
    pool_keys = {key_of(row) for row in pool}
    for role, keys in fresh_keys.items():
        require(keys <= pool_keys, f"{role}: {len(keys - pool_keys)} rows are not in the pool")


def test_the_gating_flag_is_frozen_in_the_manifests_and_follows_the_gating_amendment(
        meta, manifests):
    """Amendment §5 / gating-amendment §1: a clean row, label from both, not straddling gates."""
    for role, rows in manifests.items():
        strata = Counter(row["stratum"] for row in rows)
        require(set(strata) <= set(tlog_tranches.STRATA), f"{role}: an unknown stratum")
        gating = [row for row in rows if row["stratum"] == tlog_tranches.GATING]
        broken = sum(not (row["split"] == "clean" and row["label_source"] == "both"
                          and row["straddles"] is False) for row in gating)
        require(broken == 0, f"{role}: {broken} gating rows break the gating rule")
        require(len(gating) > 0, f"{role}: no gating rows")
        require(meta["roles"][role]["gating"] == len(gating),
                f"{role}: meta gating {meta['roles'][role]['gating']} != {len(gating)} rows")


def test_every_undecoded_row_has_no_label_and_never_gates_and_is_under_one_percent(manifests):
    """A row above D_max is written ``not_decoded:over_d_max`` (amendment §5, the 1% stop)."""
    for role, rows in manifests.items():
        undecoded = [row for row in rows if row["decode_mode"] == tlog_pool.NOT_DECODED]
        require(all(row["label_source"] == "none" for row in undecoded),
                f"{role}: an undecoded row carries a label")
        require(all(row["stratum"] != tlog_tranches.GATING for row in undecoded),
                f"{role}: an undecoded row gates")
        require(len(undecoded) <= tlog_pool.D_MAX_STOP_SHARE * len(rows),
                f"{role}: {len(undecoded)} of {len(rows)} rows are undecoded")


# --- the exposure registry, tlog.training.v2 and the disjointness check -------------------------


def test_the_committed_registry_is_complete_with_both_row_sets_and_the_fresh_clip_uses():
    registry = load_registry()
    require_complete(registry)
    assert set(registry.row_sets) == {exposure.TLOG_TRAINING, exposure.TLOG_TRAINING_V2}
    assert exposure.TLOG_FRESH_USES <= set(registry.clips)


def test_the_old_training_use_is_kept_unchanged_as_provenance():
    use = load_registry().row_sets[exposure.TLOG_TRAINING]
    assert use.count == POOL_ROWS
    assert use.rows_sha256 == POOL_ROWS_SHA256
    record = json.loads((EXPOSURE / "tlog.training.rows.json").read_text(encoding="utf-8"))
    assert (record["count"], record["rows_sha256"]) == (POOL_ROWS, POOL_ROWS_SHA256)


def test_training_v2_is_the_pool_minus_the_three_slices_and_cites_the_amendment(
        meta, pool, fresh_keys, v2_rows):
    use = load_registry().row_sets[exposure.TLOG_TRAINING_V2]
    fresh_total = sum(len(keys) for keys in fresh_keys.values())
    require(use.count == len(v2_rows) == POOL_ROWS - fresh_total,
            f"v2 count {use.count}, loaded {len(v2_rows)}, pool minus slices "
            f"{POOL_ROWS - fresh_total}")
    require(use.rows_sha256 == tlog_pool.rows_digest(v2_rows), "v2 rows_sha256 is not its rows'")
    assert meta["training_v2"] == {"count": use.count, "rows_sha256": use.rows_sha256}
    assert dict(use.predicate) == tlog_fresh.training_v2_predicate(AMENDMENT_SHA256)
    assert AMENDMENT_SHA256 in use.predicate["text"]
    fresh_all = set().union(*fresh_keys.values())
    in_fresh = sum(key_of(row) in fresh_all for row in v2_rows)
    require(in_fresh == 0, f"{in_fresh} v2 rows are in a fresh slice")
    pool_keys = {key_of(row) for row in pool}
    require({key_of(row) for row in v2_rows} <= pool_keys, "v2 holds a row outside the pool")


def test_each_fresh_clip_use_holds_exactly_its_manifests_clips(manifests):
    registry = load_registry()
    for role, rows in manifests.items():
        clips = registry.clips[USE[role]]
        wanted = {(row["audio_path"], row["audio_sha256"]) for row in rows}
        held = {(clip.audio_filename, clip.audio_sha256) for clip in clips}
        require(len(held) == len(clips) == len(wanted),
                f"{role}: use holds {len(clips)} clips, manifest {len(wanted)}")
        require(held == wanted, f"{role}: the clip use is not the manifest's clips")


def test_the_fresh_clip_uses_are_pairwise_disjoint():
    registry = load_registry()
    require(all(registry.clips[USE[role]] for role in FRESH_ROLES), "a fresh clip use is empty")
    tlog_tranches.require_disjoint_uses({USE[role]: registry.clips[USE[role]]
                                         for role in FRESH_ROLES})


def test_training_v2_rows_pass_the_disjointness_check_on_the_real_registry(v2_rows):
    exposure.check_row_set_disjoint(v2_rows)


def test_the_old_training_rows_are_refused_against_the_fresh_uses(pool):
    """The old pool holds the slices' rows: audio path, checksum and group all collide."""
    with pytest.raises(ExposureOverlap, match=r"tlog\.fresh\."):
        exposure.check_row_set_disjoint(pool)


def test_the_default_eval_groups_cover_the_three_fresh_slices(manifests):
    groups = exposure._tlog_eval_groups()
    for role, rows in manifests.items():
        missing = sum(row["group_key"] not in groups[USE[role]] for row in rows)
        require(missing == 0, f"{role}: {missing} groups are missing from the default eval groups")
    assert set(tlog_fresh.fresh_groups()) == set(USE.values())


# --- lineage and the consumed metas --------------------------------------------------------------


def _committed_texts() -> dict[Path, str]:
    paths = [path for path in sorted(FRESH.rglob("*")) if path.is_file()
             and path.suffix in TEXT_SUFFIXES]
    paths += [EXPOSURE / f"{USE[role]}.clips.jsonl" for role in FRESH_ROLES]
    paths.append(EXPOSURE / "tlog.training.v2.rows.json")
    return {path: path.read_text(encoding="utf-8") for path in paths}


def test_every_committed_s1_artifact_passes_the_lineage_scan():
    texts = _committed_texts()
    require(len(texts) >= 10, f"only {len(texts)} artifacts to scan")
    hits = [hit for path, text in texts.items()
            for hit in lineage.scan_text(path.name, text)]
    require(not hits, f"{len(hits)} lines name excluded lineage")
    for path in (FRESH / "meta.json", FRESH / "provenance.json", FRESH / "ident" / "provenance.json",
                 EXPOSURE / "tlog.training.v2.rows.json"):
        lineage.require_clean(json.loads(path.read_text(encoding="utf-8")))


def test_both_provenance_records_name_the_base_teacher_as_the_only_parent():
    for path in (FRESH / "provenance.json", FRESH / "ident" / "provenance.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        assert lineage.forbidden_hits(record) == []
        assert record["kind"] == "label"
        assert record["source"] == "tlog"
        assert [parent["name"] for parent in record["parents"]] == ["muaalem-base"]
        assert record["parents"][0]["hub_revision"] == tlog_ident.BASE_REVISION


def test_the_identification_provenance_binds_every_role_tree_and_the_slice_row_counts(manifests):
    record = json.loads((FRESH / "ident" / "provenance.json").read_text(encoding="utf-8"))
    bound = {Path(entry["path"]).parent.name + "/" + Path(entry["path"]).stem.removesuffix(".jsonl")
             for entry in record["label_files"]}
    require(bound == {f"{role}/{split}" for role in FRESH_ROLES for split in ("clean", "unclean")},
            f"the ident provenance binds {sorted(bound)}")
    require(all(re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) for entry in record["label_files"]),
            "a bound ident tree has no SHA-256")
    counts = {item["role"]: item["rows"] for item in record["data_slices"] if "role" in item}
    require(counts == {role: len(rows) for role, rows in manifests.items()},
            f"the ident provenance counts {counts}")


def test_the_manifests_provenance_binds_the_committed_manifests_by_repo_path_and_digest():
    record = json.loads((FRESH / "provenance.json").read_text(encoding="utf-8"))
    relative = {entry["path"]: entry["sha256"] for entry in record["label_files"]
                if not Path(entry["path"]).is_absolute()}
    for role in FRESH_ROLES:
        path = f"tools/tadabur/tlog/fresh/{SHORT[role]}.jsonl"
        require(relative.get(path) == sha256_file(ROOT / path),
                f"{path} is not bound by digest in provenance.json")


def test_no_s1_artifact_names_a_consumed_meta_file_or_its_checkpoint_fields():
    banned = re.compile(r"consumed/(consonant\d\.)?meta\.json|consonant\d\.meta|checkpoint_sha256"
                        r"|consonant\d_candidate")
    texts = _committed_texts()
    require(len(texts) >= 10 and all(path.is_file() for path in texts), "artifacts are missing")
    hits = sum(len(banned.findall(text)) for text in texts.values())
    require(hits == 0, f"{hits} mentions of a consumed meta file or its checkpoint fields")


# --- .gitignore -----------------------------------------------------------------------------------


def test_every_committed_s1_artifact_is_trackable_under_gitignore():
    """``*.jsonl`` is ignored by default: each manifest needs a ``!`` entry (``--no-index``
    reports a pattern match even for a tracked file)."""
    paths = sorted(path.relative_to(ROOT).as_posix() for path in FRESH.rglob("*")
                   if path.is_file())
    paths += [f"tools/tadabur/exposure/{USE[role]}.clips.jsonl" for role in FRESH_ROLES]
    require(len(paths) >= 6, f"only {len(paths)} artifact paths")
    ignored = [path for path in paths
               if subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", "--no-index", path]
                                 ).returncode == 0]
    require(not ignored, f"gitignored artifacts: {ignored}")
