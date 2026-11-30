"""Acceptance tests for clean-tlog S1, phase 1: the fresh slices' carve, identification driver and
manifest writer (#337).

Committed before ``tadabur.tlog_fresh`` exists and **locked**: later turns may add tests but never
weaken or rewrite these. The rules are the draft amendment (``docs/tlog-fresh-slices-amendment.md``,
which lands only once the owner approves it): eligible groups hold no row among the frozen
schedule's first 149,543 walk rows, ``u'`` is the salted ``group_key`` draw, the three slices take
every pool row of their groups, and ``tlog.training.v2`` is the pool minus the slices. Phase 1 is
tooling only: every test here runs on a synthetic pool with a TEST salt. No real tlog row is carved,
no real salt is used, and nothing reads audio.

**Sealed discipline.** ``fresh.confirm.1`` and ``.2`` are sealed. No assertion here puts a label, a
decode or an audio path into a failure message, and the log tests plant sentinels to prove none
reaches stdout, stderr or an exception message.

Contract this file pins (``tadabur.tlog_fresh``)
------------------------------------------------
* ``FRESH_ROLES = ("fresh.look", "fresh.confirm.1", "fresh.confirm.2")``; a role's short name (its
  manifest and clip-use suffix) is the role without ``"fresh."``. ``FRESH_DIR`` is
  ``tools/tadabur/tlog/fresh``; ``WALK_CONSUMED_ROWS = 149_543``; ``CONSUMED_DIR`` is
  ``tools/tadabur/tlog/consumed`` and ``CONSUMED_FILES`` its two key files ``consonant2.jsonl.gz`` and
  ``consonant3.jsonl.gz``, in that order.
* ``u_prime(salt, group_key) -> int``: the first 8 bytes, big-endian, of
  ``sha256(f"{salt}:{group_key}")`` (the ``tlog_index.group_hash`` shape; the amendment's salt string
  ``tlog-fresh-2026-11:`` is ``salt="tlog-fresh-2026-11"``).
* ``carve(pool_rows, consumed, *, salt, bounds) -> {role: [row, ...]}``. ``bounds`` is three
  strictly increasing ``Fraction`` upper bounds in ``(0, 1]``, in ``FRESH_ROLES`` order; the draw is
  half-open: role ``k`` takes ``cut(k-1) <= u' < cut(k)`` with ``cut = numerator * 2**64 // denominator``,
  and ``u' >= cut(2)`` stays in training. ``consumed`` is a set of ``(split, shard_file, row)``. A group
  holding any consumed row is ineligible as a whole. A slice takes every pool row of its groups. Each
  returned row is the pool row plus ``role`` (the fresh role) and ``u`` (the exact integer), in
  row-key order. Refused with ``ValueError``: a salt that is empty, bounds that are not three
  increasing fractions in ``(0, 1]``, a pool row that is not a usable ``train`` row. ``salt`` and
  ``bounds`` have **no defaults** on ``carve`` or ``run_carve``: the figures are the owner's.
* ``walk_head_keys(pool_rows, schedule, length=WALK_CONSUMED_ROWS) -> set`` of the keys of the first
  ``length`` rows of ``tlog_schedule.interleave_order``; ``consumed_file_keys(paths=CONSUMED_FILES)
  -> set`` of the keys in the key files (and only those: the consumed ``meta`` files are never read).
* ``amendment_salt(path) -> str``: the ``**Salt:** `<salt>`` line's literal (colon included), the
  prefix ``u'`` hashes; refused when the document states none.
* ``require_approved_amendment(path, *, repo=ROOT, salt=None) -> sha256``: refuses ``ValueError``
  unless ``path`` is committed and unchanged in ``repo``, the first line starting ``**Status`` holds
  ``owner-approved YYYY-MM-DD`` and an ``http(s)://`` URL, and the document states its salt; with
  ``salt`` given, it must be that literal minus its trailing ``:``. Returns the file's SHA-256.
* ``run_carve(out_dir, *, pool_rows, schedule_path, consumed_files, salt, bounds, amendment,
  repo=ROOT, walk_length=WALK_CONSUMED_ROWS) -> dict``: the amendment gate first (nothing is written
  when it refuses), then writes ``<out_dir>/carve.json`` and ``<out_dir>/<role>.jsonl.gz`` and returns
  the record. ``read_carve(out_dir) -> {role: rows}``. The record holds ``salt``, ``doc_salt`` (the
  amendment's literal), ``draw_prefix`` (``f"{salt}:"``, the hash prefix), ``bounds`` (a list of
  ``str(Fraction)``), ``amendment_sha256``, ``pool`` (``rows``, ``rows_sha256``), ``schedule_sha256``,
  ``consumed_files`` (file name -> SHA-256), ``walk_length`` and ``training_v2`` (``count``,
  ``rows_sha256``).
* ``decode(*, carve_dir, out_dir, cache_dir, roles=FRESH_ROLES, d_max=None, scratch=None,
  pull_request=None)`` and ``identify(*, carve_dir, decodes_dir, out_dir, roles=FRESH_ROLES,
  d_max=None, pull_request=None)`` follow S7's flow (``tlog_tranches.decode``/``identify``) over the
  carved rows, one tree per role under ``<dir>/<role>/{clean,unclean}.jsonl.gz`` +
  ``meta.json`` (``tlog_pool.write_tree``). They reach the engine only through attribute lookups the
  tests substitute: ``tlog_pool.decoder``, ``tlog_pool.decode_rows``, ``tlog_pool.identify_rows`` and
  ``tlog_ident.load_identifier``. Per slice, more than ``tlog_pool.D_MAX_STOP_SHARE`` of the usable
  rows above ``d_max`` is a ``RuntimeError``; a row above ``d_max`` is written
  ``not_decoded:over_d_max`` with ``label_source == "none"``. ``identify`` also writes
  ``<out_dir>/provenance.json`` through ``training.lineage.write_provenance``. The clean-tree guard
  belongs to the CLI, not to these functions.
* ``manifests(*, carve_dir, ident_dir, fresh_dir, exposure_dir, pull_request=None) -> dict`` writes
  ``<fresh_dir>/{look,confirm.1,confirm.2}.jsonl`` (``tlog_tranches.MANIFEST_FIELDS`` plus ``u``),
  ``meta.json``, ``provenance.json``, the three ``tlog.fresh.*`` clip uses and the ``tlog.training.v2``
  row-set use into ``exposure_dir``. The ident rows must be exactly the carved rows (``ValueError``
  otherwise).
* ``main(argv)``: ``carve --amendment PATH --salt S --bounds A B C --out-dir DIR`` refuses before it
  reads the pool when the amendment gate fails.
"""

from __future__ import annotations

import ast
import builtins
import gzip
import hashlib
import inspect
import json
import re
import subprocess
from fractions import Fraction
from itertools import islice
from pathlib import Path

import pytest

from tadabur import exposure, tlog_fresh, tlog_ident, tlog_pool, tlog_schedule, tlog_tranches
from tadabur.tlog_index import sha256_file
from training import lineage

ROOT = Path(__file__).resolve().parents[2]
CONSUMED_DIR = Path(__file__).parent / "tlog" / "consumed"
CONSUMED_SHA256 = {
    "consonant2.jsonl.gz": "5e95c3c06f498768323781fc04b4394093233c2a7717ae193f80feda87929238",
    "consonant3.jsonl.gz": "abc3e168632b0c83ca0f49c7a0da3b59dbd1ce0506bb75476c5391265837d222",
}
FRESH_ROLES = ("fresh.look", "fresh.confirm.1", "fresh.confirm.2")
SHORT = {role: role.removeprefix("fresh.") for role in FRESH_ROLES}
SALT = "test-salt-not-a-real-salt"
BOUNDS = (Fraction(1, 5), Fraction(1, 2), Fraction(4, 5))
WALK_LENGTH = 60
WIDTH = 3
D_MAX = 60.0
#: Planted in every synthetic row: none may reach a log, an error message or an artifact's name.
PATH_SENTINEL = "sealedpath"
LABEL_SENTINEL = "88:88"
SPANS_SENTINEL = "SPANSECRET"


def _approved(salt: str) -> str:
    """An owner-approved amendment fixing ``salt`` (the document's literal, colon included)."""
    return ("# Fresh slices\n\n**Status:** frozen 2026-12-01, owner-approved 2026-12-01 "
            "(https://github.com/sysofwan/HifzGuide/issues/258#issuecomment-1).\n\n"
            f"**Salt:** `{salt}`\n\nbody\n")


APPROVED = _approved(SALT + ":")


# --- a synthetic pool ---------------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _key(row) -> tuple[str, str, int]:
    return row["split"], row["shard_file"], row["row"]


def _stem(split: str, index: int) -> str:
    return f"clean-{index:05d}-of-00411" if split == "clean" else f"unclean-{index:05d}-of-00332"


def _world() -> list[dict]:
    """300 usable train rows in 8 shards. Row ``r % 5 == 0`` of shards ``2k`` and ``2k+1`` share a
    group (a pair across two shards, so the walk can consume one half only); the rest are solo."""
    rows = []
    for split, shards, count in (("clean", range(6), 40), ("unclean", range(2), 30)):
        for index in shards:
            stem = _stem(split, index)
            for number in range(count):
                group = (f"pair-{split}-{index // 2}-{number}" if number % 5 == 0
                         else f"solo-{split}-{index}-{number}")
                rows.append({
                    "split": split, "shard_file": stem, "row": number,
                    "audio_path": f"{PATH_SENTINEL}-{stem}-{number}.flac",
                    "audio_sha256": _sha256(f"{stem}:{number}".encode()),
                    "duration_s": 99.0 if number == 7 else 10.0,
                    "role": "train", "usable": True, "group_key": group,
                    "filename_label": "100:10" if split == "clean" else None,
                    "eval_overlap": [], "duplicate_of": None})
    return rows


def _use(rows) -> exposure.RowSetExposure:
    return exposure.RowSetExposure("b" * 40, dict(tlog_pool.TRAINING_PREDICATE), len(rows),
                                   tlog_pool.rows_digest(rows))


def _schedule(rows) -> tlog_schedule.Schedule:
    return tlog_schedule.build_schedule(rows, _use(rows), seed="test-schedule", width=WIDTH)


def _walk_head(rows, schedule, length=WALK_LENGTH) -> set:
    return {_key(row) for row in islice(tlog_schedule.interleave_order(rows, schedule), length)}


def _u(group_key: str, salt: str = SALT) -> int:
    return int.from_bytes(hashlib.sha256(f"{salt}:{group_key}".encode()).digest()[:8], "big")


def _expected_role(u: int, bounds=BOUNDS) -> str | None:
    for role, bound in zip(FRESH_ROLES, bounds):
        if u < bound.numerator * 2**64 // bound.denominator:
            return role
    return None


def _expected(rows, consumed, salt=SALT, bounds=BOUNDS) -> dict[str, set]:
    """The amendment's rule restated: eligible groups, ``u'`` and half-open ranges, by brute force."""
    ineligible = {row["group_key"] for row in rows if _key(row) in consumed}
    expected = {role: set() for role in FRESH_ROLES}
    for row in rows:
        if row["group_key"] in ineligible:
            continue
        role = _expected_role(_u(row["group_key"], salt), bounds)
        if role is not None:
            expected[role].add(_key(row))
    return expected


@pytest.fixture
def world():
    rows = _world()
    schedule = _schedule(rows)
    return rows, schedule, _walk_head(rows, schedule)


# --- the draw ------------------------------------------------------------------------------------


def test_the_fixture_exercises_every_branch_of_the_rule(world):
    rows, _, consumed = world
    by_group: dict[str, list] = {}
    for row in rows:
        by_group.setdefault(row["group_key"], []).append(row)
    split_groups = [group for group, members in by_group.items()
                    if {_key(row) in consumed for row in members} == {True, False}]
    assert split_groups, "no group is half consumed: the fixture cannot test the whole-group rule"
    assert all(_expected(rows, consumed)[role] for role in FRESH_ROLES)
    assert len(consumed) == WALK_LENGTH and len(by_group) < len(rows)


def test_u_prime_is_the_first_eight_bytes_of_the_salted_group_hash():
    assert tlog_fresh.u_prime(SALT, "group-1") == _u("group-1")
    assert 0 <= tlog_fresh.u_prime(SALT, "group-1") < 2**64
    assert tlog_fresh.u_prime(SALT, "group-1") != tlog_fresh.u_prime(SALT + "x", "group-1")


def test_carve_takes_exactly_the_eligible_groups_the_salted_draw_puts_in_each_range(world):
    rows, _, consumed = world
    carved = tlog_fresh.carve(rows, consumed, salt=SALT, bounds=BOUNDS)
    assert tuple(carved) == FRESH_ROLES
    expected = _expected(rows, consumed)
    for role in FRESH_ROLES:
        assert {_key(row) for row in carved[role]} == expected[role], role
        assert [_key(row) for row in carved[role]] == sorted(_key(row) for row in carved[role])


def test_carved_rows_are_the_pool_rows_plus_their_role_and_exact_u(world):
    rows, _, consumed = world
    by_key = {_key(row): row for row in rows}
    carved = tlog_fresh.carve(rows, consumed, salt=SALT, bounds=BOUNDS)
    for role in FRESH_ROLES:
        for row in carved[role]:
            pool_row = by_key[_key(row)]
            assert row["role"] == role and row["u"] == _u(pool_row["group_key"])
            assert {k: v for k, v in row.items() if k not in ("role", "u")} == {
                k: v for k, v in pool_row.items() if k != "role"}


def test_a_group_with_any_consumed_row_is_never_sliced(world):
    rows, _, consumed = world
    carved = tlog_fresh.carve(rows, consumed, salt=SALT, bounds=BOUNDS)
    sliced_groups = {row["group_key"] for role in FRESH_ROLES for row in carved[role]}
    consumed_groups = {row["group_key"] for row in rows if _key(row) in consumed}
    assert sliced_groups
    assert not sliced_groups & consumed_groups


def test_a_slice_takes_every_pool_row_of_its_groups_and_no_group_is_in_two_slices(world):
    rows, _, consumed = world
    carved = tlog_fresh.carve(rows, consumed, salt=SALT, bounds=BOUNDS)
    groups = {role: {row["group_key"] for row in carved[role]} for role in FRESH_ROLES}
    for first in FRESH_ROLES:
        for second in FRESH_ROLES:
            if first < second:
                assert not groups[first] & groups[second]
    for role in FRESH_ROLES:
        whole = {_key(row) for row in rows if row["group_key"] in groups[role]}
        assert {_key(row) for row in carved[role]} == whole


def test_slices_are_pairwise_disjoint_and_disjoint_from_training_v2(world):
    rows, _, consumed = world
    carved = tlog_fresh.carve(rows, consumed, salt=SALT, bounds=BOUNDS)
    keys = {role: {_key(row) for row in carved[role]} for role in FRESH_ROLES}
    sliced = set().union(*keys.values())
    assert sum(len(found) for found in keys.values()) == len(sliced)
    remaining = [row for row in rows if _key(row) not in sliced]
    assert sliced.isdisjoint(_key(row) for row in remaining)
    assert len(remaining) + len(sliced) == len(rows)


def test_the_same_salt_carves_the_same_rows_and_another_salt_a_different_draw(world):
    rows, _, consumed = world
    first = tlog_fresh.carve(rows, consumed, salt=SALT, bounds=BOUNDS)
    assert tlog_fresh.carve(list(reversed(rows)), consumed, salt=SALT, bounds=BOUNDS) == first
    other = tlog_fresh.carve(rows, consumed, salt=SALT + "-other", bounds=BOUNDS)
    assert {_key(row) for row in other["fresh.look"]} != {_key(row) for row in first["fresh.look"]}


def test_the_draw_ranges_are_half_open_at_the_exact_integer_cutoff(world):
    rows, _, consumed = world
    ineligible = {row["group_key"] for row in rows if _key(row) in consumed}
    group = min((row["group_key"] for row in rows if row["group_key"] not in ineligible),
                key=_u)
    u = _u(group)
    at = tlog_fresh.carve(rows, consumed, salt=SALT,
                          bounds=(Fraction(u, 2**64), Fraction(1, 2), Fraction(4, 5)))
    above = tlog_fresh.carve(rows, consumed, salt=SALT,
                             bounds=(Fraction(u + 1, 2**64), Fraction(1, 2), Fraction(4, 5)))
    in_role = lambda carved, role: any(row["group_key"] == group for row in carved[role])  # noqa: E731
    assert in_role(at, "fresh.confirm.1") and not in_role(at, "fresh.look")  # u == cut: next range
    assert in_role(above, "fresh.look")  # u < cut: this range


def test_a_pool_that_is_all_consumed_has_empty_slices(world):
    rows, _, _ = world
    carved = tlog_fresh.carve(rows, {_key(row) for row in rows}, salt=SALT, bounds=BOUNDS)
    assert carved == {role: [] for role in FRESH_ROLES}


@pytest.mark.parametrize("bounds", [
    (Fraction(1, 5), Fraction(1, 2)), (Fraction(1, 5),) * 3,
    (Fraction(1, 2), Fraction(1, 5), Fraction(4, 5)), (Fraction(0), Fraction(1, 2), Fraction(4, 5)),
    (Fraction(1, 5), Fraction(1, 2), Fraction(6, 5)), (Fraction(-1, 5), Fraction(1, 2), Fraction(4, 5)),
])
def test_bounds_that_are_not_three_increasing_fractions_in_zero_to_one_are_refused(world, bounds):
    rows, _, consumed = world
    with pytest.raises(ValueError):
        tlog_fresh.carve(rows, consumed, salt=SALT, bounds=bounds)


def test_an_empty_salt_is_refused(world):
    rows, _, consumed = world
    with pytest.raises(ValueError):
        tlog_fresh.carve(rows, consumed, salt="", bounds=BOUNDS)


@pytest.mark.parametrize("change", [{"role": "look"}, {"role": "confirm.1"}, {"usable": False}])
def test_a_row_that_is_not_a_usable_train_row_is_refused(world, change):
    rows, _, consumed = world
    with pytest.raises(ValueError):
        tlog_fresh.carve([{**rows[0], **change}, *rows[1:]], consumed, salt=SALT, bounds=BOUNDS)


def test_the_salt_and_the_bounds_have_no_defaults():
    for function in (tlog_fresh.carve, tlog_fresh.run_carve):
        parameters = inspect.signature(function).parameters
        assert parameters["salt"].default is inspect.Parameter.empty
        assert parameters["bounds"].default is inspect.Parameter.empty


# --- the walk-consumed set ----------------------------------------------------------------------


def test_the_walk_head_is_the_first_rows_of_the_schedules_interleave(world):
    rows, schedule, consumed = world
    assert tlog_fresh.walk_head_keys(rows, schedule, WALK_LENGTH) == consumed
    assert tlog_fresh.WALK_CONSUMED_ROWS == 149_543


def test_consumed_file_keys_are_the_union_of_the_files_keys(tmp_path):
    first, second = tmp_path / "a.jsonl.gz", tmp_path / "b.jsonl.gz"
    for path, keys in ((first, [("clean", "s", 1), ("clean", "s", 2)]),
                       (second, [("clean", "s", 2), ("unclean", "u", 0)])):
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            stream.write("".join(json.dumps({"split": s, "shard_file": f, "row": r}) + "\n"
                                 for s, f, r in keys))
    assert tlog_fresh.consumed_file_keys((first, second)) == {
        ("clean", "s", 1), ("clean", "s", 2), ("unclean", "u", 0)}


def test_the_consumed_key_files_are_the_two_committed_files_by_their_own_sha256():
    assert tlog_fresh.CONSUMED_DIR == CONSUMED_DIR
    assert [path.name for path in tlog_fresh.CONSUMED_FILES] == list(CONSUMED_SHA256)
    for path in tlog_fresh.CONSUMED_FILES:
        assert path.parent == CONSUMED_DIR
        assert sha256_file(path) == CONSUMED_SHA256[path.name]


def test_the_first_149543_walk_rows_are_the_union_of_the_two_consumed_key_files():
    """The amendment's cross-check on the real pool and schedule (metadata only, no audio)."""
    rows = tlog_pool.load_training_rows()
    schedule = tlog_schedule.read_schedule()
    walked = tlog_fresh.walk_head_keys(rows, schedule, tlog_fresh.WALK_CONSUMED_ROWS)
    keys = tlog_fresh.consumed_file_keys()
    assert len(walked) == tlog_fresh.WALK_CONSUMED_ROWS == 73_990 + 75_553
    assert len(keys) == 149_543
    assert walked == keys


# --- the amendment gate -------------------------------------------------------------------------


def _git(directory: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.com",
                    "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                   cwd=directory, check=True, capture_output=True)


def _doc_repo(tmp_path: Path, text: str = APPROVED, *, commit: bool = True) -> tuple[Path, Path]:
    repo = tmp_path / "gate-repo"
    (repo / "docs").mkdir(parents=True)
    _git(repo, "init", "-q")
    doc = repo / "docs" / "tlog-fresh-slices-amendment.md"
    doc.write_text(text, encoding="utf-8")
    if commit:
        _git(repo, "add", ".")
        _git(repo, "commit", "-q", "-m", "amendment")
    return repo, doc


def test_an_owner_approved_committed_amendment_passes_and_returns_its_sha256(tmp_path):
    repo, doc = _doc_repo(tmp_path)
    assert tlog_fresh.require_approved_amendment(doc, repo=repo) == sha256_file(doc)
    assert tlog_fresh.require_approved_amendment(doc, repo=repo, salt=SALT) == sha256_file(doc)
    assert tlog_fresh.amendment_salt(doc) == SALT + ":"


def test_an_amendment_with_no_salt_line_is_refused(tmp_path):
    repo, doc = _doc_repo(tmp_path, APPROVED.replace(f"**Salt:** `{SALT}:`\n\n", ""))
    with pytest.raises(ValueError, match="Salt"):
        tlog_fresh.require_approved_amendment(doc, repo=repo)


def test_a_salt_that_is_not_the_amendments_literal_minus_its_colon_is_refused(tmp_path):
    """The CLI joins the salt to the group key with ``:``; passing the literal doubles it."""
    repo, doc = _doc_repo(tmp_path)
    for salt in (SALT + ":", SALT + "-other"):
        with pytest.raises(ValueError, match="salt"):
            tlog_fresh.require_approved_amendment(doc, repo=repo, salt=salt)


@pytest.mark.parametrize("status", [
    "**Status: DRAFT 2026-11-28. Not approved. Owner approval required.**",
    "**Status:** frozen <date>, owner-approved <date> (<issue comment URL>)",
    "**Status:** frozen 2026-12-01, owner-approved 2026-12-01",  # no URL
    "**Status:** frozen 2026-12-01, approved by the owner (https://example.com/1)",
    "**Status:** owner-approved on 2026-12-01 (https://example.com/1)",  # not the pinned phrase
])
def test_an_amendment_whose_status_line_is_not_approved_with_a_date_and_a_url_is_refused(
        tmp_path, status):
    repo, doc = _doc_repo(tmp_path, f"# t\n\n{status}\n")
    with pytest.raises(ValueError):
        tlog_fresh.require_approved_amendment(doc, repo=repo)


def test_approval_text_outside_the_status_line_does_not_count(tmp_path):
    text = ("# t\n\n**Status: DRAFT. Not approved.**\n\n"
            "owner-approved 2026-12-01 (https://example.com/1)\n")
    repo, doc = _doc_repo(tmp_path, text)
    with pytest.raises(ValueError):
        tlog_fresh.require_approved_amendment(doc, repo=repo)


def test_an_uncommitted_or_changed_amendment_is_refused(tmp_path):
    repo, doc = _doc_repo(tmp_path, commit=False)
    with pytest.raises(ValueError, match="commit"):
        tlog_fresh.require_approved_amendment(doc, repo=repo)  # untracked
    _git(repo, "add", ".")
    with pytest.raises(ValueError, match="commit"):
        tlog_fresh.require_approved_amendment(doc, repo=repo)  # staged only
    _git(repo, "commit", "-q", "-m", "amendment")
    tlog_fresh.require_approved_amendment(doc, repo=repo)
    doc.write_text(APPROVED + "edited\n", encoding="utf-8")
    with pytest.raises(ValueError, match="commit"):
        tlog_fresh.require_approved_amendment(doc, repo=repo)  # changed since HEAD


def test_a_missing_or_foreign_amendment_is_refused(tmp_path):
    repo, doc = _doc_repo(tmp_path)
    with pytest.raises(ValueError):
        tlog_fresh.require_approved_amendment(tmp_path / "nowhere.md", repo=repo)
    outside = tmp_path / "outside.md"
    outside.write_text(APPROVED, encoding="utf-8")
    with pytest.raises(ValueError):
        tlog_fresh.require_approved_amendment(outside, repo=repo)


# --- the carve command --------------------------------------------------------------------------


def _consumed_files(tmp_path: Path, consumed: set) -> tuple[Path, Path]:
    ordered = sorted(consumed)
    paths = (tmp_path / "consumed-a.jsonl.gz", tmp_path / "consumed-b.jsonl.gz")
    for path, keys in zip(paths, (ordered[:25], ordered[25:])):
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            stream.write("".join(json.dumps({"split": s, "shard_file": f, "row": r}) + "\n"
                                 for s, f, r in keys))
    return paths


@pytest.fixture
def carve_inputs(tmp_path, world):
    rows, schedule, consumed = world
    schedule_path = tmp_path / "schedule.json"
    tlog_schedule.write_schedule(schedule, schedule_path)
    repo, doc = _doc_repo(tmp_path)
    return {"pool_rows": rows, "schedule_path": schedule_path,
            "consumed_files": _consumed_files(tmp_path, consumed), "salt": SALT,
            "bounds": BOUNDS, "amendment": doc, "repo": repo, "walk_length": WALK_LENGTH}


def test_run_carve_writes_the_slices_and_a_record_that_cites_the_amendment_by_sha(
        tmp_path, carve_inputs, world):
    rows, schedule, consumed = world
    out = tmp_path / "carve"
    record = tlog_fresh.run_carve(out, **carve_inputs)
    assert json.loads((out / "carve.json").read_text(encoding="utf-8")) == record
    assert record["salt"] == SALT and record["walk_length"] == WALK_LENGTH
    assert record["doc_salt"] == SALT + ":" and record["draw_prefix"] == SALT + ":"
    assert record["bounds"] == [str(bound) for bound in BOUNDS]
    assert record["amendment_sha256"] == sha256_file(carve_inputs["amendment"])
    assert record["schedule_sha256"] == sha256_file(carve_inputs["schedule_path"])
    assert record["pool"] == {"rows": len(rows), "rows_sha256": tlog_pool.rows_digest(rows)}
    assert record["consumed_files"] == {path.name: sha256_file(path)
                                        for path in carve_inputs["consumed_files"]}
    carved = tlog_fresh.read_carve(out)
    expected = _expected(rows, consumed)
    assert {role: {_key(row) for row in carved[role]} for role in FRESH_ROLES} == expected
    sliced = set().union(*expected.values())
    remaining = [row for row in rows if _key(row) not in sliced]
    assert record["training_v2"] == {"count": len(remaining),
                                     "rows_sha256": tlog_pool.rows_digest(remaining)}


def test_run_carve_is_byte_identical_for_the_same_inputs(tmp_path, carve_inputs):
    for name in ("one", "two"):
        tlog_fresh.run_carve(tmp_path / name, **carve_inputs)
    for path in sorted((tmp_path / "one").iterdir()):
        assert path.read_bytes() == (tmp_path / "two" / path.name).read_bytes(), path.name


def test_the_walk_consumed_rows_come_from_the_schedule_not_from_the_key_files(
        tmp_path, carve_inputs, world):
    """The rule is positional and names no model: the files are a cross-check, not the rule."""
    rows, _, consumed = world
    empty = tmp_path / "empty.jsonl.gz"
    with gzip.open(empty, "wt", encoding="utf-8") as stream:
        stream.write("")
    tlog_fresh.run_carve(tmp_path / "carve", **{**carve_inputs, "consumed_files": (empty,)})
    carved = tlog_fresh.read_carve(tmp_path / "carve")
    assert {role: {_key(row) for row in carved[role]} for role in FRESH_ROLES} == _expected(
        rows, consumed)


@pytest.mark.parametrize("status", ["draft", "uncommitted", "missing"])
def test_run_carve_refuses_without_an_approved_committed_amendment_and_writes_nothing(
        tmp_path, carve_inputs, status):
    if status == "draft":
        repo, doc = _doc_repo(tmp_path / "draft", "# t\n\n**Status: DRAFT.**\n")
    elif status == "uncommitted":
        repo, doc = _doc_repo(tmp_path / "uncommitted", commit=False)
    else:
        repo, doc = carve_inputs["repo"], tmp_path / "nowhere.md"
    out = tmp_path / "carve"
    with pytest.raises(ValueError):
        tlog_fresh.run_carve(out, **{**carve_inputs, "repo": repo, "amendment": doc})
    assert not out.exists()


def test_run_carve_refuses_a_salt_the_amendment_does_not_fix_and_writes_nothing(
        tmp_path, carve_inputs):
    out = tmp_path / "carve"
    with pytest.raises(ValueError, match="salt"):
        tlog_fresh.run_carve(out, **{**carve_inputs, "salt": SALT + ":"})
    assert not out.exists()


def test_the_cli_refuses_before_it_reads_the_pool_when_the_amendment_is_not_committed(
        tmp_path, monkeypatch):
    from tadabur import tlog_overlap

    def forbidden(*args, **kwargs):
        raise AssertionError("the pool was read before the amendment gate")

    monkeypatch.setattr(tlog_overlap, "iter_pool_rows", forbidden)
    monkeypatch.setattr(tlog_pool, "load_training_rows", forbidden)
    outside = tmp_path / "amendment.md"  # approved in text, but in no repository
    outside.write_text(APPROVED, encoding="utf-8")
    out = tmp_path / "carve"
    with pytest.raises((ValueError, SystemExit)):
        tlog_fresh.main(["carve", "--amendment", str(outside), "--salt", SALT,
                         "--bounds", "1/5", "1/2", "4/5", "--out-dir", str(out)])
    assert not out.exists()


# --- the identification pipeline, on fake engines -----------------------------------------------


@pytest.fixture
def engine(monkeypatch):
    """The teacher and the S5 engine replaced at the seams: no GPU, no model, no audio."""
    monkeypatch.setattr(tlog_pool, "D_MAX_STOP_SHARE", 1.0)  # the stop has its own test
    monkeypatch.setattr(tlog_pool, "decoder", lambda: (object(), {"identity": "fake"}, "fp"))

    def decode_rows(rows, *, d_max, cache_dir, scratch, already=(), teacher=None):
        return [tlog_pool.decode_record(
            split=row["split"], shard_file=row["shard_file"], row=row["row"],
            audio_path=row["audio_path"], audio_sha256=row["audio_sha256"],
            duration_s=row["duration_s"], decode_mode=tlog_pool.WHOLE_CLIP,
            spans=SPANS_SENTINEL, filename_label=row.get("filename_label"))
            for row in sorted(rows, key=_key) if row["duration_s"] <= d_max]

    def identify_rows(rows, *, database, bars, k):
        sources = ("both", "identified", "filename")
        return [tlog_pool.with_keys(
            {"label_source": sources[row["row"] % 3], "straddles": False, "id_floor_ok": True,
             "assigned_label": LABEL_SENTINEL, "decode_mode": tlog_pool.WHOLE_CLIP}, row)
            for row in rows]

    monkeypatch.setattr(tlog_pool, "decode_rows", decode_rows)
    monkeypatch.setattr(tlog_pool, "identify_rows", identify_rows)
    monkeypatch.setattr(tlog_ident, "load_identifier", lambda *a, **k: (object(), {}, 1))


def _run(tmp_path: Path, carve_inputs: dict, *, name: str = "run", salt: str = SALT,
         amendment: tuple[Path, Path] | None = None) -> dict:
    """One carve-decode-identify-manifests pass. ``amendment`` is ``_doc_repo``'s ``(repo, doc)``."""
    base = tmp_path / name
    paths = {key: base / key for key in ("carve", "decodes", "ident", "fresh", "exposure")}
    paths["exposure"].mkdir(parents=True)
    inputs = {**carve_inputs, "salt": salt}
    if amendment is not None:
        inputs["repo"], inputs["amendment"] = amendment
    tlog_fresh.run_carve(paths["carve"], **inputs)
    tlog_fresh.decode(carve_dir=paths["carve"], out_dir=paths["decodes"],
                      cache_dir=base / "cache", d_max=D_MAX)
    tlog_fresh.identify(carve_dir=paths["carve"], decodes_dir=paths["decodes"],
                        out_dir=paths["ident"], d_max=D_MAX)
    tlog_fresh.manifests(carve_dir=paths["carve"], ident_dir=paths["ident"],
                         fresh_dir=paths["fresh"], exposure_dir=paths["exposure"])
    return paths


@pytest.fixture
def pipeline(tmp_path, carve_inputs, engine):
    return _run(tmp_path, carve_inputs)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_the_decode_trees_hold_the_rows_up_to_d_max_and_the_ident_trees_every_carved_row(
        pipeline):
    carved = tlog_fresh.read_carve(pipeline["carve"])
    for role in FRESH_ROLES:
        wanted = {_key(row) for row in carved[role]}
        decoded = tlog_pool.read_ident_tree(role, ident_dir=pipeline["decodes"])
        assert {_key(row) for row in decoded} == {_key(row) for row in carved[role]
                                                  if row["duration_s"] <= D_MAX}
        identified = tlog_pool.read_ident_tree(role, ident_dir=pipeline["ident"])
        assert {_key(row) for row in identified} == wanted
        for row in identified:
            if row["duration_s"] > D_MAX:
                assert row["decode_mode"] == tlog_pool.NOT_DECODED
                assert row["label_source"] == "none"
            else:
                assert row["decode_mode"] == tlog_pool.WHOLE_CLIP


def test_a_slice_with_more_than_the_d_max_share_above_it_stops_the_run(
        tmp_path, carve_inputs, engine, monkeypatch):
    monkeypatch.setattr(tlog_pool, "D_MAX_STOP_SHARE", 0.01)
    tlog_fresh.run_carve(tmp_path / "carve", **carve_inputs)
    with pytest.raises(RuntimeError) as error:
        tlog_fresh.decode(carve_dir=tmp_path / "carve", out_dir=tmp_path / "decodes",
                          cache_dir=tmp_path / "cache", d_max=5.0)  # every 10 s clip is above
    assert PATH_SENTINEL not in str(error.value) and LABEL_SENTINEL not in str(error.value)


def test_the_manifests_are_the_ident_rows_with_group_key_u_stratum_and_the_frozen_gating_flag(
        pipeline, world):
    rows, _, consumed = world
    group_of = {_key(row): row["group_key"] for row in rows}
    expected = _expected(rows, consumed)
    for role in FRESH_ROLES:
        manifest = _read_jsonl(pipeline["fresh"] / f"{SHORT[role]}.jsonl")
        assert {_key(row) for row in manifest} == expected[role]
        assert [_key(row) for row in manifest] == sorted(_key(row) for row in manifest)
        for row in manifest:
            assert set(row) == set(tlog_tranches.MANIFEST_FIELDS) | {"u"}
            assert row["group_key"] == group_of[_key(row)] and row["u"] == _u(row["group_key"])
            gating = (row["split"] == "clean" and row["label_source"] == "both"
                      and not row["straddles"])
            assert (row["stratum"] == "gating") == gating
            assert row["stratum"] == tlog_tranches.stratum_of(row)


def test_the_meta_records_the_salt_bounds_pins_and_counts_per_role_and_split(
        pipeline, carve_inputs, world):
    rows, _, consumed = world
    meta = json.loads((pipeline["fresh"] / "meta.json").read_text(encoding="utf-8"))
    carve = json.loads((pipeline["carve"] / "carve.json").read_text(encoding="utf-8"))
    assert meta["salt"] == SALT and meta["bounds"] == [str(bound) for bound in BOUNDS]
    for field in ("amendment_sha256", "pool", "schedule_sha256", "consumed_files", "walk_length"):
        assert meta[field] == carve[field], field
    assert meta["amendment_sha256"] == sha256_file(carve_inputs["amendment"])
    expected = _expected(rows, consumed)
    for role in FRESH_ROLES:
        counts = {split: sum(1 for key in expected[role] if key[0] == split)
                  for split in ("clean", "unclean")}
        assert meta["split_counts"][role] == counts
        summary = meta["roles"][role]
        assert summary["rows"] == len(expected[role])
        assert set(summary) >= {"rows", "entries", "strata", "gating"}
    assert meta["model"] == tlog_ident.BASE_MODEL and meta["revision"] == tlog_ident.BASE_REVISION


def test_the_exposure_uses_are_the_manifests_and_training_v2_is_the_pool_minus_the_slices(
        pipeline, world):
    rows, _, consumed = world
    registry = exposure.load_registry(pipeline["exposure"])
    sliced = set()
    for role in FRESH_ROLES:
        manifest = _read_jsonl(pipeline["fresh"] / f"{SHORT[role]}.jsonl")
        sliced |= {_key(row) for row in manifest}
        assert set(registry.clips[f"tlog.{role}"]) == set(tlog_tranches.exposure_rows(manifest))
    remaining = [row for row in rows if _key(row) not in sliced]
    amendment_sha = json.loads(
        (pipeline["fresh"] / "meta.json").read_text(encoding="utf-8"))["amendment_sha256"]
    v2 = registry.row_sets[exposure.TLOG_TRAINING_V2]
    assert (v2.count, v2.rows_sha256) == (len(remaining), tlog_pool.rows_digest(remaining))
    assert dict(v2.predicate) == tlog_fresh.training_v2_predicate(amendment_sha)
    assert amendment_sha in v2.predicate["text"]
    assert v2.predicate["code"] == "tadabur.tlog_fresh.training_v2_rows"
    assert v2.overlay_commit == tlog_pool.overlay_data_commit()


def test_the_same_salt_writes_byte_identical_artifacts_and_another_salt_does_not(
        tmp_path, carve_inputs, engine, pipeline):
    again = _run(tmp_path, carve_inputs, name="again")
    for key in ("fresh", "exposure", "carve"):
        for path in sorted(pipeline[key].iterdir()):
            if path.name.startswith("provenance"):
                continue  # it cites its label files by absolute path, which differs per directory
            assert path.read_bytes() == (again[key] / path.name).read_bytes(), (key, path.name)
    other_salt = SALT + "-other"
    other = _run(tmp_path, carve_inputs, name="other", salt=other_salt,
                 amendment=_doc_repo(tmp_path / "other-amendment", _approved(other_salt + ":")))
    assert ((pipeline["fresh"] / "look.jsonl").read_bytes()
            != (other["fresh"] / "look.jsonl").read_bytes())


def test_manifests_refuse_ident_rows_that_are_not_exactly_the_carved_rows(
        tmp_path, pipeline):
    tree = pipeline["ident"] / "fresh.confirm.1" / "clean.jsonl.gz"
    kept = [json.loads(line) for line in gzip.decompress(tree.read_bytes()).decode().splitlines()]
    tree.write_bytes(gzip.compress(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in kept[1:]).encode(), mtime=0))
    with pytest.raises(ValueError) as error:
        tlog_fresh.manifests(carve_dir=pipeline["carve"], ident_dir=pipeline["ident"],
                             fresh_dir=tmp_path / "again-fresh", exposure_dir=pipeline["exposure"])
    assert PATH_SENTINEL not in str(error.value) and LABEL_SENTINEL not in str(error.value)


def test_the_slices_stay_disjoint_from_each_other_across_the_clip_uses(pipeline):
    registry = exposure.load_registry(pipeline["exposure"])
    tlog_tranches.require_disjoint_uses(
        {f"tlog.{role}": registry.clips[f"tlog.{role}"] for role in FRESH_ROLES})


# --- lineage: every artifact is clean and the consumed metas are never read ---------------------


def _artifact_text(path: Path) -> str:
    data = path.read_bytes()
    return (gzip.decompress(data) if path.suffix == ".gz" else data).decode("utf-8")


def test_every_s1_artifact_passes_the_lineage_scan(pipeline):
    scanned = 0
    for key in ("carve", "decodes", "ident", "fresh", "exposure"):
        for path in sorted(pipeline[key].rglob("*")):
            if path.is_file():
                assert lineage.scan_text(path.name, _artifact_text(path)) == [], path
                scanned += 1
    assert scanned > 20
    for path in (pipeline["fresh"] / "meta.json", pipeline["fresh"] / "provenance.json",
                 pipeline["ident"] / "provenance.json", pipeline["carve"] / "carve.json"):
        lineage.require_clean(json.loads(path.read_text(encoding="utf-8")))


def test_the_provenance_names_the_base_teacher_as_its_only_parent(pipeline):
    for path in (pipeline["ident"] / "provenance.json", pipeline["fresh"] / "provenance.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert lineage.forbidden_hits(manifest) == []
        assert [parent["name"] for parent in manifest["parents"]] == ["muaalem-base"]
        assert manifest["parents"][0]["hub_revision"] == tlog_ident.BASE_REVISION
        assert manifest["source"] == "tlog"
    committed = json.loads((pipeline["fresh"] / "provenance.json").read_text(encoding="utf-8"))
    assert {Path(entry["path"]).name for entry in committed["label_files"]} >= {
        "look.jsonl", "confirm.1.jsonl", "confirm.2.jsonl"}


def test_no_s1_step_reads_a_consumed_meta_file(tmp_path, carve_inputs, engine, monkeypatch):
    opened: list[str] = []
    real_open = builtins.open

    def spy(file, *args, **kwargs):
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy)
    for method in ("read_text", "read_bytes", "open"):
        original = getattr(Path, method)

        def recorded(self, *args, __original=original, **kwargs):
            opened.append(str(self))
            return __original(self, *args, **kwargs)

        monkeypatch.setattr(Path, method, recorded)
    _run(tmp_path, carve_inputs)
    tlog_fresh.consumed_file_keys()
    assert any(name.endswith("consonant2.jsonl.gz") for name in opened)  # the spy sees reads
    assert not [name for name in opened if "consumed" in name and name.endswith("meta.json")]


def test_the_module_never_names_a_consumed_meta_file_and_scans_clean():
    path = Path(__file__).parent / "tlog_fresh.py"
    source = path.read_text(encoding="utf-8")
    assert lineage.scan_text(path.name, source) == []
    assert not re.search(r"consonant\d\.meta|consumed/[^\n]*meta|CONSUMED_DIR[^\n]*meta|"
                         r"consumed[^\n]*glob[^\n]*meta", source)


# --- sealed: counts and row keys only -----------------------------------------------------------


def test_no_label_decode_or_audio_path_reaches_stdout_or_stderr(
        tmp_path, carve_inputs, engine, capsys):
    _run(tmp_path, carve_inputs)
    captured = capsys.readouterr()
    for sentinel in (PATH_SENTINEL, LABEL_SENTINEL, SPANS_SENTINEL):
        assert sentinel not in captured.out and sentinel not in captured.err


# --- the teacher is reached only through the pool -----------------------------------------------


def test_the_module_reaches_the_teacher_only_through_the_pool_and_no_student_model():
    tree = ast.parse((Path(__file__).parent / "tlog_fresh.py").read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = "." * node.level + (node.module or "")
            imported |= {base, *(f"{base}.{alias.name}".lstrip(".") for alias in node.names)}
    parts = {part for name in imported for part in name.split(".") if part}
    assert not parts & {"inference", "torch", "transformers", "tlog_ident_decode", "muaalem",
                        "muaalem_audio", "eval_harness", "decode_evalset"}
    assert "tlog_pool" in parts
    names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names & {"load_decoder", "AutoModel", "from_pretrained"}
    assert re.search(r"tlog_pool\.decode_rows", (Path(__file__).parent / "tlog_fresh.py")
                     .read_text(encoding="utf-8"))


# --- the old roles' leakage groups (self-check r1, S1.1) ----------------------------------------


def test_the_slices_hold_no_group_the_committed_old_roles_hold(world):
    """The old five roles' groups are leakage units: a fresh slice may not reuse one."""
    rows, _, consumed = world
    carved = tlog_fresh.carve(rows, consumed, salt=SALT, bounds=BOUNDS)
    old = {group for members in tlog_tranches.split_groups().values() for group in members}
    for role in FRESH_ROLES:
        assert {row["group_key"] for row in carved[role]}.isdisjoint(old), role


def test_manifests_refuse_a_carved_group_an_old_tlog_role_holds(pipeline, monkeypatch):
    shared = sorted({row["group_key"]
                     for rows in tlog_fresh.read_carve(pipeline["carve"]).values()
                     for row in rows})
    assert shared
    monkeypatch.setattr(tlog_tranches, "split_groups",
                        lambda *args, **kwargs: {"tlog.confirm.1": set(shared)})
    with pytest.raises(ValueError) as error:
        tlog_fresh.manifests(carve_dir=pipeline["carve"], ident_dir=pipeline["ident"],
                             fresh_dir=pipeline["fresh"], exposure_dir=pipeline["exposure"])
    assert PATH_SENTINEL not in str(error.value) and LABEL_SENTINEL not in str(error.value)


# --- the identification producer's lineage (reviewer r1, R1.1/R1.2) ----------------------------


def test_manifests_refuse_an_ident_producer_that_names_excluded_lineage(pipeline):
    path = pipeline["ident"] / "provenance.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["parents"] = [{"name": "consonant3_candidate", "sha256": "1" * 64}]
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        tlog_fresh.manifests(carve_dir=pipeline["carve"], ident_dir=pipeline["ident"],
                             fresh_dir=pipeline["fresh"], exposure_dir=pipeline["exposure"])


def test_manifests_refuse_an_ident_tree_the_producer_does_not_bind(pipeline):
    tree = pipeline["ident"] / "fresh.look" / "clean.jsonl.gz"
    rows = [json.loads(line) for line in _artifact_text(tree).splitlines()]
    rows[0] = {**rows[0], "score": "tampered"}
    tree.write_bytes(gzip.compress(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode(), mtime=0))
    with pytest.raises(ValueError, match="bind"):
        tlog_fresh.manifests(carve_dir=pipeline["carve"], ident_dir=pipeline["ident"],
                             fresh_dir=pipeline["fresh"], exposure_dir=pipeline["exposure"])


def test_manifests_refuse_a_duplicated_ident_row(pipeline):
    tree = pipeline["ident"] / "fresh.confirm.1" / "clean.jsonl.gz"
    rows = [json.loads(line) for line in _artifact_text(tree).splitlines()]
    tree.write_bytes(gzip.compress(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in [*rows, rows[0]]).encode(),
        mtime=0))
    with pytest.raises(ValueError, match="duplicated"):
        tlog_fresh.manifests(carve_dir=pipeline["carve"], ident_dir=pipeline["ident"],
                             fresh_dir=pipeline["fresh"], exposure_dir=pipeline["exposure"])


# --- the production CLI's gate and its consumed evidence (reviewer r1, R1.3/R1.5) --------------


def test_an_approval_outside_the_checkout_cannot_reach_the_production_pool(tmp_path, monkeypatch):
    _, doc = _doc_repo(tmp_path)  # committed and approved, but in another repository

    def forbidden(*args, **kwargs):
        raise AssertionError("the production pool was read")

    monkeypatch.setattr(tlog_pool, "load_training_rows", forbidden)
    out = tmp_path / "carve"
    with pytest.raises((ValueError, SystemExit)):
        tlog_fresh.main(["carve", "--amendment", str(doc), "--salt", SALT,
                         "--bounds", "1/5", "1/2", "4/5", "--out-dir", str(out)])
    assert not out.exists()


def test_run_carve_cites_each_consumed_file_by_path_and_digest(tmp_path, carve_inputs):
    record = tlog_fresh.run_carve(tmp_path / "carve", **carve_inputs)
    cited = record["consumed_paths"]
    assert [entry["path"] for entry in cited] == [
        str(path) for path in carve_inputs["consumed_files"]]
    assert [entry["sha256"] for entry in cited] == [
        sha256_file(path) for path in carve_inputs["consumed_files"]]


def test_run_carve_refuses_consumed_files_that_share_a_basename(tmp_path, carve_inputs):
    copies = []
    for directory, path in zip(("one", "two"), carve_inputs["consumed_files"]):
        (tmp_path / directory).mkdir(exist_ok=True)
        copy = tmp_path / directory / "same.jsonl.gz"
        copy.write_bytes(path.read_bytes())
        copies.append(copy)
    out = tmp_path / "carve"
    with pytest.raises(ValueError, match="basename"):
        tlog_fresh.run_carve(out, **{**carve_inputs, "consumed_files": tuple(copies)})
    assert not out.exists()
