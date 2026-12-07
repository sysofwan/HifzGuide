"""Clean-tlog S1 (#337): the fresh look/confirm slices carved from the training pool.

The amendment (``docs/tlog-fresh-slices-amendment.md``, which lands only once the owner
approves it) draws three slices from the groups no earlier round consumed::

    fresh.look       u' < cut(0)
    fresh.confirm.1  cut(0) <= u' < cut(1)
    fresh.confirm.2  cut(1) <= u' < cut(2)

``u'`` is the first eight bytes of ``sha256("<salt>:<group_key>")`` as an integer, the
:func:`tadabur.tlog_index.group_hash` shape, and each ``cut`` is the bound's exact integer
numerator over ``2**64``. A group holding any row among the frozen schedule's first
:data:`WALK_CONSUMED_ROWS` walk rows is ineligible as a whole, and a slice takes every pool
row of its groups. The remainder is ``tlog.training.v2``.

Phase 1 is tooling: every run here is driven by the caller's salt and bounds, so the figures
the amendment proposes stay the owner's to approve. The salt and bounds have no defaults.

The commands, from ``tools/``::

    python -m tadabur.tlog_fresh carve --amendment docs/... --salt S --bounds A B C \
        --out-dir /scratch/fresh
    python -m tadabur.tlog_fresh decode --carve-dir ... --cache-dir ... --out-dir ... --pr 337
    python -m tadabur.tlog_fresh identify --carve-dir ... --decodes-dir ... --out-dir ... --pr 337
    python -m tadabur.tlog_fresh manifests --carve-dir ... --ident-dir ... \
        --fresh-dir tools/tadabur/tlog/fresh --exposure-dir tools/tadabur/exposure --pr 337

``carve`` refuses unless ``--amendment`` is a committed file whose status line records the
owner's approval, and only manifests and provenance are committed: audio, decodes and the
consumed-key logs stay in scratch. The fresh confirm slices are sealed: logs and messages
carry counts and row keys only, never a label, a decode or an audio path.

The base teacher is reached only through :func:`tadabur.tlog_pool.decoder` (inside
``decode_rows``) and S5's ``load_identifier``; no student or candidate model decodes a fresh
row. The two consumed key files are cited by path and SHA-256 only: the directory's other
records name excluded lineage and are never read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from itertools import islice
from pathlib import Path
from typing import Any

from training import lineage

from . import exposure, tlog_ident, tlog_pool, tlog_schedule, tlog_tranches
from .tlog_index import (read_jsonl, repo_relative, require_clean_tree, require_committed,
                         sha256_file, write_json, write_jsonl, write_shard)
from .tlog_pass1 import read_jsonl_gz

#: The three fresh roles, in draw order: the manifest and clip-use suffix is the role without
#: ``"fresh."``.
FRESH_ROLES = ("fresh.look", "fresh.confirm.1", "fresh.confirm.2")
#: Where the committed manifests (``look.jsonl``, ``confirm.1.jsonl``, ``confirm.2.jsonl``)
#: and ``meta.json`` live. :func:`fresh_groups` reads each manifest; an absent one is an empty
#: slice.
FRESH_DIR = Path(__file__).parent / "tlog" / "fresh"
#: The consumed-key logs a cross-check reads (never the rest of the directory).
CONSUMED_DIR = Path(__file__).parent / "tlog" / "consumed"
CONSUMED_FILES = (CONSUMED_DIR / "consonant2.jsonl.gz", CONSUMED_DIR / "consonant3.jsonl.gz")
#: The frozen schedule's walk prefix the amendment makes ineligible: the rows round 2 consumed.
WALK_CONSUMED_ROWS = 149_543

ROOT = Path(__file__).resolve().parents[2]

_APPROVED = re.compile(r"owner-approved \d{4}-\d{2}-\d{2}")
_URL = re.compile(r"https?://\S+")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SALT_LINE = re.compile(r"^\*\*Salt:\*\*\s+`([^`]+)`\s*$", re.MULTILINE)


def short(role: str) -> str:
    """A fresh role's manifest and clip-use suffix: its name without ``"fresh."``."""
    return role.removeprefix("fresh.")


def u_prime(salt: str, group_key: str) -> int:
    """A group's salted draw: the first eight bytes of ``sha256("<salt>:<group>")``, big-endian."""
    digest = hashlib.sha256(f"{salt}:{group_key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _cuts(bounds: Sequence[Fraction]) -> list[int]:
    """The three exact integer cut-offs, from three strictly increasing Fractions in ``(0, 1]``."""
    values = list(bounds)
    if len(values) != len(FRESH_ROLES) or not all(isinstance(value, Fraction) for value in values):
        raise ValueError(f"bounds are three Fractions, not {values!r}")
    if not all(Fraction(0) < value <= Fraction(1) for value in values):
        raise ValueError(f"bounds must lie in (0, 1], not {values!r}")
    if not (values[0] < values[1] < values[2]):
        raise ValueError(f"bounds must increase strictly, not {values!r}")
    return [value.numerator * 2**64 // value.denominator for value in values]


def carve(pool_rows: Iterable[Mapping[str, Any]], consumed: Iterable[tuple[str, str, int]], *,
          salt: str, bounds: Sequence[Fraction]) -> dict[str, list[dict]]:
    """The three slices, by the amendment's rule: eligible groups, ``u'``, half-open ranges.

    ``consumed`` is the walk's key set: a group with any of its rows there is ineligible as a
    whole, and every other group takes its ``u'`` draw. A sliced group contributes all of its
    pool rows to one slice, so no group straddles two slices. Rows keep their pool fields plus
    ``role`` (the fresh role) and ``u`` (the exact integer), in row-key order.
    """
    if not isinstance(salt, str) or not salt:
        raise ValueError("the salt is a non-empty string; the draw is the owner's to set")
    cuts = _cuts(bounds)
    rows = [dict(row) for row in pool_rows]
    for row in rows:
        if row.get("role") != "train" or not row.get("usable"):
            raise ValueError(f"{tlog_pool.row_key(row)} is not a usable train row")
    consumed = set(consumed)
    ineligible = {row["group_key"] for row in rows if tlog_pool.row_key(row) in consumed}
    carved: dict[str, list[dict]] = {role: [] for role in FRESH_ROLES}
    for row in rows:
        if row["group_key"] in ineligible:
            continue
        draw = u_prime(salt, row["group_key"])
        for role, cut in zip(FRESH_ROLES, cuts):
            if draw < cut:
                carved[role].append({**row, "role": role, "u": draw})
                break
    return {role: sorted(found, key=tlog_pool.row_key) for role, found in carved.items()}


def walk_head_keys(pool_rows: Iterable[Mapping[str, Any]], schedule: tlog_schedule.Schedule,
                   length: int = WALK_CONSUMED_ROWS) -> set[tuple[str, str, int]]:
    """The keys of the schedule's first ``length`` walk rows: the consumed set's definition."""
    head = list(islice(tlog_schedule.interleave_order(pool_rows, schedule), length))
    if len(head) != length:
        raise ValueError(f"the walk has {len(head)} rows, not the {length} the cut names")
    return {tlog_pool.row_key(row) for row in head}


def consumed_file_keys(paths: Iterable[Path] = CONSUMED_FILES) -> set[tuple[str, str, int]]:
    """The union of the consumed-key files' keys; the walk's cross-check, never its source."""
    return {key for path in paths for key in tlog_schedule.read_consumed_keys(Path(path))}


def amendment_salt(path: Path) -> str:
    """The literal salt the amendment fixes, colon included.

    ``u'`` is ``sha256("<salt>:<group_key>")``, so the document's salt *is* the hash prefix: the
    CLI's ``--salt`` is this string minus its trailing ``:``. A document that states no salt
    cannot fix a draw and is refused.
    """
    path = Path(path)
    match = _SALT_LINE.search(path.read_text(encoding="utf-8"))
    if match is None:
        raise ValueError(f"{path}: no `**Salt:** `<salt>`` line, so the document fixes no draw")
    return match.group(1)


def require_approved_amendment(path: Path, *, repo: Path = ROOT,
                               salt: str | None = None) -> str:
    """Refuse unless ``path`` is committed, unchanged and owner-approved; return its SHA-256.

    The approval is the **Status** line's, not any other line's: the first line starting
    ``**Status`` must hold ``owner-approved YYYY-MM-DD`` and a URL. The **Salt** line must state
    the draw's literal salt (:func:`amendment_salt`). A draft, an uncommitted or edited document,
    a file outside the repository, and a document without a salt all refuse. When ``salt`` is
    given, it must be the document's salt minus its trailing ``:``: the CLI joins the two with
    that colon, so passing the document's literal would double it and carve a different draw.
    """
    path = Path(path)
    try:
        require_committed([path], repo=repo)
    except RuntimeError as error:
        raise ValueError(f"{path} is not a committed amendment: {error}") from error
    doc = path.read_text(encoding="utf-8")
    status = next((line for line in doc.splitlines() if line.strip().startswith("**Status")), None)
    if status is None or not _APPROVED.search(status) or not _URL.search(status):
        raise ValueError(f"{path}: the **Status line must record `owner-approved YYYY-MM-DD` "
                         "and a link to the approval")
    doc_salt = amendment_salt(path)
    if salt is not None and salt != doc_salt.rstrip(":"):
        raise ValueError(f"{path}: the salt {salt!r} is not the document's {doc_salt!r}; "
                         "--salt takes the amendment's salt without its trailing colon")
    return sha256_file(path)


def run_carve(out_dir: Path, *, pool_rows: Iterable[Mapping[str, Any]], schedule_path: Path,
              consumed_files: Iterable[Path], salt: str, bounds: Sequence[Fraction],
              amendment: Path, repo: Path = ROOT,
              walk_length: int = WALK_CONSUMED_ROWS) -> dict:
    """Carve the slices and write ``<out_dir>/carve.json`` and one tree per role.

    The amendment gate runs first: a refused run writes nothing at all, and the salt must be the
    amendment's own (minus its trailing colon), so a copied literal cannot carve a different draw.
    The consumed set is the schedule's walk prefix; the key files are cited by repository path and
    SHA-256, never read for the rule. Returns the record that was written.
    """
    amendment_sha256 = require_approved_amendment(amendment, repo=repo, salt=salt)
    doc_salt = amendment_salt(amendment)
    bounds = tuple(bounds)
    rows = [dict(row) for row in pool_rows]
    consumed_files = [Path(path) for path in consumed_files]
    names = [path.name for path in consumed_files]
    if len(set(names)) != len(names):
        raise ValueError("the consumed key files share a basename; cite distinct paths instead")
    schedule = tlog_schedule.read_schedule(Path(schedule_path))
    carved = carve(rows, walk_head_keys(rows, schedule, walk_length), salt=salt, bounds=bounds)
    sliced = {tlog_pool.row_key(row) for found in carved.values() for row in found}
    remaining = [row for row in rows if tlog_pool.row_key(row) not in sliced]
    digests = {path: sha256_file(path) for path in consumed_files}
    record = {
        "salt": salt,
        "doc_salt": doc_salt,
        "draw_prefix": f"{salt}:",
        "bounds": [str(bound) for bound in bounds],
        "amendment_sha256": amendment_sha256,
        "pool": {"rows": len(rows), "rows_sha256": tlog_pool.rows_digest(rows)},
        "schedule_sha256": sha256_file(Path(schedule_path)),
        "consumed_files": {path.name: digests[path] for path in consumed_files},
        "consumed_paths": [{"path": repo_relative(path, repo), "sha256": digests[path]}
                           for path in consumed_files],
        "walk_length": walk_length,
        "training_v2": {"count": len(remaining),
                        "rows_sha256": tlog_pool.rows_digest(remaining)},
    }
    out = Path(out_dir)
    write_json(record, out / "carve.json")
    for role, found in carved.items():
        write_shard(found, out / f"{role}.jsonl.gz")
    return record


def read_carve(out_dir: Path) -> dict[str, list[dict]]:
    """The carved rows per role, as :func:`run_carve` wrote them."""
    out = Path(out_dir)
    return {role: read_jsonl_gz(out / f"{role}.jsonl.gz") for role in FRESH_ROLES}


def _carve_record(out_dir: Path) -> dict:
    return json.loads((Path(out_dir) / "carve.json").read_text(encoding="utf-8"))


def _require_decode_producer(decodes_dir: Path, roles: Sequence[str]) -> None:
    """Refuse a decode tree whose meta does not name the pinned base teacher.

    The meta is the tree's producer record (:func:`tadabur.tlog_pool.tree_provenance`); an
    excluded decoder's tree would be identified and relabelled as clean without this.
    """
    for role in roles:
        path = Path(decodes_dir) / role / "meta.json"
        if not path.is_file():
            raise ValueError(f"{role}: no decode meta.json, so the producer is unknown")
        meta = json.loads(path.read_text(encoding="utf-8"))
        if (meta.get("model") != tlog_ident.BASE_MODEL
                or meta.get("revision") != tlog_ident.BASE_REVISION
                or lineage.forbidden_hits(meta)):
            raise ValueError(f"{role}: the decode tree is not the pinned base teacher's "
                             "(docs/adr/0014-clean-lineage.md)")


def _ident_producer(ident_dir: Path) -> tuple[list[dict], dict[str, str]]:
    """The identification run's checked producer record: its parents and label digests.

    Refuses a missing record, excluded lineage, a record that is not a ``tlog`` ``label`` run
    of the pinned base teacher as its only parent, and a label entry without a path or digest.
    """
    path = Path(ident_dir) / lineage.FILENAME
    if not path.is_file():
        raise ValueError(f"{path.name} is absent: the identification run's producer record is "
                         "required before its trees are read")
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, Mapping) or lineage.forbidden_hits(record):
        raise ValueError(f"{path.name}: the identification producer names excluded lineage "
                         "(docs/adr/0014-clean-lineage.md)")
    parents = record.get("parents")
    if (record.get("kind") != "label" or record.get("source") != "tlog"
            or not isinstance(parents, list)
            or [parent.get("name") for parent in parents] != ["muaalem-base"]
            or parents[0].get("hub_revision") != tlog_ident.BASE_REVISION):
        raise ValueError(f"{path.name}: the identification producer is not a tlog label run "
                         "of the pinned base teacher")
    digests = {}
    for entry in record.get("label_files") or ():
        try:
            digests[str(Path(entry["path"]).resolve())] = entry["sha256"]
        except (KeyError, TypeError):
            raise ValueError(f"{path.name}: a label entry records no path and digest") from None
    return [dict(parent) for parent in parents], digests


# --- decode and identify ------------------------------------------------------------------------


def _at_or_below(rows: Iterable[Mapping[str, Any]], d_max: float) -> tuple[list[dict], list[dict]]:
    """A slice's rows split at D_max: the ones decode reads, and the ones identify records."""
    rows = list(rows)
    return ([dict(row) for row in rows if row["duration_s"] <= d_max],
            [dict(row) for row in rows if row["duration_s"] > d_max])


def decode(*, carve_dir: Path, out_dir: Path, cache_dir: Path, roles: Sequence[str] = FRESH_ROLES,
           d_max: float | None = None, scratch: Path | None = None,
           pull_request: int | None = None) -> dict:
    """Decode every carved row at or below D_max, one tree per role, after the per-slice stop.

    A slice with strictly more than :data:`tadabur.tlog_pool.D_MAX_STOP_SHARE` of its rows
    above D_max stops the run before any decode: the amendment's stop, rechecked per slice so
    one slice cannot slip past it on the others' rows.
    """
    carved = read_carve(carve_dir)
    d_max = float(tlog_pool.decode_limit()["d_max_seconds"] if d_max is None else d_max)
    selected: list[dict] = []
    role_of: dict[tuple[str, str, int], str] = {}
    for role in roles:
        below, over = _at_or_below(carved[role], d_max)
        tlog_pool.require_d_max_share(len(over), len(below) + len(over), role)
        selected += below
        role_of.update({tlog_pool.row_key(row): role for row in below})
    scratch = Path(scratch) if scratch is not None else Path(cache_dir).parent / "decoded"
    records = tlog_pool.decode_rows(selected, d_max=d_max, cache_dir=Path(cache_dir),
                                    scratch=scratch)
    trees = tlog_pool.decoded_trees(records, populations=roles, population_of=role_of)
    base = {**tlog_pool.tree_provenance(pull_request),
            "schema_version": tlog_pool.SCHEMA_VERSION}
    counts = tlog_pool.write_trees(out_dir, trees, base)
    print(f"fresh decode: {len(records)} rows {json.dumps(counts, sort_keys=True)}", flush=True)
    return counts


def identify(*, carve_dir: Path, decodes_dir: Path, out_dir: Path,
             roles: Sequence[str] = FRESH_ROLES, d_max: float | None = None,
             pull_request: int | None = None) -> dict:
    """Identify the carved decodes with S5's engine, one tree per role, and write provenance.

    A carved row above D_max was never decoded: it is written ``not_decoded:over_d_max`` with
    no label and no floor verdict, so the tree still holds every carved row.
    """
    carved = read_carve(carve_dir)
    d_max = float(tlog_pool.decode_limit()["d_max_seconds"] if d_max is None else d_max)
    _require_decode_producer(Path(decodes_dir), roles)
    database, bars, k = tlog_ident.load_identifier()
    base = {**tlog_pool.tree_provenance(pull_request),
            "schema_version": tlog_pool.SCHEMA_VERSION}
    trees = tlog_pool.identified_trees({role: carved[role] for role in roles},
                                       decodes_dir=Path(decodes_dir), d_max=d_max,
                                       database=database, bars=bars, k=k)
    counts = tlog_pool.write_trees(out_dir, trees, base)
    label_files = [(Path(out_dir) / role / f"{split}.jsonl.gz").resolve()
                   for role in roles for split in ("clean", "unclean")]
    decode_files = [Path(decodes_dir) / role / f"{split}.jsonl.gz"
                    for role in roles for split in ("clean", "unclean")]
    lineage.write_provenance(
        Path(out_dir), kind="label", source="tlog",
        parents=[lineage.base_parent(tlog_ident.BASE_REVISION)],
        data_slices=[{"role": role, "rows": len(carved[role])} for role in roles]
        + [{"path": repo_relative(path), "sha256": sha256_file(path)}
           for path in decode_files],
        label_files=label_files)
    print(f"fresh identify: {json.dumps(counts, sort_keys=True)}", flush=True)
    return counts


# --- the manifests, the clip uses and tlog.training.v2 ------------------------------------------


def training_v2_rows(pool_rows: Iterable[Mapping[str, Any]],
                     fresh_rows: Iterable[Mapping[str, Any]]) -> list[dict]:
    """The pool rows whose key is in no fresh row, in row-key order."""
    fresh = {tlog_pool.row_key(row) for row in fresh_rows}
    return sorted((dict(row) for row in pool_rows if tlog_pool.row_key(row) not in fresh),
                  key=tlog_pool.row_key)


def training_v2_predicate(amendment_sha256: str) -> dict[str, str]:
    """The ``tlog.training.v2`` row-set predicate: the pool minus the three fresh manifests."""
    if not _SHA256.fullmatch(amendment_sha256):
        raise ValueError(f"{amendment_sha256!r} is not a SHA-256")
    return {
        "text": ("tlog.training.v2: the training pool (tadabur.tlog_pool.training_rows) minus "
                 "the rows of tools/tadabur/tlog/fresh/{look,confirm.1,confirm.2}.jsonl, under "
                 "the amendment whose SHA-256 is " + amendment_sha256),
        "code": "tadabur.tlog_fresh.training_v2_rows",
    }


#: What a zero-row ``tlog.training.v2`` records before the real carve: it has no rows and no
#: amendment SHA-256 yet, so it cannot carry the real predicate, and says so rather than
#: looking like the old pool's.
PHASE1_PREDICATE = {
    "text": "phase-1 placeholder: tlog.training.v2 has no rows until the real carve, which "
            "writes tadabur.tlog_fresh.training_v2_rows and the amendment's SHA-256",
    "code": "tadabur.tlog_fresh.training_v2_rows",
}


def empty_training_v2_use(repo: Path = ROOT) -> exposure.RowSetExposure:
    """The zero-row ``tlog.training.v2`` a registry records before the real carve."""
    return exposure.RowSetExposure(tlog_pool.overlay_data_commit(repo), dict(PHASE1_PREDICATE),
                                   0, tlog_pool.rows_digest([]))


def _manifest_rows(fresh_dir: Path, role: str) -> list[dict]:
    path = Path(fresh_dir) / f"{short(role)}.jsonl"
    return read_jsonl(path) if path.is_file() else []


def sealed_row_keys(fresh_dir: Path = FRESH_DIR) -> set[tuple[str, str, int]]:
    """Every committed fresh slice's row keys, both sealed confirms included, for exclusion only.

    A training run proves a prefix row is not reserved by comparing its key here. Only the key
    is used: the slices' audio, decodes and labels are never read, and none of these rows may
    enter a label set (the amendment's prefix property). Reading the committed manifests for
    their keys is what :func:`load_training_v2_rows` already does to build the training set.
    """
    return {tlog_pool.row_key(row) for role in FRESH_ROLES
            for row in _manifest_rows(Path(fresh_dir), role)}


def fresh_groups(fresh_dir: Path = FRESH_DIR) -> dict[str, set[str]]:
    """Each fresh clip use's ``group_key``s, from its committed manifest; absent is empty."""
    return {f"tlog.{role}": {row["group_key"] for row in _manifest_rows(fresh_dir, role)}
            for role in FRESH_ROLES}


def manifests(*, carve_dir: Path, ident_dir: Path, fresh_dir: Path, exposure_dir: Path,
              pull_request: int | None = None) -> dict:
    """Write the three manifests, ``meta.json``, their clip uses, ``tlog.training.v2`` and the
    run's provenance.

    The identification run's producer record is checked first: it must exist, name only the
    pinned base teacher and bind each ident tree's digest, so an excluded decoder's tree is
    refused rather than relabelled. The ident trees must then hold exactly the carved rows,
    each once: a tree that lost, gained or duplicated a row is refused before any manifest is
    written. Each manifest row keeps the ident row's label facts, ``group_key``, ``u`` and
    ``stratum``, so the slice is recomputable from the committed file.
    """
    record = _carve_record(carve_dir)
    carved = read_carve(carve_dir)
    group_keys = {tlog_pool.row_key(row): row["group_key"]
                  for rows in carved.values() for row in rows}
    old_groups = {group for members in tlog_tranches.split_groups().values()
                  for group in members}
    shared = {group for group in group_keys.values() if group in old_groups}
    if shared:
        raise ValueError(
            f"the fresh slices hold {len(shared)} group(s) an old tlog role already reserves; "
            "a leakage group cannot be both a sealed old role's and a fresh slice's")
    parents, digests = _ident_producer(Path(ident_dir))
    rows_by_role: dict[str, list[dict]] = {}
    split_counts = {}
    ident_files = []
    for role in FRESH_ROLES:
        paths = [Path(ident_dir) / role / f"{split}.jsonl.gz"
                 for split in ("clean", "unclean")]
        ident_files += paths
        ident = [row for path in paths for row in read_jsonl_gz(path)]
        keys = [tlog_pool.row_key(row) for row in ident]
        wanted = {tlog_pool.row_key(row) for row in carved[role]}
        if len(set(keys)) != len(keys) or set(keys) != wanted:
            raise ValueError(
                f"{role}: the ident tree holds {len(keys)} rows, not the {len(wanted)} carved "
                f"rows exactly once each ({len(keys) - len(set(keys))} duplicated, "
                f"{len(wanted - set(keys))} missing, {len(set(keys) - wanted)} extra)")
        rows = tlog_tranches.manifest_rows(ident, group_keys)
        draw = {tlog_pool.row_key(row): row["u"] for row in carved[role]}
        rows_by_role[role] = [{**row, "u": draw[tlog_pool.row_key(row)]} for row in rows]
        split_counts[role] = {split: sum(1 for row in rows_by_role[role]
                                        if row["split"] == split)
                              for split in ("clean", "unclean")}
    for path in ident_files:
        if digests.get(str(path.resolve())) != sha256_file(path):
            raise ValueError(f"{path.parent.name}/{path.name}: the identification producer "
                             "record does not bind this tree's digest")
    summaries = {}
    label_files = []
    for role, rows in rows_by_role.items():
        path = Path(fresh_dir) / f"{short(role)}.jsonl"
        write_jsonl(rows, path, sort_keys=True)
        label_files.append(path)
        exposure.write_clip_use(f"tlog.{role}", tlog_tranches.exposure_rows(rows),
                                Path(exposure_dir))
        summaries[role] = tlog_tranches.tranche_summary(rows)
    amendment_sha256 = record["amendment_sha256"]
    write_json({**tlog_pool.tree_provenance(pull_request), **record,
                "model": tlog_ident.BASE_MODEL, "revision": tlog_ident.BASE_REVISION,
                "schema_version": tlog_pool.SCHEMA_VERSION, "roles": summaries,
                "split_counts": split_counts},
               Path(fresh_dir) / "meta.json")
    exposure.write_row_set_use(
        exposure.TLOG_TRAINING_V2,
        exposure.RowSetExposure(tlog_pool.overlay_data_commit(),
                                training_v2_predicate(amendment_sha256),
                                record["training_v2"]["count"],
                                record["training_v2"]["rows_sha256"]),
        Path(exposure_dir))
    lineage.write_provenance(
        Path(fresh_dir), kind="label", source="tlog", parents=parents,
        data_slices=[record], label_files=[*label_files, *ident_files], repo=ROOT)
    print(f"fresh manifests: {json.dumps(split_counts, sort_keys=True)}", flush=True)
    return summaries


def training_v2_use(registry: exposure.ExposureRegistry | None = None
                    ) -> exposure.RowSetExposure:
    """The committed ``tlog.training.v2`` use; a registry without one raises.

    The seam :func:`load_training_v2_rows` verifies and a scheduled reader binds the schedule's
    recorded overlay to: the reader checks the rows against this use's count and hash, and the
    schedule against its overlay commit.
    """
    registry = exposure.load_registry() if registry is None else registry
    use = registry.row_sets.get(exposure.TLOG_TRAINING_V2)
    if use is None:
        raise exposure.ExposureIncomplete(
            f"{exposure.TLOG_TRAINING_V2} has no file in the registry: write it (a zero-row "
            "set before the real carve) before reading it")
    return use


def load_training_v2_rows(registry: exposure.ExposureRegistry | None = None, *,
                          pool_rows: Iterable[Mapping[str, Any]] | None = None,
                          fresh_dir: Path = FRESH_DIR, repo: Path = ROOT) -> list[dict]:
    """The verified ``tlog.training.v2`` rows, re-materialised and checked against their use.

    The use's predicate must be :func:`training_v2_predicate` of the fresh ``meta.json``'s
    amendment SHA-256, every fresh manifest row must be a pool row, and the rows the predicate
    selects must have exactly the recorded count and hash.
    """
    registry = exposure.load_registry() if registry is None else registry
    use = training_v2_use(registry)
    tlog_pool.require_overlay_at(use.overlay_commit, repo)
    meta_path = Path(fresh_dir) / "meta.json"
    if not meta_path.is_file():
        raise ValueError(f"{meta_path} is absent: the real carve has not run, so "
                         f"{exposure.TLOG_TRAINING_V2} cannot be re-materialised")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected = training_v2_predicate(meta["amendment_sha256"])
    if dict(use.predicate) != expected:
        raise ValueError(f"{exposure.TLOG_TRAINING_V2}: the recorded predicate is "
                         f"{use.predicate}, not {expected}")
    if pool_rows is None:
        pool_rows = tlog_pool.load_training_rows()
    pool = tlog_pool.training_rows(pool_rows)
    pool_keys = {tlog_pool.row_key(row) for row in pool}
    fresh = [row for role in FRESH_ROLES for row in _manifest_rows(fresh_dir, role)]
    foreign = sorted(tlog_pool.row_key(row) for row in fresh
                     if tlog_pool.row_key(row) not in pool_keys)
    if foreign:
        raise ValueError(f"{exposure.TLOG_TRAINING_V2}: {len(foreign)} fresh rows are not in "
                         f"the pool, e.g. {foreign[0]}")
    rows = training_v2_rows(pool, fresh)
    if len(rows) != use.count:
        raise ValueError(f"{exposure.TLOG_TRAINING_V2}: the predicate selects {len(rows)} rows, "
                         f"not the recorded count {use.count}")
    if (digest := tlog_pool.rows_digest(rows)) != use.rows_sha256:
        raise ValueError(f"{exposure.TLOG_TRAINING_V2}: rows_sha256 is {digest}, not the "
                         f"recorded {use.rows_sha256}")
    return rows


# --- CLI ----------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    carve_ = commands.add_parser("carve", help="carve the fresh slices from the training pool")
    carve_.add_argument("--amendment", type=Path, required=True,
                        help="the committed, owner-approved amendment document")
    carve_.add_argument("--salt", required=True)
    carve_.add_argument("--bounds", nargs=3, required=True, type=Fraction)
    carve_.add_argument("--out-dir", type=Path, required=True)
    carve_.add_argument("--schedule", type=Path, default=tlog_schedule.SCHEDULE_PATH)
    carve_.add_argument("--consumed", nargs="+", type=Path, default=list(CONSUMED_FILES))
    carve_.add_argument("--walk-length", type=int, default=WALK_CONSUMED_ROWS)
    decode_ = commands.add_parser("decode", help="decode the carved rows on the GPU box")
    decode_.add_argument("--carve-dir", type=Path, required=True)
    decode_.add_argument("--cache-dir", type=Path, required=True)
    decode_.add_argument("--out-dir", type=Path, required=True)
    decode_.add_argument("--scratch", type=Path, default=None)
    decode_.add_argument("--pr", type=int, default=None)
    identify_ = commands.add_parser("identify", help="identify the committed decodes")
    identify_.add_argument("--carve-dir", type=Path, required=True)
    identify_.add_argument("--decodes-dir", type=Path, required=True)
    identify_.add_argument("--out-dir", type=Path, required=True)
    identify_.add_argument("--pr", type=int, default=None)
    manifests_ = commands.add_parser("manifests", help="write the manifests and the uses")
    manifests_.add_argument("--carve-dir", type=Path, required=True)
    manifests_.add_argument("--ident-dir", type=Path, required=True)
    manifests_.add_argument("--fresh-dir", type=Path, default=FRESH_DIR)
    manifests_.add_argument("--exposure-dir", type=Path, default=exposure.EXPOSURE_DIR)
    manifests_.add_argument("--pr", type=int, default=None)
    args = parser.parse_args(argv)
    if args.command == "carve":
        # The gate and the pool are both this checkout's: an approval committed in another
        # repository cannot authorise reading the production pool. The gate runs first, so an
        # unapproved amendment costs no corpus pass.
        require_approved_amendment(args.amendment, repo=ROOT, salt=args.salt)
        require_clean_tree(ROOT)
        result = run_carve(args.out_dir, pool_rows=tlog_pool.load_training_rows(),
                           schedule_path=args.schedule, consumed_files=tuple(args.consumed),
                           salt=args.salt, bounds=tuple(args.bounds),
                           amendment=args.amendment, repo=ROOT,
                           walk_length=args.walk_length)
    elif args.command == "decode":
        require_clean_tree()
        result = decode(carve_dir=args.carve_dir, out_dir=args.out_dir,
                        cache_dir=args.cache_dir, scratch=args.scratch, pull_request=args.pr)
    elif args.command == "identify":
        require_clean_tree()
        result = identify(carve_dir=args.carve_dir, decodes_dir=args.decodes_dir,
                          out_dir=args.out_dir, pull_request=args.pr)
    else:
        require_clean_tree()
        result = manifests(carve_dir=args.carve_dir, ident_dir=args.ident_dir,
                           fresh_dir=args.fresh_dir, exposure_dir=args.exposure_dir,
                           pull_request=args.pr)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
