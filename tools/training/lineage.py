"""Which models and data a training or labelling run may descend from (#334, ADR-0014).

The clean tlog fine-tune (PRD #333, ``docs/adr/0014-clean-lineage.md``) may descend only from
the Muaalem base, ``w2v-bert-2.0`` and ``h448``. C95, r2 and r3 and everything built on them
are excluded, as are the excluded model's outputs and any label the Muraja app graded with
model assets from v1.0.8 on.

Two layers enforce it:

* :func:`require_clean` is the runtime guard the entry points call before they write anything.
  It walks a manifest and refuses any value that is a forbidden SHA-256, contains a forbidden
  path fragment, carries one of the excluded runs' short aliases (:data:`FORBIDDEN_ALIASES`, on
  a token boundary), or names one of ADR-0013's excluded sources
  (:data:`EXCLUDED_SOURCE_NAMES`), and it refuses Muraja device data whose
  ``model_asset_version`` is missing, unreadable or 1.0.8 or later (fail closed).
* :func:`scan_text` is the static guard's scanner
  (``training/test_lineage_guard.py``): it reports one ``<label>:<line>: <reason>`` per line
  of a committed ``provenance*.json`` or ``run_config.json`` that names excluded lineage.

:func:`write_provenance` writes the run's record beside its outputs — ``provenance.json``, or a
suffixed name when several runs share a directory: the parents it continues (with digests of
their bytes), the data slices it reads and the label files it pooled (with their digests). The
part directory's producer records are read by :func:`read_identities`, which refuses a model
whose record is missing or does not name the weights that decoded, rather than write a manifest
with no parent for it. Sorted keys, no timestamps, atomic write, so a rerun writes identical
bytes.

Legacy records are out of scope. ``models.json`` and ``meta*.json`` are evaluation identities
that name C95, r2 and r3 on purpose, and the committed measurement history is history; only
the files this scheme writes are guarded. ADR-0014 says why.

The guard is a denylist, not a proof of descent: a parent no ADR-0014 list names is admitted,
so a new parent set is an owner decision recorded in that ADR.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from tadabur.tlog_index import repo_relative, sha256_file, write_json
from test_no_quran_lab_material import TERMS as BANNED_NAMES
from training.distill_student import TEACHER_MODEL_ID

#: Written into a run's output directory, beside its meta and checkpoint. A directory that
#: holds more than one run's files (``decodes/`` holds phase B's and phase C's) uses a suffixed
#: name per run, the same way the metas do; :func:`write_provenance` takes it as ``filename``.
FILENAME = "provenance.json"

#: Every checkpoint or release file that descends from C95, r2 or r3, by SHA-256, named as it
#: is refused. A renamed copy is still that checkpoint, so the digest is the identity that
#: matters; ADR-0014 carries the same list and the lineage each one descends from.
FORBIDDEN_SHA256 = {
    # C95, #94's ``aug94_candidate_v2``: h448's child, shipped as v1.0.6.
    "8490b63d0664827d5a2e2e3121eb4af7b22069273db39268c7638cc7d8839cd6":
        "C95 (aug94_candidate_v2, v1.0.6)",
    # #228's r2 candidate and its live shadow: C95's child, warm-started from C95.
    "893523710186cb16854dd62a258331644e2284abbee8b2cb54e8ab9d32dbea58":
        "r2_candidate_ema",
    # r3 (#252), shipped as ``hifzguide-muaalem-mini-v2``: warm-started from r2.
    "1193e2117b56381ccc078a5b5e21d61d0ad0903565dcca0cb110b39ce24ed4a9":
        "r3 (consonant3_candidate, mini-v2)",
    # #178's candidate: warm-started from C95.
    "057678950541569739d3bb40bed8e8bcf490d97096ea814d14df97627dc214a2":
        "consonant1_candidate (#178)",
    # #223's r2 control: warm-started from #178, so on C95's line too.
    "da5fb5bf02c7b078efbfb781855c44f171bc24a2d709cd71eefc7d2443c20473":
        "consonant2_control (#223)",
    # v1.0.7's release archive and the mini-v2 weights it exported: both from r3.
    "f8dc3311fe4506c505b22c4a205d30fdcf8c3b7a45b9cd1ae9008d1f7b12c439":
        "v1.0.7 models.zip",
    "7b760511334e53ca115a2dd466e57a9241c4e3c7a30498916b721d0f6d650d89":
        "hifzguide-muaalem-mini-v2 safetensors",
}

#: The excluded runs as the committed scripts and run configs name their directories. Word-like
#: on purpose: a bare hex fragment would match an unrelated digest by chance.
FORBIDDEN_PATH_FRAGMENTS = (
    "aug94_candidate_v2",
    "consonant1_candidate",
    "consonant2_candidate",
    "consonant2_control",
    "consonant3_candidate",
    "r2_candidate_ema",
    "r2_candidate_live",
    "r3_candidate_ema",
    "hifzguide-muaalem-mini-v2",
)

#: Short aliases the committed decodes and records use for an excluded run, matched between
#: token boundaries: three characters occur by chance inside unrelated names and digests, but a
#: token of their own is the alias and nothing else.
FORBIDDEN_ALIASES = (
    # C95 (#94), which round 1's and round 2's decodes call by this alias
    "c95",
    # #178's candidate and #223's control, the arms round 1 and round 2 decoded
    "candidate_ema",
    "control_ema",
)

#: ADR-0013's banned names — the excluded model's outputs and the benchmarks built from them.
#: Imported from that ADR's guard instead of spelled here, because a tracked file outside its
#: allowlist may not write them; a run that reads such a source is as excluded as one that
#: descends from it, and only the runtime guard can refuse an untracked local copy.
EXCLUDED_SOURCE_NAMES = tuple(name.decode("utf-8") for name in BANNED_NAMES)

#: A manifest's ``source`` for Muraja app exports; its labels carry the assets that graded them.
DEVICE_SOURCE = "device"

#: The first app asset version whose model is the excluded one; everything from here on is
#: graded by it, so its labels are not training data (ADR-0013, ADR-0014).
FIRST_EXCLUDED_ASSET_VERSION = (1, 0, 8)


def base_parent(revision: str = "") -> dict:
    """The allowed KL teacher: the Muaalem base, at ``revision`` when the run pins one."""
    parent = {"name": "muaalem-base", "path": TEACHER_MODEL_ID}
    if revision:
        parent["hub_revision"] = revision
    return parent


def read_identities(parts_dir: Path, models: Iterable[str], *,
                    key_prefix: str) -> dict[str, dict]:
    """Each model's ``<model>.identity.json`` beside the parts, keyed ``<key_prefix>/<model>``.

    This is the one reader of a part directory's producer records, and a missing one is a
    ``ValueError``: a merge that cannot say which weights decoded the parts cannot certify
    them, and a manifest with no parents would look clean while the label files are not.
    :func:`_required_identity` refuses a present but incomplete record for the same reason.
    """
    directory = Path(parts_dir)
    identities = {}
    for model in models:
        path = directory / f"{model}.identity.json"
        if not path.exists():
            raise ValueError(f"no identity record for {model} in {directory}: the parts do "
                             f"not say which weights decoded them")
        identities[f"{key_prefix}/{model}"] = _required_identity(path)
    return identities


def _required_identity(path: Path) -> dict:
    """The producer record at ``path``, refused unless it names the weights that decoded.

    ``training.truth_baseline.model_identity`` writes ``model_ref`` with either the
    checkpoint's SHA-256 or the hub revision it resolved to. A record carrying neither, or no
    ``model_ref``, cannot say which weights produced the labels; the model's friendly alias in
    the file name is not evidence, and a manifest built on it would certify the alias.
    """
    record = json.loads(path.read_text(encoding="utf-8"))
    identity = record.get("identity") if isinstance(record, Mapping) else None
    if not isinstance(identity, Mapping):
        raise ValueError(f"{path}: no identity block, so it does not say which weights decoded")
    if not str(identity.get("model_ref") or "").strip():
        raise ValueError(f"{path}: the identity names no model_ref")
    if not any(str(identity.get(field) or "").strip()
               for field in ("checkpoint_sha256", "hub_revision")):
        raise ValueError(f"{path}: the identity records neither a checkpoint sha256 nor a hub "
                         f"revision, so it does not say which weights decoded")
    return dict(record)


def identity_parents(identities: Mapping[str, Mapping]) -> list[dict]:
    """Each decoder's recorded identity as a manifest parent, in ``identities`` order.

    ``identities`` is a part directory's checked ``<model>.identity.json`` records, keyed as the
    run's meta keys them (``tlog.look/<model>``); the record's ``identity`` block names the
    weights that actually decoded, which is what the lineage guard needs.
    """
    return [_identity_parent(record) for record in identities.values()]


def _identity_parent(record: Mapping) -> dict:
    """A parent from one checked identity record: its ref, its checkpoint digest and revision."""
    identity = record["identity"]
    parent = {"name": str(identity["model_ref"])}
    for field, key in (("path", "model_ref"), ("sha256", "checkpoint_sha256"),
                       ("hub_revision", "hub_revision")):
        if identity.get(key):
            parent[field] = str(identity[key])
    return parent


def require_clean(manifest: Mapping) -> None:
    """Refuse a manifest that names excluded lineage: ``SystemExit`` naming every hit.

    Walks every value, so the hit is found whichever field carries it. A manifest whose
    ``source`` is :data:`DEVICE_SOURCE` must also name a readable ``model_asset_version``
    before :data:`FIRST_EXCLUDED_ASSET_VERSION`; a missing or unparsable one is refused
    rather than assumed old, because the labels it pools cannot then be certified.
    """
    problems = forbidden_hits(manifest) + _device_problems(manifest)
    if problems:
        raise SystemExit(
            "refusing provenance that descends from excluded lineage "
            "(docs/adr/0014-clean-lineage.md):\n"
            + "\n".join(f"  {problem}" for problem in dict.fromkeys(problems))
        )


def forbidden_hits(manifest: Mapping) -> list[str]:
    """Every value in ``manifest`` that names excluded lineage, as ``<where>: <reason>``."""
    hits: list[str] = []
    for where, value in _strings(manifest):
        for reason in _violations(value):
            hit = f"{where}: {reason}" if where else reason
            if hit not in hits:
                hits.append(hit)
    return hits


def scan_text(label: str, text: str) -> list[str]:
    """One ``<label>:<line>: <reason>`` per line of ``text`` that names excluded lineage."""
    return [f"{label}:{number}: {reason}"
            for number, line in enumerate(text.splitlines(), 1)
            for reason in _violations(line)]


def write_provenance(
    out_dir: Path,
    *,
    kind: str,
    parents: Iterable[Mapping] = (),
    data_slices: Iterable[Any] = (),
    label_files: Iterable[Path] = (),
    source: str = "",
    model_asset_version: str | None = None,
    filename: str = FILENAME,
    repo: Path | None = None,
) -> Path:
    """Write ``<out_dir>/<filename>`` for a run of ``kind``; returns its path.

    ``parents`` are the checkpoints and hub models the run continues — a mapping with any of
    ``name``, ``path``, ``sha256``, ``hub_revision`` — ``data_slices`` what it reads, and
    ``label_files`` the files it pooled, whose digests are computed here. ``filename`` names
    the run's record when several runs share an output directory. ``repo`` records each label
    file's repository-relative path instead of its absolute one, so a committed manifest is
    reproducible on another machine; the digest still reads the file named.

    The manifest is checked by :func:`require_clean` before the directory is created, so a
    refused run leaves no manifest behind, and written atomically (temp + rename, the tlog
    writers' ``write_json``) so a kill mid-write cannot leave a truncated one that the static
    scan would read as clean.
    """
    manifest = {
        "kind": kind,
        "source": source,
        "parents": [dict(parent) for parent in parents],
        "data_slices": list(data_slices),
        "label_files": [{"path": str(path) if repo is None else repo_relative(path, repo),
                         "sha256": sha256_file(path)}
                        for path in sorted(Path(path) for path in label_files)],
    }
    if model_asset_version is not None:
        manifest["model_asset_version"] = model_asset_version
    require_clean(manifest)
    path = Path(out_dir) / filename
    # sorted keys and no timestamps, so a rerun writes identical bytes and Arabic survives
    write_json(manifest, path)
    return path


def _strings(value: Any, where: str = "") -> Iterator[tuple[str, str]]:
    """Every string in a JSON value with its location, keys included, in document order."""
    if isinstance(value, str):
        yield where, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            key_where = f"{where}.{key}" if where else str(key)
            yield f"{key_where} (key)", str(key)
            yield from _strings(item, key_where)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, item in enumerate(value):
            yield from _strings(item, f"{where}[{index}]")


def _violations(value: str) -> list[str]:
    """Why ``value`` names excluded lineage: a forbidden digest, path, alias or source."""
    lowered = value.lower()
    reasons = [f"forbidden lineage {name}: {value} (sha256 {sha})"
               for sha, name in FORBIDDEN_SHA256.items() if sha in lowered]
    reasons += [f"forbidden lineage path {fragment}: {value}"
                for fragment in FORBIDDEN_PATH_FRAGMENTS if fragment.lower() in lowered]
    reasons += [f"forbidden lineage alias {alias}: {value}" for alias in _aliases(value)]
    reasons += [f"forbidden source {name}: {value}"
                for name in EXCLUDED_SOURCE_NAMES if name in lowered]
    return reasons


def _aliases(value: str) -> list[str]:
    """The forbidden short aliases ``value`` carries as a token of their own."""
    return [alias for alias in FORBIDDEN_ALIASES
            if re.search(rf"(?<![0-9a-z]){re.escape(alias)}(?![0-9a-z])", value,
                         re.IGNORECASE)]


def _device_problems(manifest: Mapping) -> list[str]:
    """Why the manifest's device labels cannot be certified: the assets that graded them."""
    if manifest.get("source") != DEVICE_SOURCE:
        return []
    version = manifest.get("model_asset_version")
    parsed = _version(version)
    if parsed is None:
        return [f"device data records model_asset_version {version!r}, not a readable "
                f"version: the assets that graded a label must be named"]
    if parsed >= FIRST_EXCLUDED_ASSET_VERSION:
        return [f"device data was graded by model assets {version}: everything from "
                f"{'.'.join(map(str, FIRST_EXCLUDED_ASSET_VERSION))} on carries the "
                f"excluded model's outputs"]
    return []


def _version(value: object) -> tuple[int, ...] | None:
    """``"1.0.5"`` -> ``(1, 0, 5)``; ``None`` for anything that is not dotted integers."""
    if not isinstance(value, str):
        return None
    parts = value.strip().split(".")
    if not all(part.isdigit() for part in parts):
        return None
    return tuple(int(part) for part in parts)
