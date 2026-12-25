"""The one definition of the clean-tlog verdict site-file format (#348, PR 3a).

A run directory holds ``run.json`` (grade files) and, optionally, ``sites.json`` with one
gzipped JSONL site file per ``SiteKey(kind, model, variant)`` under ``site_files/``. ``#410``
writes the directory through this module; the readout reads it back only once every file's
digest, row shape, model identity, fingerprint, decode manifest and freeze binding holds.

The site files carry the per-site facts the grade files do not: the frozen word sets of
#381/#340/#341/#379, the X2 references, A8's Ship A decodes and labels_sukun's reported
``tau_s`` decodes.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path

SCHEMA = "clean-tlog-verdict-sites/1"
SITES_FILE = "sites.json"
SITE_DIR = "site_files"
MODELS = ("base", "h448", "control", "labels_sukun")

KINDS = ("look_words", "takes", "panel", "sukun_slots", "x2", "ship_a", "plants",
         "tau_s_words")
#: The seven per-model kinds that exist for every model; ``tau_s_words`` only as variants.
PER_MODEL_KINDS = KINDS[:-1]
#: Kinds that also exist as labels_sukun's reported ``tau_s`` variant files.
VARIANT_KINDS = ("takes", "panel", "sukun_slots", "tau_s_words")

FIELDS = {
    "look_words": ("key", "word", "surah", "gating", "graded", "flagged", "flagged_balanced",
                   "causes", "margin"),
    "takes": ("site_id", "intent", "stratum", "prescribed", "graded", "flagged",
              "flagged_balanced", "margin", "tashkeel_at_site", "harness_heard_at_site",
              "harness_blind", "committed", "carrier_aligned", "followed_text"),
    "panel": ("site_id", "prescribed", "committed", "carrier_aligned", "harness_heard_at_site",
              "harness_dropped"),
    "sukun_slots": ("key", "surah", "ayah", "word", "case", "base_graded", "base_aligned",
                    "base_heard", "committed", "carrier_aligned", "seen", "s3_slot"),
    "x2": ("key", "word", "surah", "skeleton", "reached", "correct", "context_prior_correct",
           "priors_sha256"),
    "ship_a": ("site_id", "committed", "carrier_aligned", "clip_sha256"),
    "plants": ("pair_id", "role", "graded", "flagged", "margin"),
    "tau_s_words": ("key", "word", "surah", "graded", "flagged"),
}

#: The row identity: what must not repeat and the writer's sort key.
IDENTITY = {
    "look_words": ("key", "word"),
    "takes": ("site_id", "intent"),
    "panel": ("site_id",),
    "sukun_slots": ("key", "word"),
    "x2": ("key", "word"),
    "ship_a": ("site_id",),
    "plants": ("pair_id", "role"),
    "tau_s_words": ("key", "word"),
}

#: The freeze decode fingerprint each kind's file is bound to.
DECODE_OF = {
    "look_words": "fresh_look",
    "takes": "deliberate_takes",
    "panel": "fresh_look",
    "sukun_slots": "fresh_look",
    "x2": "fresh_look",
    "tau_s_words": "fresh_look",
}

#: Frozen inputs whose SHA-256 a base or h448 file must name as its decode manifest.
MANIFEST_INPUTS = {
    ("takes", "base"): "deliberate_decodes_base",
    ("takes", "h448"): "deliberate_decodes_h448",
    ("look_words", "base"): "dial_manifest_base_look",
    ("look_words", "h448"): "dial_manifest_h448_look",
}

SiteKey = namedtuple("SiteKey", ("kind", "model", "variant"))
SiteFile = namedtuple("SiteFile", ("rows", "decode_manifest_sha256", "fingerprint"))


@dataclass(frozen=True)
class Sites:
    """The validated site rows of one run, keyed by ``SiteKey``."""

    _rows: dict
    _manifests: dict

    def rows(self, key) -> list[dict]:
        key = key if isinstance(key, SiteKey) else SiteKey(*key)
        return list(self._rows[key])

    def decode_manifest_sha256(self, key) -> str:
        key = key if isinstance(key, SiteKey) else SiteKey(*key)
        return self._manifests[key]


def _as_key(key) -> SiteKey:
    return key if isinstance(key, SiteKey) else SiteKey(*key)


def _key_order(key: SiteKey) -> tuple:
    return (key.kind, key.model, key.variant)


def _expected_keys(record: dict) -> set[SiteKey]:
    keys = {SiteKey(kind, model, "") for kind in PER_MODEL_KINDS for model in MODELS}
    keys |= {
        SiteKey(kind, "labels_sukun", f"tau_s={value}")
        for kind in VARIANT_KINDS
        for value in record["tau_s"]["reported"]
    }
    return keys


def _variant_tau_s(variant: str) -> float:
    if not variant.startswith("tau_s="):
        raise ValueError(f"site file variant {variant!r} is not a tau_s variant")
    try:
        return float(variant.split("=", 1)[1])
    except ValueError as error:
        raise ValueError(f"site file variant {variant!r} has no numeric tau_s") from error


def _row_identity(kind: str, row: dict) -> tuple:
    return tuple(row[field] for field in IDENTITY[kind])


def _check_row(kind: str, row) -> None:
    if not isinstance(row, dict) or set(row) != set(FIELDS[kind]):
        raise ValueError(
            f"site row in {kind} must have exactly the fields {FIELDS[kind]}, no more and no less"
        )
    if "margin" in row:
        margin = row["margin"]
        if (isinstance(margin, bool) or not isinstance(margin, (int, float))
                or not math.isfinite(margin)):
            raise ValueError(
                f"site row in {kind} has margin {margin!r}, not a finite number"
            )


def _check_rows(kind: str, rows) -> list[dict]:
    copies = [dict(row) for row in rows]
    for row in copies:
        _check_row(kind, row)
    seen: set = set()
    for row in copies:
        identity = _row_identity(kind, row)
        if identity in seen:
            raise ValueError(f"duplicate site row {identity} in {kind}")
        seen.add(identity)
    copies.sort(key=lambda row: _row_identity(kind, row))
    return copies


def _refuse_json_constant(token: str):
    raise ValueError(f"nonstandard JSON number {token!r}")


def _write_jsonl_gz(path: Path, rows: list[dict]) -> bytes:
    body = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        for row in rows
    )
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0, compresslevel=9) as out:
        out.write(body.encode("utf-8"))
    payload = buffer.getvalue()
    path.write_bytes(payload)
    return payload


def write_sites(run_dir, *, header: dict, files: dict) -> Path:
    """Write ``sites.json`` and the site files: deterministic bytes, strict JSON."""
    if not isinstance(header, dict) or header.get("schema") != SCHEMA:
        raise ValueError(
            f"site header schema {header.get('schema') if isinstance(header, dict) else None!r} "
            f"is not {SCHEMA!r}"
        )
    ordered = []
    for raw_key, entry in files.items():
        key = _as_key(raw_key)
        if key.kind not in FIELDS:
            raise ValueError(f"site file {tuple(key)} names unknown kind {key.kind!r}")
        ordered.append((key, _check_rows(key.kind, entry.rows), entry))
    ordered.sort(key=lambda item: _key_order(item[0]))

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for key, rows, entry in ordered:
        name = f"{key.kind}.{key.model}.{key.variant or 'main'}.jsonl.gz"
        relative = Path(SITE_DIR) / name
        target = run_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = _write_jsonl_gz(target, rows)
        entries.append({
            "kind": key.kind, "model": key.model, "variant": key.variant,
            "path": relative.as_posix(),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "decode_manifest_sha256": entry.decode_manifest_sha256,
            "fingerprint": entry.fingerprint,
        })

    manifest = dict(header)
    manifest["files"] = entries
    (run_dir / SITES_FILE).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return run_dir


def _check_header(header: dict, record: dict, record_sha256: str) -> None:
    if header.get("schema") != SCHEMA:
        raise ValueError(
            f"site header schema {header.get('schema')!r} is not {SCHEMA!r}"
        )
    if header.get("freeze_record_sha256") != record_sha256:
        raise ValueError(
            f"site header freeze_record_sha256 {header.get('freeze_record_sha256')!r} "
            f"does not bind to the freeze record {record_sha256!r}"
        )
    models = header.get("models")
    if not isinstance(models, dict) or set(models) != set(MODELS):
        raise ValueError(f"site header models must be exactly {MODELS}")
    for model in MODELS:
        section = models[model]
        if not isinstance(section, dict) or not isinstance(section.get("identity"), dict):
            raise ValueError(f"model {model} identity is missing from the site header")
        identity = section["identity"]
        if model == "base":
            if identity.get("revision") != record["pins"]["base_model"]["revision"]:
                raise ValueError("model base identity does not bind to the freeze record")
        elif model == "h448":
            if identity.get("sha256") != record["pins"]["h448_sha256"]:
                raise ValueError("model h448 identity does not bind to the freeze record")
        else:
            keeper = record["keepers"][model]["sha256"]
            if (identity.get("sha256") != keeper or identity.get("weights") != "ema"
                    or identity.get("arm") != model):
                raise ValueError(
                    f"model {model} identity is not the freeze's EMA keeper for arm {model}"
                )


def _bind_files(files: dict[SiteKey, SiteFile], record: dict) -> None:
    for key in sorted(files, key=_key_order):
        entry = files[key]
        manifest_input = MANIFEST_INPUTS.get((key.kind, key.model))
        if manifest_input is not None:
            expected = record["inputs"][manifest_input]["sha256"]
            if entry.decode_manifest_sha256 != expected:
                raise ValueError(
                    f"site file {tuple(key)} decode_manifest_sha256 "
                    f"{entry.decode_manifest_sha256!r} is not the frozen {manifest_input} "
                    f"{expected!r}"
                )
        fingerprint = entry.fingerprint
        if not isinstance(fingerprint, dict):
            raise ValueError(f"site file {tuple(key)} fingerprint is not an object")
        decode_name = DECODE_OF.get(key.kind)
        if decode_name is None:
            continue
        decode = record["decode"][decode_name]
        if key.model == "labels_sukun":
            expected_tau = (
                _variant_tau_s(key.variant) if key.variant else record["tau_s"]["value"]
            )
            if "tau_s" not in fingerprint or fingerprint["tau_s"] != expected_tau:
                raise ValueError(
                    f"site file {tuple(key)} tau_s {fingerprint.get('tau_s')!r} is not the "
                    f"freeze's {expected_tau!r}"
                )
            if fingerprint.get("reported_tau_s") != list(record["tau_s"]["reported"]):
                raise ValueError(
                    f"site file {tuple(key)} reported_tau_s "
                    f"{fingerprint.get('reported_tau_s')!r} does not bind to the freeze record"
                )
            base = {
                name: value for name, value in fingerprint.items()
                if name not in ("tau_s", "reported_tau_s")
            }
            if base != decode:
                raise ValueError(
                    f"site file {tuple(key)} fingerprint does not match the freeze record"
                )
        else:
            if "tau_s" in fingerprint or "reported_tau_s" in fingerprint:
                raise ValueError(
                    f"site file {tuple(key)} carries tau_s, which only labels_sukun has"
                )
            if fingerprint != decode:
                raise ValueError(
                    f"site file {tuple(key)} fingerprint does not match the freeze record"
                )


def _read_rows(target: Path, payload: bytes, key: SiteKey) -> list[dict]:
    rows = []
    try:
        with gzip.open(target, "rt", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rows.append(json.loads(line, parse_constant=_refuse_json_constant))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"site file {tuple(key)} cannot be read: {error}") from error
    for row in rows:
        _check_row(key.kind, row)
    seen: set = set()
    checked = []
    for row in rows:
        identity = _row_identity(key.kind, row)
        if identity in seen:
            raise ValueError(f"duplicate site row {identity} in {tuple(key)}")
        seen.add(identity)
        checked.append(row)
    checked.sort(key=lambda row: _row_identity(key.kind, row))
    return checked


def read_sites(run_dir, record: dict, record_sha256: str) -> Sites:
    """Read and validate a site run against the committed freeze record."""
    run_dir = Path(run_dir)
    path = run_dir / SITES_FILE
    if not path.is_file():
        raise ValueError(f"missing site manifest {SITES_FILE} at {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"),
                              parse_constant=_refuse_json_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"site manifest {path} cannot be read: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"site manifest {path} is not a JSON object")
    _check_header(manifest, record, record_sha256)

    entries = manifest.get("files")
    if not isinstance(entries, list):
        raise ValueError("site manifest files must be a list")
    by_key: dict[SiteKey, dict] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("site manifest file entry is not an object")
        try:
            key = SiteKey(entry["kind"], entry["model"], entry["variant"])
        except KeyError as error:
            raise ValueError(
                f"site manifest file entry is missing {error.args[0]}"
            ) from error
        if key in by_key:
            raise ValueError(f"duplicate site file entry {tuple(key)}")
        by_key[key] = entry

    expected = _expected_keys(record)
    extra = sorted(set(by_key) - expected, key=_key_order)
    if extra:
        raise ValueError(
            f"site file {tuple(extra[0])} is not a site file this run holds"
        )
    missing = sorted(expected - set(by_key), key=_key_order)
    if missing:
        names = ", ".join(str(tuple(key)) for key in missing)
        raise ValueError(f"missing site file(s): {names}")

    files: dict[SiteKey, SiteFile] = {}
    for key in sorted(expected, key=_key_order):
        entry = by_key[key]
        relative = entry.get("path")
        if not isinstance(relative, str):
            raise ValueError(f"missing path for site file {tuple(key)}")
        target = run_dir / relative
        if not target.is_file():
            raise ValueError(f"missing site file {tuple(key)} on disk: {relative}")
        payload = target.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != entry.get("sha256"):
            raise ValueError(
                f"site file {tuple(key)} sha256 {digest} does not match the manifest "
                f"{entry.get('sha256')}"
            )
        rows = _read_rows(target, payload, key)
        files[key] = SiteFile(rows, entry.get("decode_manifest_sha256"),
                              entry.get("fingerprint"))
    _bind_files(files, record)
    return Sites(
        {key: tuple(entry.rows) for key, entry in files.items()},
        {key: entry.decode_manifest_sha256 for key, entry in files.items()},
    )
