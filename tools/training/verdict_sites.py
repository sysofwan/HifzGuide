"""The one definition of the clean-tlog verdict site-file format (#348, PR 3a).

A run directory holds ``run.json`` (grade files) and, optionally, ``sites.json`` with one
gzipped JSONL site file per ``SiteKey(kind, model, variant)`` under ``site_files/``. ``#410``
writes the directory through this module; the readout reads it back only once every file's
digest, row shape and type, model identity, fingerprint, decode manifest and freeze binding
holds.

The site files carry the per-site facts the grade files do not: the frozen word sets of
#381/#340/#341/#379, A8's Ship A decodes, the keep-grade tashkeel errors and labels_sukun's
reported ``tau_s`` words. X2's ambiguous words and the sukun slots are computed by the readout
from each model's confirm.1 decode manifest (architect r30).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import re
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path

SCHEMA = "clean-tlog-verdict-sites/1"
SITES_FILE = "sites.json"
SITE_DIR = "site_files"
MODELS = ("base", "h448", "control", "labels_sukun")

KINDS = ("look_words", "takes", "panel", "ship_a", "plants", "flag_tashkeel",
         "tau_s_words")
#: The five per-model kinds that exist for every model.
PER_MODEL_KINDS = ("look_words", "takes", "panel", "ship_a", "plants")
#: The kinds that exist only for these models (they carry the confirm.1 tashkeel cause).
FLAG_TASHKEEL_MODELS = ("h448", "control", "labels_sukun")
#: Kinds that also exist as labels_sukun's reported ``tau_s`` variant files.
VARIANT_KINDS = ("takes", "panel", "tau_s_words")

FIELDS = {
    "look_words": ("key", "word", "surah", "gating", "graded", "flagged", "flagged_balanced",
                   "causes", "margin"),
    "takes": ("site_id", "intent", "stratum", "prescribed", "graded", "flagged",
              "flagged_balanced", "margin", "tashkeel_at_site", "harness_heard_at_site",
              "harness_blind", "committed", "carrier_aligned", "followed_text"),
    "panel": ("site_id", "prescribed", "committed", "carrier_aligned", "harness_heard_at_site",
              "harness_dropped"),
    "ship_a": ("site_id", "committed", "carrier_aligned", "clip_sha256"),
    "plants": ("pair_id", "role", "graded", "flagged", "margin"),
    "flag_tashkeel": ("key", "word", "tashkeel_errors"),
    "tau_s_words": ("key", "word", "surah", "graded", "flagged"),
}

#: The row identity: what must not repeat and the writer's sort key.
IDENTITY = {
    "look_words": ("key", "word"),
    "takes": ("site_id", "intent"),
    "panel": ("site_id",),
    "ship_a": ("site_id",),
    "plants": ("pair_id", "role"),
    "flag_tashkeel": ("key", "word"),
    "tau_s_words": ("key", "word"),
}

#: The freeze decode fingerprint each kind's file is bound to.
DECODE_OF = {
    "look_words": "fresh_look",
    "takes": "deliberate_takes",
    "panel": "fresh_look",
    "plants": "deliberate_takes",
    "flag_tashkeel": "fresh_look",
    "tau_s_words": "fresh_look",
}

#: Ship A's own decode engine (architect r30 §4): confirmed-stream-v2-flush, b = 0, fp32.
SHIP_A_ENGINE = {
    "mode": "confirmed-stream-v2-flush", "weights_dtype": "fp32",
    "policy": "fp32-features-v1", "autocast": True, "device_type": "cuda",
    "batch_size": 16,
}
#: Ship A's producer settings the readout binds from the decode manifest (r30 §4).
SHIP_A_PRODUCER = {"segment_margin_s": 0.5, "block": 0}

#: Frozen inputs whose SHA-256 a base or h448 file must name as its decode manifest.
MANIFEST_INPUTS = {
    ("takes", "base"): "deliberate_decodes_base",
    ("takes", "h448"): "deliberate_decodes_h448",
    ("look_words", "base"): "dial_manifest_base_look",
    ("look_words", "h448"): "dial_manifest_h448_look",
    ("panel", "base"): "dial_manifest_base_look",
    ("panel", "h448"): "dial_manifest_h448_look",
}

#: The decode set a kind's manifest belongs to (one manifest per model and decode set).
MANIFEST_SET = {
    "look_words": "fresh_look", "panel": "fresh_look", "takes": "deliberate_takes",
    "tau_s_words": "confirm_1", "flag_tashkeel": "confirm_1", "ship_a": "ship_a",
    "plants": "plants",
}

_SHA256 = re.compile(r"[0-9a-f]{64}")
_HARAKAS = frozenset(("fatha", "damma", "kasra"))
_MARKS = _HARAKAS | frozenset(("sukun",))
_HARAKA_OR_NONE = _MARKS | frozenset((None,))
_HEARD = _MARKS | frozenset(("unclear", None))
_TAKEL_MARK_NAMES = frozenset(("fatha", "damma", "kasra", "sukun"))
_INTENTS = frozenset(("correct", "drop"))
_STRATA = frozenset(("mid_word", "final_wasl"))
_ROLES = frozenset(("plant", "decoy"))
_SHIP_STATES = frozenset(("held", "not_held", "unclear"))

SiteKey = namedtuple("SiteKey", ("kind", "model", "variant"))
SiteFile = namedtuple(
    "SiteFile", ("rows", "decode_manifest", "fingerprint", "take_margins"),
    defaults=(None,),
)


@dataclass(frozen=True)
class Sites:
    """The validated site rows of one run, keyed by ``SiteKey``."""

    _rows: dict
    _manifests: dict
    _take_margins: dict | None = None
    _confirm_1_manifests: dict | None = None
    _frame_list: dict | None = None
    _identities: dict | None = None

    def keys(self) -> list:
        return list(self._rows)

    def rows(self, key) -> list[dict]:
        key = key if isinstance(key, SiteKey) else SiteKey(*key)
        return list(self._rows[key])

    def decode_manifest(self, key) -> dict:
        key = key if isinstance(key, SiteKey) else SiteKey(*key)
        return dict(self._manifests[key])

    def take_margins(self, key):
        key = key if isinstance(key, SiteKey) else SiteKey(*key)
        if self._take_margins is None:
            return None
        return self._take_margins.get(key)

    def confirm_1_manifests(self) -> dict:
        return self._confirm_1_manifests

    def frame_list(self) -> dict:
        return self._frame_list

    def identities(self) -> dict | None:
        return self._identities


def _as_key(key) -> SiteKey:
    return key if isinstance(key, SiteKey) else SiteKey(*key)


def _key_order(key: SiteKey) -> tuple:
    return (key.kind, key.model, key.variant)


def _expected_keys(record: dict) -> set[SiteKey]:
    keys = {SiteKey(kind, model, "") for kind in PER_MODEL_KINDS for model in MODELS}
    keys |= {SiteKey("flag_tashkeel", model, "") for model in FLAG_TASHKEEL_MODELS}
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


def _is_bool(value) -> bool:
    return type(value) is bool


def _is_int(value) -> bool:
    return type(value) is int


def _is_str(value) -> bool:
    return type(value) is str


def _is_margin(value) -> bool:
    return (type(value) in (int, float)) and math.isfinite(value)


def _is_causes(value) -> bool:
    return type(value) is list and all(type(item) is str for item in value)


def _is_enum(vocab):
    return lambda value: type(value) is str and value in vocab


def _nullable(inner):
    return lambda value: value is None or inner(value)


def _is_tashkeel_mark(value) -> bool:
    if value is None:
        return True
    if type(value) is not str:
        return False
    if value in _TAKEL_MARK_NAMES:
        return True
    return len(value) == 1 and not value.isascii()


def _is_tashkeel_errors(value) -> bool:
    if type(value) is not list:
        return False
    for error in value:
        if type(error) is not list or len(error) != 3:
            return False
        expected, heard, group = error
        if not _is_tashkeel_mark(expected) or not _is_tashkeel_mark(heard):
            return False
        if not _is_int(group) or group < 0:
            return False
    return True


def _is_ship_committed(value) -> bool:
    if value is None:
        return True
    if type(value) is not str:
        return False
    return value in _SHIP_STATES or len(value) == 1


def _is_sha(value) -> bool:
    return type(value) is str and _SHA256.fullmatch(value) is not None


def _is_repo_path(value) -> bool:
    if type(value) is not str or not value or value.startswith("/") or "\\" in value:
        return False
    return all(part not in ("", ".", "..") for part in value.split("/"))


#: R1.6: the field types checked by the writer AND the reader, so no value is coerced.
FIELD_TYPES = {
    "look_words": {
        "key": _is_str, "word": _is_int, "surah": _is_int, "gating": _is_bool,
        "graded": _is_bool, "flagged": _is_bool, "flagged_balanced": _is_bool,
        "causes": _is_causes, "margin": _is_margin,
    },
    "takes": {
        "site_id": _is_str, "intent": _is_enum(_INTENTS), "stratum": _is_enum(_STRATA),
        "prescribed": _is_enum(_HARAKAS), "graded": _is_bool, "flagged": _is_bool,
        "flagged_balanced": _is_bool, "margin": _is_margin, "tashkeel_at_site": _is_bool,
        "harness_heard_at_site": _nullable(_is_enum(_HEARD)),
        "harness_blind": _is_bool, "committed": _nullable(_is_enum(_MARKS)),
        "carrier_aligned": _is_bool, "followed_text": _is_bool,
    },
    "panel": {
        "site_id": _is_str, "prescribed": _nullable(_is_enum(_MARKS)),
        "committed": _nullable(_is_enum(_MARKS)),
        "carrier_aligned": _is_bool,
        "harness_heard_at_site": _nullable(_is_enum(_HEARD)),
        "harness_dropped": _is_bool,
    },
    "ship_a": {
        "site_id": _is_str, "committed": _nullable(_is_ship_committed),
        "carrier_aligned": _is_bool, "clip_sha256": _is_sha,
    },
    "plants": {
        "pair_id": _is_str, "role": _is_enum(_ROLES), "graded": _is_bool,
        "flagged": _is_bool, "margin": _is_margin,
    },
    "flag_tashkeel": {
        "key": _is_str, "word": _is_int, "tashkeel_errors": _is_tashkeel_errors,
    },
    "tau_s_words": {
        "key": _is_str, "word": _is_int, "surah": _is_int, "graded": _is_bool,
        "flagged": _is_bool,
    },
}


def _check_row(kind: str, row) -> None:
    if not isinstance(row, dict) or set(row) != set(FIELDS[kind]):
        raise ValueError(
            f"site row in {kind} must have exactly the fields {FIELDS[kind]}, no more and no less"
        )
    for field in FIELDS[kind]:
        value = row[field]
        ok = FIELD_TYPES[kind][field](value)
        if not ok:
            raise ValueError(
                f"site row in {kind} field {field} has invalid value {value!r}"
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


def _check_manifest_ref(value, name: str) -> None:
    """A ``{path, sha256}`` reference: repo-relative path and 64 lowercase hex digits."""
    if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
        raise ValueError(f"{name} must be an object with exactly path and sha256")
    if not _is_repo_path(value["path"]):
        raise ValueError(f"{name} path {value['path']!r} is not a repo-relative path")
    if not _is_sha(value["sha256"]):
        raise ValueError(
            f"{name} sha256 {value['sha256']!r} is not 64 lowercase hex digits"
        )


def _check_header_shape(header: dict) -> None:
    if not isinstance(header, dict) or header.get("schema") != SCHEMA:
        raise ValueError(
            f"site header schema {header.get('schema') if isinstance(header, dict) else None!r} "
            f"is not {SCHEMA!r}"
        )
    manifests = header.get("confirm_1_manifests")
    if not isinstance(manifests, dict) or set(manifests) != set(MODELS):
        raise ValueError(
            f"site header confirm_1_manifests must name exactly {MODELS}"
        )
    for model in MODELS:
        _check_manifest_ref(manifests[model], f"site header confirm_1_manifests[{model}]")
    if "frame_list" not in header:
        raise ValueError("site header frame_list is missing")
    _check_manifest_ref(header["frame_list"], "site header frame_list")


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
    _check_header_shape(header)
    ordered = []
    for raw_key, entry in files.items():
        key = _as_key(raw_key)
        if key.kind not in FIELDS:
            raise ValueError(f"site file {tuple(key)} names unknown kind {key.kind!r}")
        _check_manifest_ref(entry.decode_manifest,
                            f"site file {tuple(key)} decode_manifest")
        if key.kind == "takes":
            _check_manifest_ref(entry.take_margins, f"site file {tuple(key)} take_margins")
        elif entry.take_margins is not None:
            raise ValueError(
                f"site file {tuple(key)} take_margins is only for takes files"
            )
        if not isinstance(entry.fingerprint, dict):
            raise ValueError(f"site file {tuple(key)} fingerprint is not an object")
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
            "decode_manifest": entry.decode_manifest,
            "fingerprint": entry.fingerprint,
            "take_margins": entry.take_margins,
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
    _check_header_shape(header)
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


def _expected_fingerprint(record: dict, key: SiteKey) -> dict:
    if key.kind == "ship_a":
        return dict(SHIP_A_ENGINE)
    base = dict(record["decode"][DECODE_OF[key.kind]])
    if key.model == "labels_sukun":
        tau_s = (
            _variant_tau_s(key.variant) if key.variant else record["tau_s"]["value"]
        )
        base.update(tau_s=tau_s, reported_tau_s=list(record["tau_s"]["reported"]))
    return base


def _bind_files(files: dict[SiteKey, SiteFile], record: dict) -> None:
    for key in sorted(files, key=_key_order):
        entry = files[key]
        _check_manifest_ref(entry.decode_manifest,
                            f"site file {tuple(key)} decode_manifest")
        manifest_input = MANIFEST_INPUTS.get((key.kind, key.model))
        if manifest_input is not None:
            frozen = record["inputs"][manifest_input]
            expected = {"path": frozen["path"], "sha256": frozen["sha256"]}
            if entry.decode_manifest != expected:
                raise ValueError(
                    f"site file {tuple(key)} decode_manifest {entry.decode_manifest!r} "
                    f"is not the frozen {manifest_input}"
                )
        if key.kind == "takes":
            _check_manifest_ref(entry.take_margins, f"site file {tuple(key)} take_margins")
        elif entry.take_margins is not None:
            raise ValueError(
                f"site file {tuple(key)} take_margins is only for takes files"
            )
        fingerprint = entry.fingerprint
        if not isinstance(fingerprint, dict):
            raise ValueError(f"site file {tuple(key)} fingerprint is not an object")
        expected = _expected_fingerprint(record, key)
        if key.kind == "ship_a":
            if fingerprint != SHIP_A_ENGINE:
                raise ValueError(
                    f"site file {tuple(key)} fingerprint is not Ship A's engine"
                )
            continue
        if key.model == "labels_sukun":
            if fingerprint.get("tau_s") != expected["tau_s"]:
                raise ValueError(
                    f"site file {tuple(key)} tau_s {fingerprint.get('tau_s')!r} is not the "
                    f"freeze's {expected['tau_s']!r}"
                )
            if fingerprint.get("reported_tau_s") != expected["reported_tau_s"]:
                raise ValueError(
                    f"site file {tuple(key)} reported_tau_s "
                    f"{fingerprint.get('reported_tau_s')!r} does not bind to the freeze record"
                )
            rest = {
                name: value for name, value in fingerprint.items()
                if name not in ("tau_s", "reported_tau_s")
            }
            if rest != record["decode"]["fresh_look"]:
                raise ValueError(
                    f"site file {tuple(key)} fingerprint does not match the freeze record"
                )
        else:
            if "tau_s" in fingerprint or "reported_tau_s" in fingerprint:
                raise ValueError(
                    f"site file {tuple(key)} carries tau_s, which only labels_sukun has"
                )
            if fingerprint != expected:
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
        files[key] = SiteFile(
            rows, entry.get("decode_manifest"), entry.get("fingerprint"),
            entry.get("take_margins"),
        )
    _bind_files(files, record)
    return Sites(
        {key: tuple(entry.rows) for key, entry in files.items()},
        {key: entry.decode_manifest for key, entry in files.items()},
        {key: entry.take_margins for key, entry in files.items()},
        dict(manifest["confirm_1_manifests"]),
        dict(manifest["frame_list"]),
        {model: manifest["models"][model]["identity"] for model in MODELS},
    )
