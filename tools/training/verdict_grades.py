"""The one definition of the clean-tlog verdict grade-file format (#348, PR 2).

A grade run is a directory with ``run.json`` and one deterministic gzipped JSONL file per
``GradeKey(set, model, scoring, flag, stream)``.  ``write_run`` writes it and ``read_run`` reads
it back only once every file, digest, pin, model identity, fingerprint and word universe binds to
the committed freeze record.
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

SCHEMA = "clean-tlog-verdict-grades/1"
ROW_FIELDS = (
    "key", "word", "cluster", "gating", "graded", "flagged", "causes", "pairs", "letters",
    "swaps", "drops", "slots", "drop_slots", "margin",
)
GradeKey = namedtuple("GradeKey", ("set", "model", "scoring", "flag", "stream"))

SETS = ("fresh_confirm_1", "qdat")
MODELS = ("base", "h448", "control", "labels_sukun")
SCORINGS = ("strict", "shipped_default", "lenient")
FLAGS = ("off", "on")
STREAMS = ("checks", "checks_sukun_stripped")
DECODE_SETS = {"fresh_confirm_1": "fresh_look", "qdat": "qdat"}


def _expected_keys() -> frozenset[GradeKey]:
    keys = []
    confirm, qdat = SETS
    for scoring in SCORINGS:
        keys += [GradeKey(confirm, model, scoring, "off", "checks")
                 for model in ("base", "h448", "control")]
        keys.append(GradeKey(confirm, "labels_sukun", scoring, "on", "checks"))
    keys += [GradeKey(confirm, model, "strict", "on", "checks")
             for model in ("control", "h448")]
    keys += [GradeKey(confirm, "labels_sukun", scoring, "off", "checks_sukun_stripped")
             for scoring in ("strict", "shipped_default")]
    keys += [GradeKey(qdat, model, "shipped_default", "off", "checks")
             for model in ("base", "h448", "control")]
    keys.append(GradeKey(qdat, "labels_sukun", "shipped_default", "on", "checks"))
    return frozenset(keys)


EXPECTED_KEYS = _expected_keys()

#: Per-(key, word) fields that describe the item and mushaf word, not a grading. ``slots`` and
#: ``drop_slots`` are deliberately not here: they are filled from the kept grade (and waqf
#: exemptions / ungraded rows are zero), so they may legitimately differ across grade files.
INVARIANT_FIELDS = ("cluster", "gating", "letters")


def _row_fields_error(key: GradeKey) -> ValueError:
    return ValueError(
        f"grade row in {tuple(key)} must have exactly the fields {ROW_FIELDS}, no more and no less"
    )


def _check_row_fields(row, key: GradeKey) -> None:
    if not isinstance(row, dict) or set(row) != set(ROW_FIELDS):
        raise _row_fields_error(key)


def _check_margin(row, key: GradeKey) -> None:
    margin = row["margin"]
    if (isinstance(margin, bool) or not isinstance(margin, (int, float))
            or not math.isfinite(margin)):
        raise ValueError(
            f"grade row in {tuple(key)} for word {row.get('word')!r} has margin {margin!r}, "
            "not the producer's finite number"
        )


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


def write_run(run_dir, *, header: dict, grades: dict) -> Path:
    """Write a grade run: deterministic gz JSONL files and a ``run.json`` with their digests."""
    run_dir = Path(run_dir)
    items = []
    for raw_key in sorted(grades, key=lambda key: tuple(key)):
        key = raw_key if isinstance(raw_key, GradeKey) else GradeKey(*raw_key)
        rows = list(grades[raw_key])
        for row in rows:
            _check_row_fields(row, key)
            _check_margin(row, key)
        items.append((key, rows))

    run_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for key, rows in items:
        relative = Path("files") / (
            f"{key.set}.{key.model}.{key.scoring}.{key.flag}.{key.stream}.jsonl.gz"
        )
        target = run_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(rows, key=lambda row: (row["key"], row["word"]))
        payload = _write_jsonl_gz(target, ordered)
        files.append({
            "set": key.set, "model": key.model, "scoring": key.scoring,
            "flag": key.flag, "stream": key.stream,
            "path": relative.as_posix(),
            "sha256": hashlib.sha256(payload).hexdigest(),
        })

    manifest = dict(header)
    manifest["files"] = files
    (run_dir / "run.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return run_dir


@dataclass(frozen=True)
class Run:
    """The validated grade rows of one run, keyed by ``GradeKey``."""

    _rows: dict[GradeKey, tuple]
    ungradable: tuple = ()

    def rows(self, key) -> list[dict]:
        key = key if isinstance(key, GradeKey) else GradeKey(*key)
        return list(self._rows[key])


def _check_header(header: dict, record: dict, record_sha256: str) -> None:
    if header.get("schema") != SCHEMA:
        raise ValueError(
            f"run header schema {header.get('schema')!r} is not {SCHEMA!r}"
        )
    if header.get("freeze_record_sha256") != record_sha256:
        raise ValueError(
            f"run header freeze_record_sha256 {header.get('freeze_record_sha256')!r} "
            f"does not bind to the freeze record {record_sha256!r}"
        )
    pins = header.get("pins")
    frozen_pins = {
        "muraja_commit": record["pins"]["muraja_commit"],
        "harness_binary_sha256": record["pins"]["harness_binary_sha256"],
        "quran_db_sha256": record["pins"]["quran_db_sha256"],
    }
    if not isinstance(pins, dict) or any(
        pins.get(name) != value for name, value in frozen_pins.items()
    ):
        raise ValueError("run header pins do not bind to the freeze record")

    models = header.get("models")
    if not isinstance(models, dict) or set(models) != set(MODELS):
        raise ValueError(f"run header models must be exactly {MODELS}")

    for model in MODELS:
        section = models[model]
        if not isinstance(section, dict):
            raise ValueError(f"model {model} entry is not an object")
        identity = section.get("identity")
        if not isinstance(identity, dict):
            raise ValueError(f"model {model} identity is missing")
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

        fingerprints = section.get("fingerprints")
        if not isinstance(fingerprints, dict) or set(fingerprints) != set(SETS):
            raise ValueError(f"model {model} fingerprints must cover exactly {SETS}")
        for set_name in SETS:
            fingerprint = fingerprints[set_name]
            if not isinstance(fingerprint, dict):
                raise ValueError(f"model {model} {set_name} fingerprint is not an object")
            decode = record["decode"][DECODE_SETS[set_name]]
            if model == "labels_sukun":
                if (fingerprint.get("tau_s") != record["tau_s"]["value"]
                        or fingerprint.get("reported_tau_s") != record["tau_s"]["reported"]
                        or "tau_s" not in fingerprint
                        or "reported_tau_s" not in fingerprint):
                    raise ValueError(
                        f"model {model} {set_name} tau_s does not bind to the freeze record"
                    )
                base = {name: value for name, value in fingerprint.items()
                        if name not in ("tau_s", "reported_tau_s")}
            else:
                if "tau_s" in fingerprint or "reported_tau_s" in fingerprint:
                    raise ValueError(
                        f"model {model} {set_name} carries tau_s, which only labels_sukun has"
                    )
                base = fingerprint
            if base != decode:
                raise ValueError(
                    f"model {model} {set_name} fingerprint does not match the freeze record"
                )


def _read_header(run_dir: Path) -> dict:
    path = run_dir / "run.json"
    try:
        header = json.loads(path.read_text(encoding="utf-8"),
                            parse_constant=_refuse_json_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"run header {path} cannot be read: {error}") from error
    if not isinstance(header, dict):
        raise ValueError(f"run header {path} is not a JSON object")
    return header


def _read_files(header: dict, run_dir: Path) -> dict[GradeKey, list[dict]]:
    entries = header.get("files")
    if not isinstance(entries, list):
        raise ValueError("run header files must be a list")

    by_key: dict[GradeKey, dict] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("run header file entry is not an object")
        try:
            key = GradeKey(entry["set"], entry["model"], entry["scoring"],
                           entry["flag"], entry["stream"])
        except KeyError as error:
            raise ValueError(f"run header file entry is missing {error.args[0]}") from error
        if key in by_key:
            raise ValueError(f"duplicate file entry {tuple(key)}")
        if key.stream not in STREAMS:
            raise ValueError(f"grade file {tuple(key)} has unknown stream {key.stream!r}")
        if key.stream == "checks_sukun_stripped" and key.model != "labels_sukun":
            raise ValueError(
                f"grade file {tuple(key)} has a stripped stream, which only labels_sukun has"
            )
        if (key.set not in SETS or key.model not in MODELS or key.scoring not in SCORINGS
                or key.flag not in FLAGS):
            raise ValueError(f"grade file {tuple(key)} names an unknown set/model/scoring/flag")
        if key not in EXPECTED_KEYS:
            raise ValueError(f"grade file {tuple(key)} is not a grade file this run holds")
        by_key[key] = entry

    missing = sorted(set(EXPECTED_KEYS) - set(by_key))
    if missing:
        names = ", ".join(str(tuple(key)) for key in missing)
        raise ValueError(f"missing grade file(s): {names}")

    rows_by_key: dict[GradeKey, list[dict]] = {}
    for key, entry in by_key.items():
        relative = entry.get("path")
        if not isinstance(relative, str):
            raise ValueError(f"missing path for grade file {tuple(key)}")
        path = run_dir / relative
        if not path.is_file():
            raise ValueError(f"missing grade file {tuple(key)} on disk: {relative}")
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != entry.get("sha256"):
            raise ValueError(
                f"grade file {tuple(key)} sha256 {digest} does not match the header "
                f"{entry.get('sha256')}"
            )
        rows: list[dict] = []
        seen: set[tuple] = set()
        try:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line, parse_constant=_refuse_json_constant)
                    _check_row_fields(row, key)
                    _check_margin(row, key)
                    identity = (row["key"], row["word"])
                    if identity in seen:
                        raise ValueError(
                            f"duplicate word row {identity} in grade file {tuple(key)}"
                        )
                    seen.add(identity)
                    rows.append(row)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"grade file {tuple(key)} cannot be read: {error}") from error
        rows.sort(key=lambda row: (row["key"], row["word"]))
        rows_by_key[key] = rows

    for set_name in SETS:
        keys_in_set = sorted(
            (key for key in EXPECTED_KEYS if key.set == set_name), key=tuple
        )
        universes = {
            key: frozenset((row["key"], row["word"]) for row in rows_by_key[key])
            for key in keys_in_set
        }
        reference = next(iter(universes.values()))
        for key, universe in universes.items():
            if universe != reference:
                raise ValueError(
                    f"word universe differs between grade files of set {set_name}: "
                    f"{tuple(key)}"
                )
        reference_rows = {
            (row["key"], row["word"]): row for row in rows_by_key[keys_in_set[0]]
        }
        for key in keys_in_set[1:]:
            for row in rows_by_key[key]:
                identity = (row["key"], row["word"])
                expected_row = reference_rows[identity]
                for field in INVARIANT_FIELDS:
                    if row[field] != expected_row[field]:
                        raise ValueError(
                            f"grade files of set {set_name} disagree on {field} "
                            f"for {identity}: {tuple(key)} vs {tuple(keys_in_set[0])}"
                        )
    return rows_by_key


def _check_ungradable(header: dict, record: dict, rows_by_key: dict) -> tuple:
    rule = set(record["ungradable"]["rule"])
    declared = header.get("ungradable")
    if not isinstance(declared, list):
        raise ValueError("run header ungradable must be a list")
    items: list[tuple[str, str, str]] = []
    for item in declared:
        if not isinstance(item, dict):
            raise ValueError("ungradable entry is not an object")
        set_name, key, reason = item.get("set"), item.get("key"), item.get("reason")
        if set_name not in SETS or not isinstance(key, str):
            raise ValueError(f"ungradable entry {item!r} does not name a set and key")
        if reason not in rule:
            raise ValueError(
                f"ungradable reason {reason!r} is not one of the signed rule {sorted(rule)}"
            )
        items.append((set_name, key, reason))
    for set_name, key, _ in items:
        for file_key, rows in rows_by_key.items():
            if file_key.set == set_name and any(row["key"] == key for row in rows):
                raise ValueError(
                    f"ungradable item {key!r} of {set_name} is still graded in "
                    f"grade file {tuple(file_key)}"
                )
    return tuple(items)


def read_run(run_dir, record: dict, record_sha256: str) -> Run:
    """Read and validate a grade run against the committed freeze record."""
    run_dir = Path(run_dir)
    header = _read_header(run_dir)
    _check_header(header, record, record_sha256)
    rows_by_key = _read_files(header, run_dir)
    ungradable = _check_ungradable(header, record, rows_by_key)
    return Run({key: tuple(rows) for key, rows in rows_by_key.items()},
               ungradable=ungradable)
