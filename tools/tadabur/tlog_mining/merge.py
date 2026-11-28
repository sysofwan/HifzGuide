"""Gather a phase's parts into its committed files (#263): phase A's word times, phase B's decodes.

Phase A: every part is a shard's records, in whatever order the batches appended them. The merge
checks them against the tranches' **gating** rows before writing anything: each gating row
exactly once, no record for a row that is not gating, no clip in two tranches. A partial run
therefore never looks complete — a missing row refuses the merge and no output file is written.

The output is ``<out_dir>/<tranche>.jsonl.gz`` (sorted by item key, the tlog writers' gzip
contract) and ``<out_dir>/meta.json``: the caller's provenance plus, per tranche, the row,
aligned and fallback counts and the fallback rate. A clip the aligner could not place is a
record with ``aligned: false`` and its ``reason``, so the rate counts listed clips, not dropped
ones.

Phase B (:func:`merge_mined_decodes`): the same contract over the mined rows, pooled per model
across both tranches, with the un-phonetizable rows listed in the meta instead of decoded.

Phase C (:func:`merge_phase_c_decodes`): the round-3 weights' parts over the gating rows and
phase B's rows, written as ``tlog.mined.<model>.jsonl.gz`` beside
``tlog.gating.<model>.jsonl.gz`` — the mined file in phase B's shape, the gating file in round
2's — plus its **own** ``meta.<model>.json``. Phase B's committed ``meta.json`` is never
touched.

Phase D (:func:`merge_mined_word_times`): phase A's word-times contract over phase B's rows,
written as ``mined.<tranche>.jsonl.gz`` plus its **own** ``meta.mined.json``. Every record must
also be its selected row's — the row's ``assigned_label`` and audio — because a resumed run
reuses parts by key. Phase A's ``meta.json`` and its three files are never touched.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from tadabur.tlog_index import read_jsonl, write_json, write_shard
from tadabur.tlog_tranches import GATING
from training import lineage
from training.nonpro_decode import item_key

from .mined_decode import MINED_PREFIX
from .selection import PHASE_A_TRANCHES, PHASE_B_TRANCHES, PHASE_C_TRANCHES, PHASE_D_TRANCHES

#: Phase C's two pooled files: the mined rows under phase B's prefix, the gating rows under their
#: own, both named for the model that decoded them.
POOL_PREFIXES = {"mined": MINED_PREFIX, "gating": "tlog.gating"}


def merge_word_times(parts_dir: Path, out_dir: Path, *, manifests: Mapping[str, Sequence[Mapping]],
                     provenance: Mapping) -> dict:
    """Write one sorted file per tranche and ``meta.json``; returns the meta record.

    ``manifests`` is exactly :data:`PHASE_A_TRANCHES` mapped to their rows; only each tranche's
    ``gating`` rows are expected. A missing, repeated, foreign or cross-tranche key is a
    ``ValueError`` before any output file is written.
    """
    if set(manifests) != set(PHASE_A_TRANCHES):
        raise ValueError(f"the merge takes exactly the phase A tranches {list(PHASE_A_TRANCHES)}, "
                         f"not {sorted(manifests)}")
    expected = {tranche: {item_key(row["audio_path"]) for row in manifests[tranche]
                          if row["stratum"] == GATING}
                for tranche in PHASE_A_TRANCHES}
    tranches, counts = _pool_word_times(parts_dir, expected)
    return _write_word_times(out_dir, tranches, counts, prefix="", meta_name="meta.json",
                             provenance=provenance, extra={})


def merge_mined_word_times(parts_dir: Path, out_dir: Path, *,
                           rows: Mapping[str, Sequence[Mapping]],
                           unphonetizable: Mapping[str, Sequence[Mapping]],
                           provenance: Mapping) -> dict:
    """Pool phase D's word times, over phase B's rows, beside phase A's committed files (#263).

    ``rows`` maps each mined tranche to :func:`~tadabur.tlog_mining.selection.phase_d_rows`'
    decodable rows and ``unphonetizable`` to its #248 listing. The parts are phase A's
    (``word_times.<shard>.jsonl``, the record shape phase D commits unchanged). Every decodable
    row must hold exactly one record: a missing, repeated, foreign or listed row, a clip in both
    tranches or a wrong tranche set is a ``ValueError`` before anything is written, so a partial
    run never looks complete. Every record must also be **that row's** — its ``surah_ayah`` and
    audio provenance — so a resumed run's parts, checked for completeness by key, cannot publish
    timings for another ayah or clip.

    Writes **only** ``mined.<tranche>.jsonl.gz`` (sorted by key) and its own
    ``meta.mined.json``: the provenance, phase A's per-tranche counts, the row count per
    ``label_source`` and the listed rows. Phase A's ``meta.json`` and its three files are never
    written.
    """
    if set(rows) != set(PHASE_D_TRANCHES):
        raise ValueError(f"the mined word-times merge takes exactly the phase D tranches "
                         f"{list(PHASE_D_TRANCHES)}, not {sorted(rows)}")
    manifests = {tranche: {item_key(row["audio_path"]): row for row in rows[tranche]}
                 for tranche in PHASE_D_TRANCHES}
    _require_one_tranche_per_clip(manifests, PHASE_D_TRANCHES)
    label_sources = Counter(row["label_source"] for tranche in PHASE_D_TRANCHES
                            for row in manifests[tranche].values())
    tranches, counts = _pool_word_times(
        parts_dir, {tranche: set(manifests[tranche]) for tranche in PHASE_D_TRANCHES})
    for tranche in PHASE_D_TRANCHES:
        for record in tranches[tranche]:
            _require_record_of_row(record, manifests[tranche][record["key"]])
    return _write_word_times(
        out_dir, tranches, counts, prefix="mined.", meta_name="meta.mined.json",
        provenance=provenance,
        extra={"label_sources": dict(label_sources),
               "unphonetizable": _listing(unphonetizable, PHASE_D_TRANCHES)})


def _pool_word_times(parts_dir: Path, expected: Mapping[str, set[str]]
                     ) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    """Each tranche's records and their counts, validated against ``expected``.

    A clip belongs to one tranche and holds exactly one record: a repeated, foreign, missing or
    cross-tranche key is a ``ValueError``, so a partial run never looks complete. The caller may
    still refuse individual records before writing them.
    """
    owner: dict[str, str] = {}
    for tranche, keys in expected.items():
        for key in keys:
            other = owner.setdefault(key, tranche)
            if other != tranche:
                raise ValueError(f"{key} is in both {other} and {tranche}: a clip is merged once")
    records = _read_parts(Path(parts_dir))
    foreign = sorted(set(records) - set(owner))
    if foreign:
        raise ValueError(f"{len(foreign)} records are for rows this merge does not take "
                         f"(first {foreign[0]})")
    tranches = {tranche: _tranche_records(tranche, expected[tranche], records)
                for tranche in expected}
    counts = {}
    for tranche, found in tranches.items():
        aligned = sum(1 for record in found if record["aligned"])
        rows = len(found)
        counts[tranche] = {"rows": rows, "aligned": aligned, "fallback": rows - aligned,
                           "fallback_rate": (rows - aligned) / rows if rows else 0.0}
    return tranches, counts


def _write_word_times(out_dir: Path, tranches: Mapping[str, Sequence[Mapping]],
                      counts: Mapping[str, Mapping], *, prefix: str, meta_name: str,
                      provenance: Mapping, extra: Mapping) -> dict:
    """Write one sorted, gzipped file per tranche under ``prefix`` and the meta; returns the meta."""
    out_dir = Path(out_dir)
    for tranche, found in tranches.items():
        write_shard(found, out_dir / f"{prefix}{tranche}.jsonl.gz")
    meta = {**provenance, "tranches": counts, **extra}
    write_json(meta, out_dir / meta_name)
    return meta


#: The record fields that must repeat the manifest row the clip was aligned from.
_ROW_FIELDS = ("split", "shard_file", "row", "audio_path", "audio_sha256")


def _require_record_of_row(record: Mapping, row: Mapping) -> None:
    """Refuse a record that is not this row's: another ayah's reference, another clip's audio.

    The parts are resumed by key, so a part whose key is right but whose reference or audio is
    another row's would otherwise publish timings for the wrong ayah, silently.
    """
    for name in (*_ROW_FIELDS, "surah_ayah"):
        expected = row["assigned_label"] if name == "surah_ayah" else row[name]
        if record.get(name) != expected:
            raise ValueError(f"{record['key']}: the record's {name} is {record.get(name)!r}, "
                             f"not the selected row's {expected!r}")


def merge_mined_decodes(parts_dir: Path, out_dir: Path, *,
                        rows: Mapping[str, Sequence[Mapping]],
                        unphonetizable: Mapping[str, Sequence[Mapping]],
                        provenance: Mapping, models: Sequence[str]) -> dict[str, int]:
    """Pool phase B's parts into one sorted file per model plus ``meta.json`` (#263).

    ``rows`` is each mined tranche's decodable rows and ``unphonetizable`` the rows listed instead
    of decoded (#248). Every model must hold each decodable row exactly once: a missing, repeated
    or foreign row is a ``ValueError`` before anything is written, so a partial run never looks
    complete. Each pooled line gains its ``tranche`` and the reference source its manifest row
    recorded (``label_source``), so the shared round-2 record shape stays untouched.

    ``meta.json`` carries the provenance, the per-model row counts, the row count per
    ``label_source``, the un-phonetizable listing and the producers' identity records — the
    weights that actually decoded, keyed as ``tlog.mined/<model>``. Those weights are also the
    ``provenance.json`` parents, with the pooled files hashed as its label files (#334,
    ADR-0014): an excluded decoder refuses the merge before a label file is written.

    Phase B consumes none of phase A's committed ``word_times``: phase A reads the gating rows
    and phase B the reported rows, and a clip belongs to exactly one stratum, so the two sets
    share no key and no join exists. Phase A's timing is therefore never recomputed here — there
    is nothing here to recompute it for (brief Q2 read literally; the row sets are disjoint).
    """
    if set(rows) != set(PHASE_B_TRANCHES):
        raise ValueError(f"the mined merge takes exactly the phase B tranches "
                         f"{list(PHASE_B_TRANCHES)}, not {sorted(rows)}")
    manifests = {tranche: {item_key(row["audio_path"]): row for row in rows[tranche]}
                for tranche in PHASE_B_TRANCHES}
    _require_one_tranche_per_clip(manifests, PHASE_B_TRANCHES)
    pooled: dict[str, list[dict]] = {}
    for model in models:
        lines: list[dict] = []
        for tranche in PHASE_B_TRANCHES:
            found = _validated_lines(parts_dir, tranche, model, set(manifests[tranche]))
            lines.extend({**line, "tranche": tranche,
                          "label_source": manifests[tranche][line["key"]]["label_source"]}
                         for line in found)
        pooled[model] = sorted(lines, key=lambda line: line["key"])
    identities = _mined_identities(parts_dir, models)
    parents = lineage.identity_parents(identities)
    # refuse weights that may not label this corpus before any label file is written
    lineage.require_clean({"parents": parents})
    label_sources = Counter(row["label_source"] for tranche in PHASE_B_TRANCHES
                            for row in manifests[tranche].values())
    out_dir = Path(out_dir)
    label_files = [out_dir / f"{MINED_PREFIX}.{model}.jsonl.gz" for model in models]
    out_dir.mkdir(parents=True, exist_ok=True)
    for model, lines in pooled.items():
        write_shard(lines, out_dir / f"{MINED_PREFIX}.{model}.jsonl.gz")
    write_json({**provenance, "tranches": list(PHASE_B_TRANCHES), "models": list(models),
                "rows": {model: len(lines) for model, lines in pooled.items()},
                "label_sources": dict(label_sources),
                "unphonetizable": _listing(unphonetizable, PHASE_B_TRANCHES),
                "identities": identities},
               out_dir / "meta.json")
    lineage.write_provenance(
        out_dir, kind="label", source="tlog", parents=parents,
        data_slices=_tranche_slices(PHASE_B_TRANCHES), label_files=label_files)
    return {model: len(lines) for model, lines in pooled.items()}


def merge_phase_c_decodes(parts_dir: Path, out_dir: Path, *,
                          rows: Mapping[str, Sequence[Mapping]],
                          unphonetizable: Mapping[str, Sequence[Mapping]],
                          provenance: Mapping, models: Sequence[str]) -> dict[str, dict]:
    """Pool phase C's parts into the round-3 weights' files and its own meta (#263).

    ``rows`` maps each phase C tranche to :func:`~tadabur.tlog_mining.selection.phase_c_rows`'
    decodable rows — the gating rows and phase B's — and ``unphonetizable`` to its listing. Phase
    C decodes one model: the round-3 chosen weights. Every decodable row must be held exactly
    once: a missing, repeated, foreign or listed row is a ``ValueError`` before anything is
    written, and so is a clip in both tranches.

    Writes ``tlog.mined.<model>.jsonl.gz`` (phase B's record shape: ``tranche`` and the
    manifest's ``label_source`` added), ``tlog.gating.<model>.jsonl.gz`` (round 2's confirm
    record shape plus ``spans`` — the gating stratum decodes both stores; the accepted shape,
    compared on ``key`` with ``spans`` ignored — sorted by key, each line gaining its
    ``tranche``) and ``meta.<model>.json``.
    The meta is never ``meta.json``: that is phase B's committed file, and phase C must leave it
    byte-identical. ``provenance.json`` records the weights that decoded and hashes both pooled
    files (#334, ADR-0014), so an excluded decoder refuses the merge before anything is
    written. Returns each output's row count.
    """
    if set(rows) != set(PHASE_C_TRANCHES):
        raise ValueError(f"the phase C merge takes exactly the phase C tranches "
                         f"{list(PHASE_C_TRANCHES)}, not {sorted(rows)}")
    if len(models) != 1:
        raise ValueError(f"phase C decodes exactly one model, not {list(models)}")
    manifests = {tranche: {item_key(row["audio_path"]): row for row in rows[tranche]}
                 for tranche in PHASE_C_TRANCHES}
    _require_one_tranche_per_clip(manifests, PHASE_C_TRANCHES)
    pooled: dict[str, list[dict]] = {"mined": [], "gating": []}
    for tranche in PHASE_C_TRANCHES:
        for line in _validated_lines(parts_dir, tranche, models[0], set(manifests[tranche])):
            row = manifests[tranche][line["key"]]
            if row["stratum"] == GATING:
                pooled["gating"].append({**line, "tranche": tranche})
            else:
                pooled["mined"].append({**line, "tranche": tranche,
                                        "label_source": row["label_source"]})
    identities = _mined_identities(parts_dir, models)
    parents = lineage.identity_parents(identities)
    # phase C is round 3's own decode: refuse it up front if those weights are excluded
    lineage.require_clean({"parents": parents})
    label_sources = Counter(row["label_source"] for tranche in PHASE_C_TRANCHES
                            for row in manifests[tranche].values()
                            if row["stratum"] != GATING)
    counts = {models[0]: {kind: len(lines) for kind, lines in pooled.items()}}
    out_dir = Path(out_dir)
    label_files = [out_dir / f"{prefix}.{models[0]}.jsonl.gz"
                   for prefix in POOL_PREFIXES.values()]
    out_dir.mkdir(parents=True, exist_ok=True)
    for kind, prefix in POOL_PREFIXES.items():
        write_shard(sorted(pooled[kind], key=lambda line: line["key"]),
                    out_dir / f"{prefix}.{models[0]}.jsonl.gz")
    write_json({**provenance, "tranches": list(PHASE_C_TRANCHES), "models": list(models),
                "rows": counts, "label_sources": dict(label_sources),
                "unphonetizable": _listing(unphonetizable, PHASE_C_TRANCHES),
                "identities": identities},
               out_dir / f"meta.{models[0]}.json")
    lineage.write_provenance(
        out_dir, kind="label", source="tlog", parents=parents,
        data_slices=_tranche_slices(PHASE_C_TRANCHES), label_files=label_files)
    return counts


def _require_one_tranche_per_clip(manifests: Mapping[str, Mapping[str, Mapping]],
                                  tranches: Sequence[str]) -> None:
    """Refuse a clip pooled under two tranches: it is decoded once, against one reference."""
    owner: dict[str, str] = {}
    for tranche in tranches:
        for key in manifests[tranche]:
            other = owner.setdefault(key, tranche)
            if other != tranche:
                raise ValueError(f"{key} is in both {other} and {tranche}: a clip is pooled once")


def _validated_lines(parts_dir: Path, tranche: str, model: str,
                     expected: set[str]) -> list[dict]:
    """``model``'s part lines for ``tranche``: every expected key exactly once, nothing else."""
    found = _tranche_lines(parts_dir, tranche, model)
    keys = [line["key"] for line in found]
    repeated = [key for key, count in Counter(keys).items() if count > 1]
    if repeated:
        raise ValueError(f"{model}: {repeated[0]} appears twice in {tranche}")
    missing = sorted(expected - set(keys))
    extra = sorted(set(keys) - expected)
    if missing or extra:
        raise ValueError(f"{model}: {len(missing)} {tranche} rows missing "
                         f"(first {missing[:1]}), {len(extra)} not in the selection "
                         f"(first {extra[:1]})")
    return found


def _tranche_slices(tranches: Sequence[str]) -> list[dict]:
    """The tranches a merge pooled, as a label manifest records its data slices."""
    return [{"name": "tranche", "value": tranche} for tranche in tranches]


def _listing(unphonetizable: Mapping[str, Sequence[Mapping]],
             tranches: Sequence[str]) -> list[dict]:
    """The un-phonetizable rows as the meta lists them: keyed, named, and never decoded."""
    return [{"tranche": tranche, "key": item_key(row["audio_path"]),
             "audio_filename": row["audio_path"], "assigned_label": row["assigned_label"],
             "stratum": row["stratum"]}
            for tranche in tranches for row in unphonetizable.get(tranche, ())]


def _tranche_lines(parts_dir: Path, tranche: str, model: str) -> list[dict]:
    """One tranche's and model's part records, every shard file in name order."""
    return [line for path in sorted(Path(parts_dir).glob(f"tlog.{tranche}.*.{model}.jsonl"))
            for line in read_jsonl(path)]


def _mined_identities(parts_dir: Path, models: Sequence[str]) -> dict[str, dict]:
    """The producers' identity records beside the parts, keyed ``tlog.mined/<model>``."""
    identities = {}
    for model in models:
        path = Path(parts_dir) / f"{model}.identity.json"
        if not path.exists():
            raise ValueError(f"no identity record for {model} in {parts_dir}: the parts do not "
                             f"say which weights decoded them")
        identities[f"{MINED_PREFIX}/{model}"] = json.loads(path.read_text(encoding="utf-8"))
    return identities


def _read_parts(parts_dir: Path) -> dict[str, dict]:
    """Every part's records by key; a key in two parts is a repeated clip."""
    records: dict[str, dict] = {}
    for path in sorted(Path(parts_dir).glob("word_times.*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{number} is not a word-times record") from error
                key = record.get("key")
                if key in records:
                    raise ValueError(f"{key} appears twice: {path} repeats a record")
                records[key] = record
    return records


def _tranche_records(tranche: str, expected: set[str], records: Mapping[str, dict]) -> list[dict]:
    """``tranche``'s records in key order, refusing a row with no record."""
    missing = sorted(expected - set(records))
    if missing:
        raise ValueError(f"{tranche}: {len(missing)} rows have no record "
                         f"(first {missing[0]}): the run is not complete")
    return [records[key] for key in sorted(expected)]
