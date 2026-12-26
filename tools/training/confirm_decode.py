"""The fresh.confirm.1 baseline producer and its committed frame list (#410, first PR).

This is the one entry point that updates the clean-tlog verdict decode from base and h448 on
``fresh.confirm.1``. For ONE commit on ``main`` (amendment 3 C1) it writes, under ``out_dir``:

* ``confirm_1_frame.jsonl`` -- every frozen manifest row once, in ``tlog_pool.row_key`` order:
  a placement ``{key, surah, ayah, start_word, words, gating}`` or exactly ``{key, reason}``;
* ``<model>.confirm_1.json.gz`` -- the two baseline decode manifests, with the real producer
  record and the two frozen pins beside it (``pins``);
* ``provenance.json`` -- binding the list and both manifests, with the pins named in a
  ``data_slices`` entry.

The carve is :func:`training.confidence_dial_fresh.carve_frame` itself, so the skip reasons are
the fresh.look slice's own. ``frames_short`` found by either model's decode drops the row from
both models, and more than 2% of the gating rows left out for the amendment's six reasons is a
:class:`GatingBudgetStop` (the parent's ``no_ayah`` and named-ayat rows never count, whatever
reason the code gave them). Every output names the weights, decode fingerprint, Muraja commit
and harness checksum; a mismatch with the freeze record refuses the run before any audio is
streamed and nothing is written. Only the frame list's own counts (rows out by reason and
stratum) are printed -- no model's flag rate, accuracy, gap or margin statistic on confirm.1.

The sealed ``fresh.confirm.1`` manifest is read only at the digest the freeze records for it
(:func:`read_confirm_rows`); no other ``confirm.*`` file is ever opened. The reference database
is read once, hashed and refused unless it equals the freeze's ``quran_db_sha256``, and the
observed digest is recorded in the provenance. The fresh slice's binding file is the
checkout's committed, unmodified ``tools/tadabur/tlog/fresh/provenance.json``; the verified
bytes are the bytes parsed.

Usage (from ``tools/``; the carve-only ``frame`` command is CPU-only and writes nothing)::

  python -m training.confirm_decode frame --ident-dir /scratch/ident \\
      --decodes-dir /scratch/decode --quran-db /path/to/grader/quran.db
  python -m training.confirm_decode produce --ident-dir /scratch/ident \\
      --decodes-dir /scratch/decode --cache-dir /scratch/cache --out-dir out \\
      --groups-dir /scratch/groups --quran-db /path/to/grader/quran.db \\
      --harness-binary /path/to/frozen/harness
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from tadabur import tlog_ident, tlog_pool, truth_panel
from tadabur.tlog_index import sha256_file, write_bytes
from training import freeze_guard, lineage, truth_baseline
from training import muraja_policy as mp
from training.confidence_dial_fresh import (
    FRAMES_SHORT,
    Frame,
    LeftOut,
    carve_frame,
    item_key,
    produce_manifests,
    window_placement,
    write_manifest,
)
from training.confidence_dial_produce import producer_record
from training.confidence_dial_sweep import BASELINE_MODELS, require_baseline_model
from training.decoding import APP_CHECKS, INFERENCE_POLICY, SPANS, Decoder

#: The fresh slice this module produces; the only evaluation set its decode loads open.
CONFIRM_1 = "fresh.confirm.1"
#: The frame list's name inside ``out_dir``.
FRAME_LIST_NAME = "confirm_1_frame.jsonl"
#: The provenance record's name inside ``out_dir``.
PROVENANCE_NAME = "provenance.json"
#: Where the committed outputs live, relative to the repository root.
OUT_DIR = Path("tools") / "tadabur" / "verdict_decodes"
#: The checkout this module lives in.
REPO_ROOT = Path(__file__).resolve().parents[2]
#: The amendment's share of gating rows that may be left out.
MAX_GATING_SHARE = 0.02
#: The freeze's fingerprint fields the decode must match (its mode is the checks fingerprint's).
_DECODE_FIELDS = ("weights_dtype", "batch_size", "device_type", "autocast")
_AYAH = re.compile(r"^\s*(\d+):(\d+)\s*$")
_AYAH_RANGE = re.compile(r"^(\d+):(\d+)(?:-(\d+))?$")


class GatingBudgetStop(ValueError):
    """More than :data:`MAX_GATING_SHARE` of the gating rows were left out."""


def manifest_name(model: str) -> str:
    """The manifest's file name for ``model``."""
    return f"{model}.confirm_1.json.gz"


def _parse_ayah(label) -> tuple[int, int] | None:
    """``label``'s ``(surah, ayah)`` pair, or None when it names no ayah."""
    if not isinstance(label, str):
        return None
    match = _AYAH.fullmatch(label)
    return (int(match.group(1)), int(match.group(2))) if match else None


def named_ayat(rule: Sequence[str]) -> frozenset[tuple[int, int]]:
    """The ``(surah, ayah)`` pairs named by the freeze's ``ungradable.rule``.

    ``"no_ayah"`` names no pair; ``"55:17"`` and ``"90:8-10"`` name one ayah and an inclusive
    range. Anything else is refused rather than silently exempting a row.
    """
    pairs: set[tuple[int, int]] = set()
    for entry in rule:
        if entry == "no_ayah":
            continue
        match = _AYAH_RANGE.fullmatch(str(entry).strip())
        if match is None:
            raise ValueError(
                f"ungradable rule entry {entry!r} is not 'no_ayah' or surah:ayah[-ayah]")
        surah, low = int(match.group(1)), int(match.group(2))
        high = int(match.group(3)) if match.group(3) is not None else low
        if high < low:
            raise ValueError(f"ungradable rule entry {entry!r} has a reversed ayah range")
        pairs.update((surah, ayah) for ayah in range(low, high + 1))
    return frozenset(pairs)


def _rule_reasons(rule: Sequence[str]) -> dict[tuple[int, int], str]:
    """The named ``(surah, ayah)`` pairs of ``ungradable.rule``, each mapped to its entry."""
    reasons: dict[tuple[int, int], str] = {}
    for entry in rule:
        if entry == "no_ayah":
            continue
        match = _AYAH_RANGE.fullmatch(str(entry).strip())
        if match is None:
            raise ValueError(
                f"ungradable rule entry {entry!r} is not 'no_ayah' or surah:ayah[-ayah]")
        surah, low = int(match.group(1)), int(match.group(2))
        high = int(match.group(3)) if match.group(3) is not None else low
        if high < low:
            raise ValueError(f"ungradable rule entry {entry!r} has a reversed ayah range")
        for ayah in range(low, high + 1):
            reasons[(surah, ayah)] = str(entry).strip()
    return reasons


def _exclude_named_ayat(frame: Frame, rule: Sequence[str]) -> Frame:
    """Leave out an otherwise-kept row of a named ayah, under the rule entry that names it.

    A row the carve already left out keeps the carve's reason; the named rows never count
    toward the gating budget (amendment 3 C1).
    """
    reasons = _rule_reasons(rule)
    kept = []
    removed = []
    counts: Counter[str] = Counter()
    for record in frame.rows:
        reason = reasons.get(_parse_ayah(record.row.get("assigned_label")))
        if reason is None:
            kept.append(record)
        else:
            removed.append(LeftOut(row=record.row, reason=reason))
            counts[reason] += 1
    if not removed:
        return frame
    skipped = dict(sorted({**frame.skipped, **counts}.items()))
    return Frame(rows=tuple(kept), skipped=skipped, look_rows=frame.look_rows,
                 left_out=(*frame.left_out, *removed))


def check_gating_budget(frame: Frame, *, gating_rows: int, rule: Sequence[str]) -> int:
    """Refuse when more than 2% of ``gating_rows`` gating rows were left out (amendment 3 C1).

    A gating row with no ayah, or on an ayah the parent named ungradable, never counts whatever
    reason the code gave it. Returns the count that was compared with the budget.
    """
    if isinstance(gating_rows, bool) or not isinstance(gating_rows, int) or gating_rows < 0:
        raise ValueError(f"gating_rows must be a non-negative integer, not {gating_rows!r}")
    named = named_ayat(rule)
    counted = 0
    for left in frame.left_out:
        if left.row.get("stratum") != "gating":
            continue
        ayah = _parse_ayah(left.row.get("assigned_label"))
        if ayah is None or ayah in named:
            continue
        counted += 1
    if counted > MAX_GATING_SHARE * gating_rows:
        raise GatingBudgetStop(
            f"{counted} gating rows left out, above the "
            f"{MAX_GATING_SHARE:.0%} of {gating_rows} gating rows the amendment allows")
    return counted


def read_confirm_rows(path: Path, *, sha256: str) -> list[dict]:
    """The frozen ``confirm.1.jsonl`` rows, read only at its freeze-recorded digest.

    Any other file name is refused before opening, and a digest mismatch is refused before a
    row is parsed, with no row content in either message.
    """
    path = Path(path)
    if path.name != "confirm.1.jsonl":
        raise ValueError(
            f"{path.name} is not the confirm.1 manifest: only confirm.1.jsonl is read")
    if not path.is_file():
        raise ValueError(f"{path} is not the confirm.1 manifest")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError(
            f"confirm.1.jsonl sha256 {digest} is not the freeze record's {sha256}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("confirm.1.jsonl is not UTF-8") from None
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            raise ValueError(f"confirm.1.jsonl: invalid JSON on line {number}") from None
    return rows


def _gating_total(rows: Sequence[Mapping]) -> int:
    return sum(1 for row in rows if row.get("stratum") == "gating")


def gating_rows(rows: Sequence[Mapping], meta: Mapping) -> int:
    """The gating count of ``fresh/meta.json``, refused when it disagrees with the rows."""
    roles = meta.get("roles") if isinstance(meta, Mapping) else None
    entry = roles.get(CONFIRM_1) if isinstance(roles, Mapping) else None
    if not isinstance(entry, Mapping):
        raise ValueError(f"fresh meta names no roles[{CONFIRM_1!r}]")
    recorded_rows, recorded_gating = entry.get("rows"), entry.get("gating")
    actual_rows = len(rows)
    actual_gating = _gating_total(rows)
    if recorded_rows != actual_rows or recorded_gating != actual_gating:
        raise ValueError(
            f"fresh meta roles[{CONFIRM_1!r}] says rows={recorded_rows!r} "
            f"gating={recorded_gating!r}, but the rows have rows={actual_rows} "
            f"gating={actual_gating}")
    return actual_gating


def load_baselines(models: Sequence[str]) -> dict[str, object]:
    """Load the requested baselines for ``fresh.confirm.1``; any other model loads nothing."""
    models = list(models)
    for model in models:
        require_baseline_model(model)
    decoders = {}
    for model in models:
        ref = truth_baseline.DEFAULT_MODELS[model]
        pinned = {"revision": tlog_ident.BASE_REVISION} if model == "base" else {}
        decoders[model] = Decoder.load(
            ref, "cuda", weights_dtype="bf16", batch_size=truth_baseline.BATCH_SIZE,
            evaluation_set="fresh.confirm.1", **pinned)
    return decoders


def _rule(record: Mapping) -> list[str]:
    ungradable = record.get("ungradable") if isinstance(record, Mapping) else None
    rule = ungradable.get("rule") if isinstance(ungradable, Mapping) else None
    if not isinstance(rule, list):
        raise ValueError("the freeze record names no ungradable.rule")
    return rule


def _check_budget(frame: Frame, *, rows: Sequence[Mapping], record: Mapping) -> int:
    return check_gating_budget(frame, gating_rows=_gating_total(rows), rule=_rule(record))


def _print_counts(left_out: Sequence[LeftOut]) -> None:
    """Print only the list's own counts: rows out by reason and stratum."""
    cells = Counter((str(left.row.get("stratum")), left.reason) for left in left_out)
    for (stratum, reason), count in sorted(cells.items()):
        print(f"left_out\t{stratum}\t{reason}\t{count}", flush=True)


def carve_confirm_1(rows: Sequence[Mapping], *, record: Mapping, decodes: Mapping[tuple, str],
                    reference_of: Callable[[Mapping], tuple],
                    muraja_placement: Callable[[int, int, str], tuple[int, int]]) -> Frame:
    """The carve-only command: carve ``rows`` with the fresh.look rules, check the budget, print
    the list's counts, and write nothing."""
    rule = _rule(record)
    frame = carve_frame(rows, decodes=decodes, reference_of=reference_of,
                        muraja_placement=muraja_placement, parity_stop=False)
    frame = _exclude_named_ayat(frame, rule)
    _check_budget(frame, rows=rows, record=record)
    _print_counts(frame.left_out)
    return frame


def _require_both_baselines(decoders: Mapping[str, object]) -> None:
    unknown = sorted(set(decoders) - set(BASELINE_MODELS))
    if unknown:
        raise ValueError(
            f"fresh.confirm.1 decodes only base and h448, not {', '.join(unknown)}")
    missing = [model for model in BASELINE_MODELS if model not in decoders]
    if missing:
        raise ValueError(
            f"fresh.confirm.1 needs both baselines and is missing {', '.join(missing)}")


def _check_outputs(out_dir: Path) -> None:
    names = (FRAME_LIST_NAME, *(manifest_name(model) for model in BASELINE_MODELS),
             PROVENANCE_NAME)
    for name in names:
        path = out_dir / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(
                f"refusing to overwrite an existing fresh.confirm.1 output: {name} ({path})")


def _require_pins(record: Mapping, *, muraja_commit: str, harness_sha256: str) -> None:
    pins = record["pins"]
    if muraja_commit != pins["muraja_commit"]:
        raise ValueError(
            f"muraja_commit {muraja_commit!r} is not the freeze's {pins['muraja_commit']!r}")
    if harness_sha256 != pins["harness_binary_sha256"]:
        raise ValueError(
            f"harness_binary_sha256 {harness_sha256!r} is not the freeze's "
            f"{pins['harness_binary_sha256']!r}")


def _require_weights(model: str, producer: Mapping, record: Mapping) -> None:
    pins = record["pins"]
    identity = producer.get("identity") if isinstance(producer, Mapping) else None
    if not isinstance(identity, Mapping):
        raise ValueError(f"{model}'s producer records no weights identity")
    if model == "base":
        expected = pins["base_model"]["revision"]
        actual = identity.get("hub_revision")
        if actual != expected:
            raise ValueError(
                f"base hub_revision {actual!r} is not the freeze's revision {expected!r}")
    else:
        expected = pins["h448_sha256"]
        actual = identity.get("checkpoint_sha256")
        if actual != expected:
            raise ValueError(
                f"h448 checkpoint_sha256 {actual!r} is not the freeze's h448_sha256 "
                f"{expected!r}")


def _require_fingerprints(model: str, producer: Mapping, record: Mapping) -> None:
    expected = record["decode"]["fresh_look"]
    fingerprints = producer.get("fingerprints")
    if not isinstance(fingerprints, Mapping):
        raise ValueError(f"{model}'s producer records no decode fingerprints")
    for kind, expected_mode in (("checks", expected["mode"]), ("posteriors", SPANS)):
        fingerprint = fingerprints.get(kind)
        if not isinstance(fingerprint, Mapping):
            raise ValueError(f"{model}'s producer records no {kind} fingerprint")
        if "tau_s" in fingerprint or "reported_tau_s" in fingerprint:
            raise ValueError(f"{model}'s {kind} fingerprint carries tau_s, but has no dial")
        problems = []
        if fingerprint.get("mode") != expected_mode:
            problems.append(f"mode: {fingerprint.get('mode')!r} != {expected_mode!r}")
        for field in _DECODE_FIELDS:
            if fingerprint.get(field) != expected[field]:
                problems.append(f"{field}: {fingerprint.get(field)!r} != {expected[field]!r}")
        if fingerprint.get("policy") != INFERENCE_POLICY:
            problems.append(
                f"policy: {fingerprint.get('policy')!r} != {INFERENCE_POLICY!r}")
        if problems:
            raise ValueError(
                f"{model}'s {kind} fingerprint does not match the freeze's decode "
                f"fresh_look ({'; '.join(problems)})")


def _frame_list(frame: Frame, rows: Sequence[Mapping]) -> list[dict]:
    entries = []
    for record in frame.rows:
        entries.append((record.row, {
            "key": item_key(record.row),
            "surah": int(record.surah),
            "ayah": int(record.ayah),
            "start_word": int(record.start_word),
            "words": len(record.offsets) - 1,
            "gating": bool(record.gating),
        }))
    for left in frame.left_out:
        entries.append((left.row, {"key": item_key(left.row), "reason": left.reason}))
    entries.sort(key=lambda entry: tlog_pool.row_key(entry[0]))
    listed = [entry for _, entry in entries]
    expected = {item_key(row) for row in rows}
    if len(listed) != len(rows) or {entry["key"] for entry in listed} != expected:
        raise ValueError("the frame list does not name every confirm.1 row exactly once")
    return listed


def _write_frame_list(frame: Frame, rows: Sequence[Mapping], path: Path) -> None:
    text = "".join(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n"
                   for entry in _frame_list(frame, rows))
    write_bytes(Path(path), text.encode("utf-8"))


def _parents(producer_h448: Mapping) -> list[dict]:
    return [
        lineage.base_parent(tlog_ident.BASE_REVISION),
        *lineage.identity_parents(
            {"h448": {"identity": dict(producer_h448["identity"])}}),
    ]


def _provenance_slices(record: Mapping, rows: Sequence[Mapping], *, muraja_commit: str,
                       harness_sha256: str, quran_db_sha256: str,
                       citations: Sequence[Mapping] = ()) -> list[dict]:
    slices: list[dict] = [
        {"role": CONFIRM_1, "rows": len(rows), "gating_rows": _gating_total(rows)},
        {"muraja_commit": muraja_commit, "harness_binary_sha256": harness_sha256,
         "quran_db_sha256": quran_db_sha256},
        *(dict(entry) for entry in citations),
    ]
    entry = record.get("inputs", {}).get("fresh_confirm_1_manifest")
    if isinstance(entry, Mapping) and "path" in entry and "sha256" in entry:
        slices.insert(0, {"role": f"{CONFIRM_1}.manifest", "path": entry["path"],
                          "sha256": entry["sha256"]})
    return slices


def produce_confirm_1(rows: Sequence[Mapping], *, record: Mapping, decodes: Mapping[tuple, str],
                      reference_of: Callable[[Mapping], tuple],
                      muraja_placement: Callable[[int, int, str], tuple[int, int]],
                      decoders: Mapping[str, object], muraja_commit: str, harness_sha256: str,
                      cache_dir: Path, groups_dir: Path, out_dir: Path, repo: Path,
                      stream: Callable[[str, Path], object] | None = None,
                      quran_db_sha256: str | None = None,
                      citations: Sequence[Mapping] = ()) -> None:
    """Carve, decode both baselines over one shard pass, and write the list, manifests and
    provenance under ``out_dir``; every refusal happens before the first write."""
    _require_both_baselines(decoders)
    out_dir = Path(out_dir)
    _check_outputs(out_dir)
    producers = {model: producer_record(model, decoders[model]) for model in BASELINE_MODELS}
    _require_pins(record, muraja_commit=muraja_commit, harness_sha256=harness_sha256)
    for model in BASELINE_MODELS:
        _require_weights(model, producers[model], record)
        _require_fingerprints(model, producers[model], record)

    rule = _rule(record)
    frame = carve_frame(rows, decodes=decodes, reference_of=reference_of,
                        muraja_placement=muraja_placement, parity_stop=False)
    frame = _exclude_named_ayat(frame, rule)
    _check_budget(frame, rows=rows, record=record)

    manifests = produce_manifests(frame, decoders=decoders, cache_dir=Path(cache_dir),
                                  out_dir=out_dir, groups_dir=Path(groups_dir), stream=stream,
                                  stop_over_budget=False)
    base_keys = {item["key"] for item in manifests["base"]["items"]}
    h448_keys = {item["key"] for item in manifests["h448"]["items"]}
    if base_keys != h448_keys:
        raise ValueError("base and h448 manifests do not hold the same confirm.1 rows")
    refused = [item_key(record_row.row) for record_row in frame.rows
               if item_key(record_row.row) not in base_keys]
    if refused:
        frame = frame.without(refused, reason=FRAMES_SHORT, stop_over_budget=False)
    _check_budget(frame, rows=rows, record=record)

    pins = {"muraja_commit": muraja_commit, "harness_binary_sha256": harness_sha256}
    frame_path = out_dir / FRAME_LIST_NAME
    _write_frame_list(frame, rows, frame_path)
    manifest_paths = []
    for model in BASELINE_MODELS:
        manifest = {**manifests[model], "pins": dict(pins)}
        manifest_paths.append(write_manifest(manifest, out_dir / manifest_name(model)))
    lineage.write_provenance(
        out_dir, kind="eval", source="tlog",
        parents=_parents(manifests["h448"]["producer"]),
        data_slices=_provenance_slices(
            record, rows, muraja_commit=muraja_commit, harness_sha256=harness_sha256,
            quran_db_sha256=(quran_db_sha256 if quran_db_sha256 is not None
                             else record["pins"]["quran_db_sha256"]),
            citations=citations),
        label_files=[frame_path, *manifest_paths], repo=repo)
    _print_counts(frame.left_out)


def _read_quran_db(path: Path, record: Mapping) -> tuple[bytes, str]:
    """The grader database bytes and digest, refused unless they are the freeze's pin."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    pins = record.get("pins") if isinstance(record, Mapping) else None
    expected = pins.get("quran_db_sha256") if isinstance(pins, Mapping) else None
    if not isinstance(expected, str) or digest != expected:
        raise ValueError(
            f"quran_db quran_db_sha256 {digest} is not the freeze's {expected!r}")
    return data, digest


def _read_harness_binary(path: Path, record: Mapping) -> str:
    """The frozen harness artifact's digest, refused unless it is the freeze's pin.

    The bytes are hashed and never executed: the pinned binary is a Mach-O, so the GPU host
    verifies its bytes without running it.
    """
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    pins = record.get("pins") if isinstance(record, Mapping) else None
    expected = pins.get("harness_binary_sha256") if isinstance(pins, Mapping) else None
    if not isinstance(expected, str) or digest != expected:
        raise ValueError(
            f"harness_binary_sha256 {digest} is not the freeze's {expected!r}")
    return digest


_FRESH_PROVENANCE = Path("tools") / "tadabur" / "tlog" / "fresh" / lineage.FILENAME


def _require_fresh_bindings(ident_dir: Path, repo: Path) -> dict[str, str]:
    """The committed canonical fresh producer's bindings, refused unless they bind the trees.

    The binding file is the checkout's committed, unmodified ``tools/tadabur/tlog/fresh/
    provenance.json``; the bytes ``freeze_guard`` verifies are the bytes parsed here.
    """
    path = Path(freeze_guard.REPO_ROOT) / _FRESH_PROVENANCE
    try:
        data = freeze_guard._require_committed_document(path)
    except RuntimeError as error:
        raise ValueError(f"{_FRESH_PROVENANCE}: {error}") from None
    try:
        record = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path} is not valid JSON ({error})") from None
    entries = record.get("label_files") if isinstance(record, Mapping) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(
            f"{path} binds no label files, so the confirm.1 identification trees are unverified")
    bound = {}
    for entry in entries:
        try:
            bound[str(truth_panel._path_at(entry["path"], repo))] = entry["sha256"]
        except (KeyError, TypeError):
            raise ValueError(f"{path} has a label file entry with no path and digest") from None
    trees = sorted((Path(ident_dir) / CONFIRM_1).glob("*.jsonl.gz"))
    if not trees:
        raise ValueError(f"no {CONFIRM_1} identification tree under {ident_dir}")
    for tree in trees:
        if bound.get(str(tree.resolve())) != sha256_file(tree):
            raise ValueError(
                f"{tree}: the fresh slice's producer does not bind this identification tree")
    return bound


def _confirm_inputs(args, record: Mapping, quran_db: bytes | None = None,
                    citations: list[dict] | None = None
                    ) -> tuple[list[dict], Mapping[tuple, str],
                               Callable[[Mapping], tuple],
                               Callable[[int, int, str], tuple[int, int]]]:
    repo = Path(args.repo)
    entry = record["inputs"]["fresh_confirm_1_manifest"]
    manifest_path = repo / entry["path"]
    rows = read_confirm_rows(manifest_path, sha256=entry["sha256"])
    fresh_dir = manifest_path.parent
    meta = json.loads((fresh_dir / "meta.json").read_text(encoding="utf-8"))
    gating_rows(rows, meta)
    ident_dir = Path(args.ident_dir)
    bound = _require_fresh_bindings(ident_dir, repo)
    decodes, reference_of, cited = truth_panel._look_inputs(
        Path(args.decodes_dir), ident_dir, rows, bound, repo=repo, role=CONFIRM_1)
    if citations is not None:
        citations.extend(cited)
    ident = tlog_pool.read_ident_tree(CONFIRM_1, ident_dir=ident_dir)
    if quran_db is None:
        quran_db, _digest = _read_quran_db(Path(args.quran_db), record)
    with tempfile.TemporaryDirectory() as scratch:
        database = Path(scratch) / "quran.db"
        database.write_bytes(quran_db)
        placement = window_placement(
            mp.MurajaText(database), ident, reference_of)
    return rows, decodes, reference_of, placement


def _add_frame_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo", type=Path, default=REPO_ROOT,
                        help="the repository checkout holding the frozen confirm.1 manifest")
    parser.add_argument("--ident-dir", type=Path, required=True,
                        help="the fresh identification tree (tlog_fresh.identify)")
    parser.add_argument("--decodes-dir", type=Path, required=True,
                        help="the fresh decode tree (tlog_fresh.decode)")
    parser.add_argument("--quran-db", type=Path, required=True,
                        help="the frozen grader database (the harness's bundled quran.db)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="confirm_decode", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    frame_command = commands.add_parser(
        "frame", help="carve fresh.confirm.1, check the budget and print the list's counts")
    _add_frame_arguments(frame_command)
    produce_command = commands.add_parser(
        "produce", help="carve, decode base and h448, and write the list, manifests and provenance")
    _add_frame_arguments(produce_command)
    produce_command.add_argument("--cache-dir", type=Path, required=True,
                                 help="the tlog shard cache the audio is streamed from")
    produce_command.add_argument("--out-dir", type=Path, default=None,
                                 help=f"where the committed outputs are written "
                                      f"(default: <repo>/{OUT_DIR})")
    produce_command.add_argument("--groups-dir", type=Path, default=None,
                                 help="where each shard's decoded items are kept, so a killed "
                                      "run resumes (default: --cache-dir/groups)")
    produce_command.add_argument("--harness-binary", type=Path, required=True,
                                 help="the frozen Muraja harness binary (hashed, never executed)")
    args = parser.parse_args(argv)

    record = freeze_guard._validated_freeze()
    repo = Path(args.repo)
    quran_db, quran_db_sha256 = _read_quran_db(Path(args.quran_db), record)
    if args.command == "produce":
        harness_sha256 = _read_harness_binary(Path(args.harness_binary), record)
        muraja_commit = record["pins"]["muraja_commit"]
    citations: list[dict] = []
    rows, decodes, reference_of, placement = _confirm_inputs(args, record, quran_db, citations)
    if args.command == "frame":
        frame = carve_confirm_1(rows, record=record, decodes=decodes, reference_of=reference_of,
                                muraja_placement=placement)
        print(f"placements\t{len(frame.rows)}", flush=True)
        return 0
    decoders = load_baselines(BASELINE_MODELS)
    out_dir = Path(args.out_dir) if args.out_dir is not None else repo / OUT_DIR
    groups_dir = (Path(args.groups_dir) if args.groups_dir is not None
                  else Path(args.cache_dir) / "groups")
    produce_confirm_1(rows, record=record, decodes=decodes, reference_of=reference_of,
                      muraja_placement=placement, decoders=decoders,
                      muraja_commit=muraja_commit, harness_sha256=harness_sha256,
                      cache_dir=Path(args.cache_dir), groups_dir=groups_dir,
                      out_dir=out_dir, repo=repo, quran_db_sha256=quran_db_sha256,
                      citations=citations)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
