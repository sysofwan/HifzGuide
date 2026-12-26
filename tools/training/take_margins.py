"""The take-margins artifact for the deliberate-takes readout (#410, first PR; R2.6).

For one take decode manifest this writes ``{"wav_sha256": [...], "margins": [...]}``: two
parallel lists in the manifest's item order, each margin the finite margin of that take's
**site word**, scored against the site's single prescribed reference (``references.jsonl``),
drop takes included (the app grades every take against the mushaf).

A WAV that is not the manifest's, a site with no reference, a take that cannot be aligned or a
non-finite margin is a ``ValueError`` naming the take: no item is dropped or padded. ``main``
refuses an existing ``--out`` or sibling provenance (the artifact is committed) and any
``--out`` basename other than ``<model>.take_margins.json``, verifies the
site list, take references and the model's frozen take manifest against the freeze record's
digests, and checks the loaded producer against the frozen weights and decode fingerprint
before any take is scored. It writes ``<model>.take_margins.provenance.json`` beside the
artifact binding the producer, inputs and artifact; the artifact itself keeps its two keys. A
refusal after scoring removes the artifact this run published, leaving neither final file.

Usage (from ``tools/``)::

  python -m training.take_margins --model h448 \\
      --manifest tools/tadabur/deliberate_takes/decodes/h448/manifest.json.gz \\
      --audio-dir /path/to/wavs \\
      --out tools/tadabur/verdict_decodes/h448.take_margins.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from tadabur import tlog_ident
from tadabur.recording import decode_take, require_16_khz_mono_wav
from tadabur.tlog_index import repo_relative, write_bytes, write_json
from training import freeze_calc, freeze_guard, freeze_inputs, lineage, take_decode, truth_baseline
from training.confidence_dial import word_margins
from training.confidence_dial_produce import producer_record
from training.confidence_dial_sweep import measured_margin
from training.decoding import INFERENCE_POLICY

REPO_ROOT = Path(__file__).resolve().parents[2]
SPECS = {spec.name: spec.path for spec in freeze_inputs.INPUT_SPECS}
MODELS = ("base", "h448")
#: The committed inputs the take-margins artifact depends on.
INPUT_NAMES = ("deliberate_sites", "deliberate_take_references")


def _input_bytes(repo: Path) -> dict[str, bytes]:
    """The raw bytes of the site list and take references, read once each."""
    return {name: (Path(repo) / SPECS[name]).read_bytes() for name in INPUT_NAMES}


def _verified_inputs(repo: Path, record: Mapping) -> dict[str, bytes]:
    """The site list and take references, refused unless their bytes are the freeze's."""
    data = _input_bytes(repo)
    inputs = record.get("inputs") if isinstance(record, Mapping) else None
    for name, payload in data.items():
        entry = inputs.get(name) if isinstance(inputs, Mapping) else None
        expected = entry.get("sha256") if isinstance(entry, Mapping) else None
        digest = hashlib.sha256(payload).hexdigest()
        if not isinstance(expected, str) or digest != expected:
            raise ValueError(
                f"{name} sha256 {digest} is not the freeze record's {expected!r}")
    return data


def _rows(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def _load_sites(sites_bytes: bytes,
                references_bytes: bytes) -> tuple[dict[str, Mapping], dict[str, Mapping]]:
    sites = _rows(sites_bytes)
    references = _rows(references_bytes)
    site_by_id = freeze_calc.validate_take_references(sites, references)
    reference_by_id = {reference["site_id"]: reference for reference in references}
    return site_by_id, reference_by_id


def _manifest_of(path: Path, data: bytes) -> dict:
    """The take manifest in ``data``, decompressed when ``path`` names a gzipped file."""
    text = gzip.decompress(data) if Path(path).suffix == ".gz" else data
    return json.loads(text.decode("utf-8"))


def _require_manifest_bytes(model: str, data: bytes, record: Mapping) -> str:
    """The take manifest's digest, refused unless it is ``model``'s frozen one."""
    name = f"deliberate_decodes_{model}"
    inputs = record.get("inputs") if isinstance(record, Mapping) else None
    entry = inputs.get(name) if isinstance(inputs, Mapping) else None
    expected = entry.get("sha256") if isinstance(entry, Mapping) else None
    digest = hashlib.sha256(data).hexdigest()
    if not isinstance(expected, str) or digest != expected:
        raise ValueError(f"{name} sha256 {digest} is not the freeze record's {expected!r}")
    return digest


def _require_producer(model: str, producer: Mapping, record: Mapping) -> None:
    """Refuse a loaded producer that is not the freeze's ``model`` weights and decode."""
    pins = record.get("pins") if isinstance(record, Mapping) else None
    identity = producer.get("identity") if isinstance(producer, Mapping) else None
    if not isinstance(pins, Mapping) or not isinstance(identity, Mapping):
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
    decode = record.get("decode")
    expected_decode = decode.get("deliberate_takes") if isinstance(decode, Mapping) else None
    fingerprints = producer.get("fingerprints") if isinstance(producer, Mapping) else None
    checks = fingerprints.get("checks") if isinstance(fingerprints, Mapping) else None
    if not isinstance(expected_decode, Mapping) or not isinstance(checks, Mapping):
        raise ValueError(f"{model}'s producer records no checks fingerprint")
    if checks.get("mode") != expected_decode["mode"]:
        raise ValueError(
            f"{model} checks fingerprint mode {checks.get('mode')!r} is not the freeze's "
            f"{expected_decode['mode']!r}")
    for field in ("weights_dtype", "batch_size", "device_type", "autocast"):
        if checks.get(field) != expected_decode[field]:
            raise ValueError(
                f"{model} checks fingerprint {field} {checks.get(field)!r} is not the "
                f"freeze's {expected_decode[field]!r}")
    if checks.get("policy") != INFERENCE_POLICY:
        raise ValueError(
            f"{model} checks fingerprint policy {checks.get('policy')!r} is not "
            f"{INFERENCE_POLICY!r}")


def _provenance_path(out: Path) -> Path:
    """``<model>.take_margins.provenance.json`` beside ``<model>.take_margins.json``."""
    name = out.name[:-len(".json")] if out.name.endswith(".json") else out.name
    return out.with_name(f"{name}.provenance.json")


def _parents(model: str, producer: Mapping) -> list[dict]:
    if model == "base":
        return [lineage.base_parent(tlog_ident.BASE_REVISION)]
    return lineage.identity_parents({model: {"identity": dict(producer["identity"])}})


def _take_margins(decoder, *, manifest_path: Path, audio_dir: Path, sites_bytes: bytes,
                  references_bytes: bytes, manifest_bytes: bytes | None = None) -> dict:
    data = Path(manifest_path).read_bytes() if manifest_bytes is None else manifest_bytes
    manifest = _manifest_of(Path(manifest_path), data)
    items = manifest.get("items") if isinstance(manifest, Mapping) else None
    if not isinstance(items, list):
        raise ValueError(f"{manifest_path}: the take manifest holds no items")
    site_by_id, reference_by_id = _load_sites(sites_bytes, references_bytes)
    audio_dir = Path(audio_dir)
    wavs: list[str] = []
    margins: list[float] = []
    for item in items:
        name = item.get("audio_filename") if isinstance(item, Mapping) else None
        if not isinstance(name, str) or not name:
            raise ValueError(f"take {item.get('key') if isinstance(item, Mapping) else item!r} "
                             "records no audio_filename")
        site_id = item.get("site_id")
        if site_id not in site_by_id:
            raise ValueError(f"take {name} names site {site_id!r} not in the site list")
        site = site_by_id[site_id]
        reference = reference_by_id[site_id]
        path = audio_dir / name
        if not path.is_file():
            raise ValueError(f"take {name} is missing from {audio_dir}")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        expected_digest = item.get("wav_sha256")
        if digest != expected_digest:
            raise ValueError(
                f"take {name} has sha256 {digest}, not the take manifest's {expected_digest}")
        text = reference["reference"]
        starts = reference["word_offsets"]
        offsets = [*starts, len(text)]
        position = site["word_index"] - site["window_start"]
        if (isinstance(position, bool) or not isinstance(position, int)
                or not 0 <= position < len(starts)):
            raise ValueError(
                f"take {name}: site word position {position} is outside the reference")
        try:
            require_16_khz_mono_wav(data)
            samples = decode_take(data)
            posteriors = decoder.span_log_posteriors([samples])[0]
            margin = word_margins(posteriors, text, offsets)[position]
        except ValueError as error:
            raise ValueError(f"take {name} cannot be aligned: {error}") from error
        margins.append(measured_margin(name, position, float(margin)))
        wavs.append(expected_digest)
    return {"wav_sha256": wavs, "margins": margins}


def take_margins(decoder, *, manifest_path: Path, repo: Path, audio_dir: Path) -> dict:
    """The site-word margin of every take in ``manifest_path``, in manifest item order."""
    data = _input_bytes(Path(repo))
    return _take_margins(decoder, manifest_path=manifest_path, audio_dir=audio_dir,
                         sites_bytes=data["deliberate_sites"],
                         references_bytes=data["deliberate_take_references"])


def _artifact_bytes(artifact: Mapping) -> bytes:
    """``artifact`` as deterministic JSON; a non-finite margin is refused unwritten."""
    payload = json.dumps(dict(artifact), ensure_ascii=False, sort_keys=True, indent=1,
                          allow_nan=False) + "\n"
    return payload.encode("utf-8")


def write_take_margins(artifact: Mapping, path: Path) -> Path:
    """Write ``artifact`` as deterministic JSON; a non-finite margin is refused unwritten."""
    path = Path(path)
    write_bytes(path, _artifact_bytes(artifact))
    return path


def _provenance_manifest(*, model: str, producer: Mapping, manifest_path: Path,
                         manifest_digest: str, sites_path: Path, sites_digest: str,
                         references_path: Path, references_digest: str, artifact_path: Path,
                         artifact_digest: str, repo: Path) -> dict:
    """The eval provenance for the artifact, matching :func:`lineage.write_provenance`."""
    manifest = {
        "kind": "eval",
        "source": "deliberate_takes",
        "parents": [dict(parent) for parent in _parents(model, producer)],
        "data_slices": [
            {"producer": dict(producer)},
            {"input": f"deliberate_decodes_{model}", "path": str(Path(manifest_path)),
             "sha256": manifest_digest},
            {"input": "deliberate_sites", "path": str(sites_path),
             "sha256": sites_digest},
            {"input": "deliberate_take_references", "path": str(references_path),
             "sha256": references_digest},
        ],
        "label_files": [{"path": repo_relative(artifact_path, repo),
                         "sha256": artifact_digest}],
    }
    lineage.require_clean(manifest)
    return manifest


def _publish(source: Path, destination: Path, created: list[Path]) -> None:
    """Create ``destination`` from ``source`` without replacing an existing file."""
    os.link(source, destination)
    created.append(destination)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=MODELS,
                        help="the baseline whose take decode manifest is read")
    parser.add_argument("--manifest", type=Path, required=True,
                        help="the take decode manifest (gzipped or plain JSON)")
    parser.add_argument("--audio-dir", type=Path, required=True,
                        help="the directory holding the owner's kept WAVs")
    parser.add_argument("--out", type=Path, required=True,
                        help="where the take-margins JSON is written")
    parser.add_argument("--repo", type=Path, default=REPO_ROOT,
                        help="the checkout holding the committed sites and take references")
    args = parser.parse_args(argv)
    out = Path(args.out)
    expected_name = f"{args.model}.take_margins.json"
    if out.name != expected_name:
        raise ValueError(
            f"--out basename {out.name!r} is not {expected_name!r} for model {args.model!r}")
    provenance_path = _provenance_path(out)
    for path in (out, provenance_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(
                f"refusing to overwrite an existing take margins output: {path.name} ({path})")
    repo = Path(args.repo)
    record = freeze_guard._validated_freeze()
    data = _verified_inputs(repo, record)
    manifest_bytes = Path(args.manifest).read_bytes()
    manifest_digest = _require_manifest_bytes(args.model, manifest_bytes, record)
    revision = tlog_ident.BASE_REVISION if args.model == "base" else None
    decoder = take_decode.load_decoder(
        truth_baseline.DEFAULT_MODELS[args.model], revision=revision)
    producer = producer_record(args.model, decoder)
    _require_producer(args.model, producer, record)
    artifact = _take_margins(decoder, manifest_path=args.manifest, audio_dir=args.audio_dir,
                             sites_bytes=data["deliberate_sites"],
                             references_bytes=data["deliberate_take_references"],
                             manifest_bytes=manifest_bytes)
    artifact_bytes = _artifact_bytes(artifact)
    artifact_digest = hashlib.sha256(artifact_bytes).hexdigest()
    sites_path = repo / SPECS["deliberate_sites"]
    references_path = repo / SPECS["deliberate_take_references"]
    manifest = _provenance_manifest(
        model=args.model, producer=producer, manifest_path=Path(args.manifest),
        manifest_digest=manifest_digest, sites_path=sites_path,
        sites_digest=hashlib.sha256(data["deliberate_sites"]).hexdigest(),
        references_path=references_path,
        references_digest=hashlib.sha256(data["deliberate_take_references"]).hexdigest(),
        artifact_path=out, artifact_digest=artifact_digest, repo=repo)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".take_margins-", dir=out.parent) as scratch:
        staged = Path(scratch)
        staged_artifact = staged / out.name
        staged_provenance = staged / provenance_path.name
        staged_artifact.write_bytes(artifact_bytes)
        write_json(manifest, staged_provenance)
        created: list[Path] = []
        published = False
        try:
            _publish(staged_artifact, out, created)
            _publish(staged_provenance, provenance_path, created)
            published = True
        finally:
            if not published:
                for path in created:
                    path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
