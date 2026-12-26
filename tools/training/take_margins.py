"""The take-margins artifact for the deliberate-takes readout (#410, first PR; R2.6).

For one take decode manifest this writes ``{"wav_sha256": [...], "margins": [...]}``: two
parallel lists in the manifest's item order, each margin the finite margin of that take's
**site word**, scored against the site's single prescribed reference (``references.jsonl``),
drop takes included (the app grades every take against the mushaf).

A WAV that is not the manifest's, a site with no reference, a take that cannot be aligned or a
non-finite margin is a ``ValueError`` naming the take: no item is dropped or padded. ``main``
refuses an existing ``--out`` (the artifact is committed) and verifies the site list and take
references against the freeze record's digests before any decoder loads.

Usage (from ``tools/``)::

  python -m training.take_margins --model h448 \\
      --manifest tools/tadabur/deliberate_takes/decodes/h448/manifest.json.gz \\
      --audio-dir /path/to/wavs \\
      --out tools/tadabur/verdict_decodes/h448.take_margins.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from tadabur import tlog_ident
from tadabur.recording import decode_take, require_16_khz_mono_wav
from tadabur.tlog_index import write_bytes
from training import freeze_calc, freeze_guard, freeze_inputs, take_decode, truth_baseline
from training.confidence_dial import word_margins
from training.confidence_dial_fresh import read_manifest
from training.confidence_dial_sweep import measured_margin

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


def _take_margins(decoder, *, manifest_path: Path, audio_dir: Path, sites_bytes: bytes,
                  references_bytes: bytes) -> dict:
    manifest = read_manifest(Path(manifest_path))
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


def write_take_margins(artifact: Mapping, path: Path) -> Path:
    """Write ``artifact`` as deterministic JSON; a non-finite margin is refused unwritten."""
    path = Path(path)
    payload = json.dumps(dict(artifact), ensure_ascii=False, sort_keys=True, indent=1,
                          allow_nan=False) + "\n"
    write_bytes(path, payload.encode("utf-8"))
    return path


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
    if out.exists() or out.is_symlink():
        raise FileExistsError(
            f"refusing to overwrite an existing take margins output: {out.name} ({out})")
    repo = Path(args.repo)
    record = freeze_guard._validated_freeze()
    data = _verified_inputs(repo, record)
    revision = tlog_ident.BASE_REVISION if args.model == "base" else None
    decoder = take_decode.load_decoder(
        truth_baseline.DEFAULT_MODELS[args.model], revision=revision)
    artifact = _take_margins(decoder, manifest_path=args.manifest, audio_dir=args.audio_dir,
                             sites_bytes=data["deliberate_sites"],
                             references_bytes=data["deliberate_take_references"])
    write_take_margins(artifact, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
