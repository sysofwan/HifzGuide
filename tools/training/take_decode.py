"""Decode the owner's kept deliberate takes with base or h448 (#409).

This is the one producer of the deliberate-takes decode manifests: base and h448 now, and the
clean-tlog arms later (#410) through the same decoder loader. It reads the committed site list,
take log and take references under ``repo`` at the paths of
:data:`training.freeze_inputs.INPUT_SPECS`, checks every kept WAV's digest against the take log
before any decoding, decodes the **whole** WAV untrimmed with the app's checks, and writes the
model's manifest and provenance where the freeze generator reads them::

  tools/tadabur/deliberate_takes/decodes/<model>/manifest.json.gz
  tools/tadabur/deliberate_takes/decodes/<model>/provenance.json

An existing manifest or provenance is never overwritten. The WAVs are the owner's voice and
never live in git: pass their directory with ``--audio-dir``.

Usage (from ``tools/``, on the GPU box)::

  python -m training.take_decode --audio-dir /root/scratch/issue-409-take-decode/audio
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

from tadabur import deliberate_takes, tlog_ident
from tadabur.recording import decode_take, require_16_khz_mono_wav
from tadabur.tlog_index import read_jsonl, sha256_file
from training import confidence_dial_fresh, freeze_calc, freeze_inputs, truth_baseline
from training.confidence_dial_produce import producer_record
from training.decoding import Decoder
from training import lineage

REPO_ROOT = Path(__file__).resolve().parents[2]
SPECS = {spec.name: spec.path for spec in freeze_inputs.INPUT_SPECS}
MODELS = ("base", "h448")
_MANIFEST = "deliberate_decodes_{model}"
_PROVENANCE = "deliberate_decodes_provenance_{model}"


def load_decoder(model_ref, *, device: str = "cuda", weights_dtype: str = "bf16",
                 batch_size: int = 1, revision: str | None = None):
    """Load a decoder for the deliberate-takes evaluation set; the freeze guard runs first."""
    return Decoder.load(
        model_ref, device, weights_dtype=weights_dtype, batch_size=batch_size,
        revision=revision, evaluation_set="deliberate_takes")


def _path(repo: Path, name: str) -> Path:
    return Path(repo) / SPECS[name]


def _outputs(repo: Path, model: str) -> tuple[Path, Path]:
    return _path(repo, _MANIFEST.format(model=model)), _path(repo, _PROVENANCE.format(model=model))


def _key(row: Mapping) -> str:
    return f"{row['site_id']}#{row['intent']}#{row['take_n']}"


def _kept(repo: Path) -> list[Mapping]:
    rows = freeze_calc.read_take_log(_path(repo, "deliberate_take_log"))
    freeze_calc.kept_take_intents(rows)
    return sorted(deliberate_takes.kept_rows(rows), key=_key)


def _site_map(repo: Path, kept: Sequence[Mapping]) -> dict[str, Mapping]:
    sites = read_jsonl(_path(repo, "deliberate_sites"))
    references = read_jsonl(_path(repo, "deliberate_take_references"))
    site_by_id = freeze_calc.validate_take_references(sites, references)
    for row in kept:
        if row["site_id"] not in site_by_id:
            raise ValueError(
                f"kept take {row['audio_filename']} names site {row['site_id']} not in the "
                "site list")
    return site_by_id


def _check_outputs(paths: Sequence[Path]) -> None:
    for path in paths:
        if path.exists():
            raise FileExistsError(f"refusing to overwrite an existing take decode output: "
                                  f"{path.name} ({path})")


def _check_audio(kept: Sequence[Mapping], audio_dir: Path) -> None:
    for row in kept:
        name = row["audio_filename"]
        path = Path(audio_dir) / name
        if not path.is_file():
            raise ValueError(f"kept take {name} is missing from {audio_dir}")
        digest = sha256_file(path)
        if digest != row["sha256"]:
            raise ValueError(
                f"kept take {name} has sha256 {digest}, not the take log's {row['sha256']}")


def _decode(decoder, kept: Sequence[Mapping], sites: Mapping[str, Mapping],
            audio_dir: Path) -> list[dict]:
    items = []
    for row in kept:
        name = row["audio_filename"]
        data = (Path(audio_dir) / name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != row["sha256"]:
            raise ValueError(
                f"kept take {name} changed after its digest check: sha256 {digest}, "
                f"not the take log's {row['sha256']}")
        site = sites[row["site_id"]]
        require_16_khz_mono_wav(data)
        samples = decode_take(data)
        items.append({
            "key": _key(row),
            "site_id": row["site_id"],
            "intent": row["intent"],
            "take_n": row["take_n"],
            "audio_filename": name,
            "wav_sha256": digest,
            "audio_samples": int(len(samples)),
            "surah": site["surah"],
            "ayah": site["ayah"],
            "window_start": site["window_start"],
            "window_end": site["window_end"],
            "checks": decoder.app_checks(samples),
        })
    return items


def _parents(model: str, identity: Mapping) -> list[dict]:
    if model == "base":
        return [lineage.base_parent(tlog_ident.BASE_REVISION)]
    return lineage.identity_parents({model: {"identity": dict(identity)}})


def _require_pinned_identity(model: str, identity: Mapping) -> None:
    if model == "base":
        key, pin = "hub_revision", tlog_ident.BASE_REVISION
    else:
        key, pin = "checkpoint_sha256", freeze_calc._signed("pins.h448_sha256")
    if identity.get(key) != pin:
        raise ValueError(
            f"the {model} decoder resolved to {key} {identity.get(key)!r}, not the pinned {pin}")


def decode_takes(model: str, decoder, *, repo: Path, audio_dir: Path) -> None:
    """Decode the kept takes with ``decoder`` and write ``model``'s manifest and provenance."""
    if model not in MODELS:
        raise ValueError(f"a take decode names base or h448, not {model!r}")
    repo, audio_dir = Path(repo), Path(audio_dir)
    manifest_path, provenance_path = _outputs(repo, model)
    _check_outputs((manifest_path, provenance_path))

    sites_path = _path(repo, "deliberate_sites")
    takes_path = _path(repo, "deliberate_take_log")
    references_path = _path(repo, "deliberate_take_references")
    kept = _kept(repo)
    sites = _site_map(repo, kept)
    _check_audio(kept, audio_dir)

    producer = producer_record(model, decoder)
    identity = producer["identity"]
    _require_pinned_identity(model, identity)

    take_log_sha256 = sha256_file(takes_path)
    site_list_sha256 = sha256_file(sites_path)
    references_sha256 = sha256_file(references_path)
    items = _decode(decoder, kept, sites, audio_dir)
    manifest = {
        "producer": producer,
        "frame": {
            "source": "deliberate_takes",
            "takes": len(items),
            "take_log_sha256": take_log_sha256,
            "site_list_sha256": site_list_sha256,
            "references_sha256": references_sha256,
        },
        "items": items,
    }
    confidence_dial_fresh.write_manifest(manifest, manifest_path)
    lineage.write_provenance(
        manifest_path.parent,
        kind="eval",
        source="deliberate_takes",
        parents=_parents(model, identity),
        data_slices=(
            {"input": "sites", "sha256": site_list_sha256},
            {"input": "takes", "sha256": take_log_sha256, "kept_takes": len(kept)},
            {"input": "references", "sha256": references_sha256},
        ),
        label_files=(manifest_path,),
        repo=repo,
    )


def _preflight(repo: Path, audio_dir: Path, models: Sequence[str]) -> None:
    kept = _kept(repo)
    _site_map(repo, kept)
    _check_audio(kept, audio_dir)
    _check_outputs([path for model in models for path in _outputs(repo, model)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--repo", type=Path, default=REPO_ROOT,
                        help="the checkout holding the site list, take log and references")
    parser.add_argument("--audio-dir", type=Path, required=True,
                        help="the directory holding the owner's kept WAVs")
    parser.add_argument("--model", action="append", choices=MODELS, default=None,
                        help="the model(s) to decode, in order (default: base then h448)")
    args = parser.parse_args(argv)
    models = list(args.model) if args.model else list(MODELS)
    repo = Path(args.repo)

    _preflight(repo, Path(args.audio_dir), models)
    for model in models:
        ref = truth_baseline.DEFAULT_MODELS[model]
        revision = tlog_ident.BASE_REVISION if model == "base" else None
        decoder = load_decoder(ref, revision=revision)
        decode_takes(model, decoder, repo=repo, audio_dir=Path(args.audio_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
