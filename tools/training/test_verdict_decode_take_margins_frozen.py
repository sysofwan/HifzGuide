"""Sol r1 R1.4: take margins are bound to the selected model's frozen manifest and producer, locked.

``take_margins.main --model M --manifest X --out Y`` must produce the margins of model ``M``'s
decode and say so. The two frozen take manifests hold the same 350 ordered WAV digests, so a
swapped manifest would otherwise pass the readout's parallel-list check unnoticed.

* The manifest's **bytes** must equal ``record["inputs"]["deliberate_decodes_<model>"]["sha256"]``
  (``ValueError`` naming ``deliberate_decodes_<model>``), before a decoder loads.
* The loaded decoder's producer (``confidence_dial_produce.producer_record``) must match the
  freeze: base's ``hub_revision`` is ``pins.base_model.revision``, h448's ``checkpoint_sha256``
  is ``pins.h448_sha256`` (``ValueError`` naming ``revision`` / ``h448_sha256``), and the checks
  fingerprint carries ``decode.deliberate_takes``' mode and settings (``ValueError`` naming the
  field, e.g. ``weights_dtype``). This is checked after the load and before any take is scored.
* Beside ``<model>.take_margins.json`` goes ``provenance.<model>.take_margins.json``
  (named so the lineage guard's ``provenance*.json`` scan covers it; ``lineage.write_provenance``, ``kind`` ``eval``): the model's parents as
  ``take_decode`` records them, the artifact in ``label_files`` and, in ``data_slices``, the
  producer record, the take manifest, the sites and the references with their digests. The
  artifact itself keeps exactly its two keys. A refusal leaves neither file; an existing
  provenance is refused before a load like an existing artifact.
* Real committed shapes: the two frozen take manifests' digests are the record's, and their
  producers carry the fingerprint ``decode.deliberate_takes`` names; swapping them is refused
  with the real record and the real sites and references.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from tadabur import tlog_ident
from training import freeze_guard, lineage, take_decode, take_margins
from training.confidence_dial_produce import producer_record
from training.decoding import APP_CHECKS, INFERENCE_POLICY
from training.test_verdict_decode_take_margins import (
    SPECS,
    Baseline,
    World,
    frozen_record,
    stage_h448,
)

REPO = Path(__file__).resolve().parents[2]
TAKES = REPO / "tools" / "tadabur" / "deliberate_takes" / "decodes"
FIELDS = ("autocast", "batch_size", "device_type", "weights_dtype")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _real_record() -> dict:
    return json.loads(Path(freeze_guard.FREEZE_RECORD).read_text(encoding="utf-8"))


class Frozen:
    """``main`` for one model over the synthetic world; the freeze is the real record's."""

    def __init__(self, tmp_path: Path, monkeypatch, model: str, **decoder_options):
        self.world, self.model = World(tmp_path), model
        self.record = frozen_record(self.world, model, h448_sha256=stage_h448(tmp_path, monkeypatch))
        self.scored: list = []
        self.loads: list = []
        self.decoder_options = decoder_options
        monkeypatch.setattr(freeze_guard, "_validated_freeze", lambda: self.record)
        monkeypatch.setattr(take_decode, "load_decoder", self._load)
        self.out = tmp_path / "out" / f"{model}.take_margins.json"
        self.provenance = self.out.with_name(f"provenance.{model}.take_margins.json")

    def _load(self, model_ref, **kwargs):
        self.loads.append(model_ref)
        return Baseline(self.model, self.world.posteriors, score_log=self.scored,
                        **self.decoder_options)

    def main(self, *, manifest: Path | None = None) -> int:
        return take_margins.main([
            "--model", self.model, "--manifest", str(manifest or self.world.manifest),
            "--audio-dir", str(self.world.audio), "--repo", str(self.world.repo),
            "--out", str(self.out)])

    def nothing_written(self) -> bool:
        return not self.out.exists() and not self.provenance.exists()


@pytest.fixture(params=["base", "h448"])
def frozen(request, tmp_path, monkeypatch) -> Frozen:
    return Frozen(tmp_path, monkeypatch, request.param)


# --- the manifest is the model's frozen one ---------------------------------------------------------
def test_another_models_manifest_is_refused_before_a_load(frozen, tmp_path):
    other = tmp_path / "other-model-manifest.json.gz"
    other.write_bytes(gzip.compress(json.dumps(
        {"producer": {}, "items": frozen.world.items[::-1]}).encode("utf-8")))
    with pytest.raises(ValueError, match=f"deliberate_decodes_{frozen.model}"):
        frozen.main(manifest=other)
    assert frozen.loads == [] and frozen.nothing_written()


# --- the loaded producer is the frozen one ----------------------------------------------------------
def test_a_base_decoder_at_another_revision_is_refused_before_any_take_is_scored(
        tmp_path, monkeypatch):
    frozen = Frozen(tmp_path, monkeypatch, "base", revision="f" * 40)
    with pytest.raises(ValueError, match="revision"):
        frozen.main()
    assert frozen.scored == [] and frozen.nothing_written()


def test_an_h448_decoder_that_is_not_the_frozen_checkpoint_is_refused(tmp_path, monkeypatch):
    frozen = Frozen(tmp_path, monkeypatch, "h448")
    frozen.record["pins"]["h448_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="h448_sha256"):
        frozen.main()
    assert frozen.scored == [] and frozen.nothing_written()


def test_a_decoder_with_another_fingerprint_is_refused_before_any_take_is_scored(
        tmp_path, monkeypatch):
    frozen = Frozen(tmp_path, monkeypatch, "h448", dtype="fp32")
    with pytest.raises(ValueError, match="weights_dtype"):
        frozen.main()
    assert frozen.scored == [] and frozen.nothing_written()


# --- the provenance beside the artifact -------------------------------------------------------------
def test_the_sidecars_name_is_one_the_lineage_guard_scans(frozen):
    from training import test_lineage_guard

    frozen.main()
    assert frozen.provenance.is_file()
    assert test_lineage_guard.is_manifest(str(frozen.provenance))


def _slices(path: Path) -> list[dict]:
    provenance = json.loads(path.read_text(encoding="utf-8"))
    return [entry for entry in provenance["data_slices"] if isinstance(entry, dict)]


def test_the_artifact_keeps_two_keys_and_a_provenance_binds_producer_inputs_and_artifact(frozen):
    frozen.main()
    assert set(json.loads(frozen.out.read_text(encoding="utf-8"))) == {"wav_sha256", "margins"}
    provenance = json.loads(frozen.provenance.read_text(encoding="utf-8"))
    assert provenance["kind"] == "eval"
    assert {entry["sha256"] for entry in provenance["label_files"]} == {
        _sha(frozen.out.read_bytes())}
    assert any(Path(entry["path"]).name == frozen.out.name for entry in provenance["label_files"])

    decoder = Baseline(frozen.model, frozen.world.posteriors)
    producer = json.loads(json.dumps(producer_record(frozen.model, decoder)))
    slices = _slices(frozen.provenance)
    assert any(entry.get("producer") == producer for entry in slices)
    digests = {entry.get("sha256") for entry in slices}
    assert {_sha(frozen.world.manifest.read_bytes()),
            *(_sha((frozen.world.repo / SPECS[name]).read_bytes())
              for name in ("deliberate_sites", "deliberate_take_references"))} <= digests
    if frozen.model == "base":
        assert provenance["parents"] == [lineage.base_parent(tlog_ident.BASE_REVISION)]
    else:
        assert provenance["parents"] == lineage.identity_parents(
            {"h448": {"identity": producer["identity"]}})


def test_an_existing_provenance_is_refused_before_a_load(frozen):
    frozen.provenance.parent.mkdir(parents=True)
    frozen.provenance.write_bytes(b"committed provenance")
    with pytest.raises(FileExistsError, match=frozen.provenance.name):
        frozen.main()
    assert frozen.loads == [] and not frozen.out.exists()
    assert frozen.provenance.read_bytes() == b"committed provenance"


# --- the real committed shapes ----------------------------------------------------------------------
@pytest.mark.parametrize("model", ["base", "h448"])
def test_the_frozen_manifests_are_the_records_and_carry_the_frozen_fingerprint(model):
    record = _real_record()
    data = (TAKES / model / "manifest.json.gz").read_bytes()
    assert _sha(data) == record["inputs"][f"deliberate_decodes_{model}"]["sha256"]
    checks = json.loads(gzip.decompress(data))["producer"]["fingerprints"]["checks"]
    expected = record["decode"]["deliberate_takes"]
    assert checks["mode"] == expected["mode"] == APP_CHECKS
    assert {field: checks[field] for field in FIELDS} == {field: expected[field] for field in FIELDS}
    assert checks["policy"] == INFERENCE_POLICY


def test_the_two_real_manifests_cannot_be_swapped(tmp_path, monkeypatch):
    """The real record, sites and references; base's request over h448's frozen manifest."""
    record = _real_record()
    monkeypatch.setattr(freeze_guard, "_validated_freeze", lambda: record)
    loads: list = []
    monkeypatch.setattr(take_decode, "load_decoder",
                        lambda *args, **kwargs: loads.append(args))
    out = tmp_path / "out" / "base.take_margins.json"
    with pytest.raises(ValueError, match="deliberate_decodes_base"):
        take_margins.main(["--model", "base", "--manifest",
                           str(TAKES / "h448" / "manifest.json.gz"),
                           "--audio-dir", str(tmp_path), "--out", str(out)])
    assert loads == [] and not out.exists()
