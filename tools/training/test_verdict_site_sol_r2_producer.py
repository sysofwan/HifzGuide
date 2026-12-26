"""R2.11 (#348, PR 3a), written before the code: ``brief.md`` "R2.11" (the orchestrator's check on
the committed manifests). Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* **The real producer block** of a decode manifest is ``{model, model_ref, identity,
  fingerprints: {checks, posteriors}}`` (``confidence_dial_produce.producer_record``), for the
  committed look dial manifests and take manifests alike. The decode fingerprint the freeze binds
  is ``producer["fingerprints"]["checks"]``; it carries the freeze record's five fields plus the
  decoder's ``model`` and ``policy`` (the record keeps the five, ``freeze_calc.decode_section``),
  so the readout compares those five and ignores the two others. The identity is ``{hub_revision,
  model_ref}`` for base and ``{checkpoint_sha256, model_ref}`` for a checkpoint; against the
  header's model identity (``{revision}`` for base, ``{sha256, ...}`` for the rest) it is the
  revision / digest that must agree.
* **The seam.** ``verdict_readout.check_producer(model, producer, identity, record, decode_set,
  what)`` is what every confirm.1 and every non-frozen decode manifest goes through (Ship A's
  producer has its own form and its own check, unchanged). It returns nothing and raises
  ``ValueError`` naming ``identity`` or ``fingerprint``, or ``fingerprints`` for a block without
  that object.
* **The fixtures** (``verdict_readout_world.producer_block``) emit that shape for every synthetic
  confirm.1 and non-frozen manifest; the committed manifests' keys and value types are compared
  below.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json

import pytest

from training import verdict_readout
from training import verdict_readout_fixtures as fx
from training import verdict_readout_real_inputs as real
from training import verdict_readout_site_fixtures as sfx
from training import verdict_readout_world as world_module

MODELS = sfx.MODELS
RECORD = real.RECORD
#: (model, frozen input, the freeze's decode set) of the four committed base/h448 manifests.
COMMITTED = [("base", "dial_manifest_base_look", "fresh_look"),
             ("h448", "dial_manifest_h448_look", "fresh_look"),
             ("base", "deliberate_decodes_base", "deliberate_takes"),
             ("h448", "deliberate_decodes_h448", "deliberate_takes")]
TAU_FIELDS = ("tau_s", "reported_tau_s")


def committed_producer(name: str) -> dict:
    return json.loads(gzip.decompress(real.load_input(name)))["producer"]


def header_identity(model: str) -> dict:
    """The header's model identity for a baseline, from the freeze record's pins."""
    if model == "base":
        return {"revision": RECORD["pins"]["base_model"]["revision"]}
    return {"sha256": RECORD["pins"]["h448_sha256"]}


def shape(value):
    """Keys and value types, recursively."""
    if isinstance(value, dict):
        return {name: shape(item) for name, item in value.items()}
    return type(value).__name__


def without_tau(producer: dict) -> dict:
    """A producer's shape with labels_sukun's two tau_s fields (no committed example) removed."""
    producer = copy.deepcopy(producer)
    for fingerprint in producer["fingerprints"].values():
        for name in TAU_FIELDS:
            fingerprint.pop(name, None)
    return shape(producer)


def synthetic_world():
    data = sfx.Data()
    rec = sfx.record(data)
    sha = hashlib.sha256(fx.record_text(rec).encode("utf-8")).hexdigest()
    return data, rec, sfx.header(rec, sha)


# --- the fixtures have the committed shape ----------------------------------------------------


@pytest.mark.parametrize("model", MODELS)
def test_a_synthetic_confirm_1_producer_has_the_committed_producers_keys_and_types(model):
    data, rec, head = synthetic_world()
    got = world_module.World().manifest(
        model, head["models"][model]["identity"],
        sfx.fingerprint(rec, "flag_tashkeel", model, ""))["producer"]
    committed = committed_producer("dial_manifest_base_look" if model == "base"
                                   else "dial_manifest_h448_look")
    assert without_tau(got) == shape(committed)
    assert got["model"] == model
    if model == "labels_sukun":
        assert got["fingerprints"]["checks"]["tau_s"] == rec["tau_s"]["value"]
        assert got["fingerprints"]["checks"]["reported_tau_s"] == list(rec["tau_s"]["reported"])


def test_every_synthetic_non_frozen_manifest_has_the_committed_producers_keys_and_types():
    data, rec, head = synthetic_world()
    seen = {}

    def capture(kind, model, manifest):
        seen[(kind, model)] = manifest["producer"]

    sfx.Manifests(data, rec, head, producer_edit=capture)
    seen = {key: producer for key, producer in seen.items() if key[0] != "ship_a"}
    assert {kind for kind, _ in seen} >= {"look_words", "takes", "plants"}
    for (kind, model), producer in seen.items():
        committed = committed_producer("dial_manifest_base_look" if model == "base"
                                       else "dial_manifest_h448_look")
        assert without_tau(producer) == shape(committed), (kind, model)


# --- the readout's fingerprint and identity check on the committed manifests ------------------


@pytest.mark.parametrize(("model", "name", "decode_set"), COMMITTED)
def test_the_check_accepts_the_committed_manifests_producer_blocks(model, name, decode_set):
    producer = committed_producer(name)
    verdict_readout.check_producer(model, producer, header_identity(model), RECORD,
                                   decode_set, name)


@pytest.mark.parametrize(("model", "name", "decode_set"), COMMITTED)
def test_the_check_refuses_a_committed_block_of_another_engine(model, name, decode_set):
    producer = committed_producer(name)
    producer["fingerprints"]["checks"]["mode"] = "wrong-engine"
    with pytest.raises(ValueError, match="fingerprint"):
        verdict_readout.check_producer(model, producer, header_identity(model), RECORD,
                                       decode_set, name)


@pytest.mark.parametrize(("model", "name", "decode_set"), COMMITTED)
def test_the_check_refuses_a_committed_block_of_another_model(model, name, decode_set):
    producer = committed_producer(name)
    other = {"base": "h448", "h448": "base"}[model]
    with pytest.raises(ValueError, match="identity"):
        verdict_readout.check_producer(model, producer, header_identity(other), RECORD,
                                       decode_set, name)


@pytest.mark.parametrize(("model", "name", "decode_set"), COMMITTED[:2])
def test_the_check_refuses_a_block_with_the_old_single_fingerprint(model, name, decode_set):
    producer = committed_producer(name)
    old = {"identity": producer["identity"], "fingerprint": producer["fingerprints"]["checks"]}
    with pytest.raises(ValueError, match="fingerprints"):
        verdict_readout.check_producer(model, old, header_identity(model), RECORD,
                                       decode_set, name)


@pytest.mark.parametrize("missing", ["checks", "posteriors"])
def test_the_check_refuses_a_block_without_the_checks_or_posteriors_fingerprint(missing):
    producer = committed_producer("dial_manifest_base_look")
    del producer["fingerprints"][missing]
    with pytest.raises(ValueError, match="fingerprints"):
        verdict_readout.check_producer("base", producer, header_identity("base"), RECORD,
                                       "fresh_look", "the base look manifest")


# --- and the whole readout reads the new shape ------------------------------------------------


def test_a_confirm_1_manifest_with_the_old_single_fingerprint_is_refused(tmp_path):
    def old_shape(manifests):
        for manifest in manifests.values():
            producer = manifest["producer"]
            manifest["producer"] = {"identity": producer["identity"],
                                    "fingerprint": producer["fingerprints"]["checks"]}

    with pytest.raises(ValueError, match="fingerprints"):
        sfx.readout(tmp_path, manifest_edit=old_shape)
