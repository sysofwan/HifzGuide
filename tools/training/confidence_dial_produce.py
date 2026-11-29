"""Produce and check the confidence dial's manifest (#338): audio in, measured margins out.

The sweep (:mod:`training.confidence_dial_sweep`) grades precomputed checks and margins, so the
manifest it reads must say which weights and decode protocol produced them. This module is both
ends of that contract:

* :func:`produce` decodes each item once through a :class:`training.decoding.Decoder` -- the
  app's checks (:meth:`~training.decoding.Decoder.app_checks`) and the item's whole-span
  log-posteriors (:meth:`~training.decoding.Decoder.span_log_posteriors`) that
  :func:`training.confidence_dial.word_margins` turns into per-word margins -- and writes the
  producer record beside them: the baseline's canonical reference, its weights identity (a
  checkpoint's SHA-256 or the hub commit the load resolved to) and both decode fingerprints.
* :func:`require_producer` is the grading boundary: the runner refuses a manifest with no
  producer, one produced by another baseline, or one whose reference, weights identity or
  fingerprints do not match the model asked for. Without it a base decode could be reported as
  ``h448`` and nothing downstream could tell.

Only the two clean baselines are produced (:data:`training.confidence_dial_sweep.BASELINE_MODELS`),
their canonical references being :data:`training.truth_baseline.DEFAULT_MODELS`. The fresh-look
carve (#337) that supplies the real audio does not exist yet; :func:`produce` is what it calls.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from training import truth_baseline
from training.confidence_dial import word_margins
from training.confidence_dial_sweep import WordLabel, measured_margin, require_baseline_model
from training.decoding import APP_CHECKS, SPANS, DecodeFingerprint
from training.truth_baseline import model_identity

#: A SHA-256 as the manifests and reports write it.
_DIGEST = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class AudioItem:
    """One slice item's audio and the reference it reads.

    ``samples`` is the item at 16 kHz mono, the one span both the checks and the margins are
    decoded from; ``reference`` and ``offsets`` are the same reference
    :func:`training.confidence_dial.word_margins` takes (the sukun-stripped phoneme text and
    its word boundaries).
    """

    key: str
    surah: int
    ayah: int
    start_word: int
    samples: np.ndarray
    reference: str
    offsets: tuple[int, ...]
    labels: tuple[WordLabel, ...] = ()


def baseline_ref(model: str) -> str:
    """The canonical reference :data:`training.truth_baseline.DEFAULT_MODELS` binds ``model`` to."""
    return truth_baseline.DEFAULT_MODELS[require_baseline_model(model)]


def _audio_digest(samples: np.ndarray) -> str:
    """The samples' SHA-256, as the decodes' ``clean_sha256`` records them."""
    return hashlib.sha256(np.ascontiguousarray(samples, dtype=np.float32).tobytes()).hexdigest()


def _produced_item(decoder, source: AudioItem) -> dict:
    """One item's checks, per-word margins, labels and audio provenance."""
    checks = decoder.app_checks(source.samples)
    posteriors = decoder.span_log_posteriors([source.samples])[0]
    margins = word_margins(posteriors, source.reference, source.offsets)
    return {
        "key": source.key,
        "surah": source.surah,
        "ayah": source.ayah,
        "start_word": source.start_word,
        "checks": checks,
        "margins": {
            str(word): measured_margin(source.key, word, float(margin))
            for word, margin in enumerate(margins, 1)
        },
        "labels": [
            {"word": label.word, "label": label.label, "source": label.source,
             "weight": label.weight}
            for label in source.labels
        ],
        "audio_sha256": _audio_digest(source.samples),
        "audio_samples": int(source.samples.size),
    }


def produce(sources: Sequence[AudioItem], *, model: str, decoder) -> dict:
    """The manifest for ``sources`` decoded at ``model``, with the producer record.

    ``decoder`` must be the baseline loaded from :func:`baseline_ref` for ``model``; a decoder
    loaded from another reference is refused before its decode is trusted.
    """
    ref = baseline_ref(model)
    loaded = str(decoder.model_ref)
    if loaded != ref and not loaded.startswith(f"{ref}@"):
        raise ValueError(
            f"{model} reads {ref!r}, but this decoder was loaded from {loaded!r}; "
            "the dial measures only the clean baselines"
        )
    return {
        "producer": {
            "model": model,
            "model_ref": ref,
            "identity": model_identity(ref, decoder),
            "fingerprints": {
                "checks": decoder.fingerprint(APP_CHECKS).as_dict(),
                "posteriors": decoder.fingerprint(SPANS).as_dict(),
            },
        },
        "items": [_produced_item(decoder, source) for source in sources],
    }


def require_producer(manifest: Mapping, model: str) -> dict:
    """The manifest's producer record, refused unless it is ``model``'s measured decode.

    Refuses a missing producer, another baseline's record, a reference or weights identity that
    is not that baseline's, fingerprints of another model or decode mode, and an item with no
    audio digest. Called before anything is graded, so no table can be written from weights the
    report does not name.
    """
    ref = baseline_ref(model)
    producer = manifest.get("producer")
    if not isinstance(producer, Mapping):
        raise ValueError(
            "the manifest records no producer, so its measurements have no weights or decode "
            "protocol; produce it with training.confidence_dial_produce"
        )
    if producer.get("model") != model:
        raise ValueError(
            f"the manifest was produced by {producer.get('model')!r}, not {model!r}: refusing "
            "to report one baseline's measurements as another's"
        )
    if producer.get("model_ref") != ref:
        raise ValueError(
            f"{model}'s measurements come from {ref!r}, not {producer.get('model_ref')!r}"
        )
    identity = producer.get("identity")
    if not isinstance(identity, Mapping) or identity.get("model_ref") != ref:
        raise ValueError(f"the manifest's producer records no identity of {ref!r}")
    if bool(identity.get("checkpoint_sha256")) == bool(identity.get("hub_revision")):
        raise ValueError(
            f"the manifest's producer records neither, or both, of a checkpoint SHA-256 and a "
            f"hub revision for {ref!r}"
        )
    fingerprints = producer.get("fingerprints")
    if not isinstance(fingerprints, Mapping):
        raise ValueError("the manifest's producer records no decode fingerprints")
    for key, mode in (("checks", APP_CHECKS), ("posteriors", SPANS)):
        fingerprint = DecodeFingerprint.from_dict(
            fingerprints.get(key), f"the manifest's {key} producer")
        if fingerprint.model != ref:
            raise ValueError(
                f"the manifest's {key} producer decodes {fingerprint.model!r}, not {ref!r}")
        if fingerprint.mode != mode:
            raise ValueError(
                f"the manifest's {key} producer records mode {fingerprint.mode!r}, not {mode!r}")
    for entry in manifest.get("items", ()):
        if not _DIGEST.fullmatch(str(entry.get("audio_sha256"))):
            raise ValueError(
                f"{entry.get('key')!r} records no audio SHA-256, so its margins have no audio "
                "provenance; produce the manifest with training.confidence_dial_produce"
            )
    return dict(producer)
