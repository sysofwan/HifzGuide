"""Produce and check the confidence dial's manifest (#338): audio in, measured margins out.

The sweep (:mod:`training.confidence_dial_sweep`) grades precomputed checks and margins, so the
manifest it reads must say which weights and decode protocol produced them. This module is both
ends of that contract:

* :func:`produce` decodes each item once through a :class:`training.decoding.Decoder` -- the
  app's checks (:meth:`~training.decoding.Decoder.app_checks`) and the item's whole-span
  log-posteriors (:meth:`~training.decoding.Decoder.span_log_posteriors`) that
  :func:`training.confidence_dial.word_margins` turns into per-word margins -- and writes the
  producer record beside them: the baseline's canonical reference, its weights identity (a
  checkpoint's SHA-256 or the hub commit the load resolved to), both decode fingerprints, and,
  for a revision-pinned checkpoint load, the feature extractor's ``feature_revision``.
* :func:`require_producer` is the grading boundary: the runner refuses a manifest with no
  producer, one produced by another baseline, or one whose reference, weights identity,
  revision or fingerprints do not match the model asked for. Without it a base decode could be
  reported as ``h448`` and nothing downstream could tell.

Only the two clean baselines are produced (:data:`training.confidence_dial_sweep.BASELINE_MODELS`),
their canonical references being :data:`training.truth_baseline.DEFAULT_MODELS`. The fresh-look
carve (#337) that supplies the real audio does not exist yet; :func:`produce` is what it calls.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from training import truth_baseline
from training.confidence_dial import word_margins
from training.confidence_dial_sweep import WordLabel, measured_margin, require_baseline_model
from training.decoding import APP_CHECKS, INFERENCE_POLICY, SPANS, DecodeFingerprint
from training.truth_baseline import model_identity

#: A SHA-256 as the manifests and reports write it.
_DIGEST = re.compile(r"[0-9a-f]{64}")
#: A hub commit as ``model_identity`` resolves it.
_HUB_REVISION = re.compile(r"[0-9a-f]{40}")
#: The fingerprint fields a single decoder's checks and posteriors passes must share.
_SHARED = ("model", "weights_dtype", "batch_size", "device_type", "autocast", "policy")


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
    #: The fresh slice's frozen ``gating`` stratum (#338 phase 1): the subset the page reports
    #: beside the whole frame. The sweep groups on it; it never changes a decode.
    gating: bool = False


def baseline_ref(model: str) -> str:
    """The canonical reference :data:`training.truth_baseline.DEFAULT_MODELS` binds ``model`` to."""
    return truth_baseline.DEFAULT_MODELS[require_baseline_model(model)]


def _is_hub(ref: str) -> bool:
    """A hub reference, as opposed to a checkpoint's path."""
    return not Path(ref).is_absolute()


def _resolved_pin(name: str, ref: str, *, what: str) -> str | None:
    """The revision ``name`` pins ``ref`` to (``ref@revision``), or None for the bare reference.

    Both loader paths can pin: a hub load fetches its weights at the revision, a checkpoint load
    fetches its teacher feature extractor at it (``Decoder.load`` records both as
    ``<ref>@<revision>``). Any other name is another model and is refused, so a pinned load keeps
    its evidence rather than having the pin silently stripped.
    """
    if name == ref:
        return None
    if name.startswith(f"{ref}@"):
        revision = name[len(ref) + 1:]
        if not revision or revision != revision.strip():
            raise ValueError(f"{what} records an empty or padded revision pin {revision!r}")
        return revision
    raise ValueError(f"{what} decodes {name!r}, not {ref!r}")


def _require_identity(ref: str, identity) -> None:
    """Refuse an identity that is not ``ref``'s immutable weights record of the right kind.

    A hub model is its resolved commit (the revision ``Decoder.load`` fetched); a checkpoint is
    its SHA-256. Exactly one applies, so a digest-shaped string on a hub baseline is not a hub
    revision and is refused rather than trusted for being non-empty.
    """
    if not isinstance(identity, Mapping) or identity.get("model_ref") != ref:
        raise ValueError(f"the producer records no identity of {ref!r}")
    if _is_hub(ref):
        revision = identity.get("hub_revision")
        if "checkpoint_sha256" in identity or not _HUB_REVISION.fullmatch(str(revision)):
            raise ValueError(
                f"hub model {ref!r} must record its resolved 40-character commit as "
                f"hub_revision, got {dict(identity)!r}")
    else:
        digest = identity.get("checkpoint_sha256")
        if "hub_revision" in identity or not _DIGEST.fullmatch(str(digest)):
            raise ValueError(
                f"checkpoint {ref!r} must record its SHA-256 as checkpoint_sha256, "
                f"got {dict(identity)!r}")


def _audio_digest(samples: np.ndarray) -> str:
    """The samples' SHA-256, as the decodes' ``clean_sha256`` records them."""
    return hashlib.sha256(np.ascontiguousarray(samples, dtype=np.float32).tobytes()).hexdigest()


def produced_item(decoder, source: AudioItem) -> dict:
    """One item's checks, per-word margins, labels, gating flag and audio provenance.

    :func:`produce` calls this for every source; the fresh-look carve also calls it directly,
    because it streams audio shard by shard and cannot hold every item's samples at once.
    """
    checks = decoder.app_checks(source.samples)
    posteriors = decoder.span_log_posteriors([source.samples])[0]
    margins = word_margins(posteriors, source.reference, source.offsets)
    return {
        "key": source.key,
        "surah": source.surah,
        "ayah": source.ayah,
        "start_word": source.start_word,
        "gating": bool(source.gating),
        "checks": checks,
        "margins": {
            str(word): measured_margin(source.key, word, float(margin))
            for word, margin in enumerate(margins, source.start_word)
        },
        "labels": [
            {"word": label.word, "label": label.label, "source": label.source,
             "weight": label.weight}
            for label in source.labels
        ],
        "audio_sha256": _audio_digest(source.samples),
        "audio_samples": int(source.samples.size),
    }


def producer_record(model: str, decoder) -> dict:
    """The checked producer record for ``model``'s decoder (see :func:`produce`).

    Split out so a streaming producer computes the record -- including the checkpoint's
    SHA-256 -- once per model rather than once per item.
    """
    ref = baseline_ref(model)
    loaded = str(decoder.model_ref)
    pin = _resolved_pin(loaded, ref, what=f"{model}'s decoder")
    identity = model_identity(ref, decoder)
    _require_identity(ref, identity)
    producer = {
        "model": model,
        "model_ref": ref,
        "identity": identity,
        "fingerprints": {
            "checks": decoder.fingerprint(APP_CHECKS).as_dict(),
            "posteriors": decoder.fingerprint(SPANS).as_dict(),
        },
    }
    if _is_hub(ref):
        # the pin is the weights revision too, and the identity records that same commit
        if pin is not None and pin != identity["hub_revision"]:
            raise ValueError(
                f"{model} is pinned to {pin!r}, but the load resolved {identity['hub_revision']!r}"
                "; pin the resolved commit so the pin and the identity are the same revision"
            )
    elif pin is not None:
        # the checkpoint's weights are its SHA-256; the pin is only its feature extractor's
        producer["feature_revision"] = pin
    return producer


def produce(sources: Sequence[AudioItem], *, model: str, decoder) -> dict:
    """The manifest for ``sources`` decoded at ``model``, with the producer record.

    ``decoder`` must be the baseline loaded from :func:`baseline_ref` for ``model``, optionally
    revision-pinned as ``<ref>@<commit>``; a decoder loaded from another reference, or pinned to
    something other than the commit it resolved, is refused before its decode is trusted.
    """
    return {"producer": producer_record(model, decoder),
            "items": [produced_item(decoder, source) for source in sources]}


def require_producer(manifest: Mapping, model: str) -> dict:
    """The manifest's producer record, refused unless it is ``model``'s measured decode.

    Refuses a missing producer, another baseline's record, an identity that is not that
    baseline's immutable weights record, fingerprints of another model, revision or decode mode,
    fingerprints whose shared numerical settings disagree (they cannot come from one decoder),
    an unsupported inference policy, a checkpoint pin that disagrees with its recorded feature
    revision, and an item with no audio digest. Called before anything is graded, so no table can
    be written from weights the report does not name.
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
    _require_identity(ref, identity)
    fingerprints = producer.get("fingerprints")
    if not isinstance(fingerprints, Mapping):
        raise ValueError("the manifest's producer records no decode fingerprints")
    decoded = {}
    for key, mode in (("checks", APP_CHECKS), ("posteriors", SPANS)):
        fingerprint = DecodeFingerprint.from_dict(
            fingerprints.get(key), f"the manifest's {key} producer")
        if fingerprint.mode != mode:
            raise ValueError(
                f"the manifest's {key} producer records mode {fingerprint.mode!r}, not {mode!r}")
        if fingerprint.policy != INFERENCE_POLICY:
            raise ValueError(
                f"the manifest's {key} producer records unsupported decode policy "
                f"{fingerprint.policy!r}, not {INFERENCE_POLICY!r}")
        decoded[key] = fingerprint
    pins = {
        key: _resolved_pin(fingerprint.model, ref, what=f"the manifest's {key} producer")
        for key, fingerprint in decoded.items()
    }
    if len(set(pins.values())) != 1:
        raise ValueError(
            f"the manifest's checks and posteriors producers name different revisions "
            f"({pins['checks']!r} vs {pins['posteriors']!r}); they cannot be one decoder"
        )
    pin = pins["checks"]
    feature_revision = producer.get("feature_revision")
    if _is_hub(ref):
        if feature_revision is not None:
            raise ValueError(
                f"hub baseline {ref!r} records feature_revision {feature_revision!r}; only a "
                "pinned checkpoint load has a separately pinned feature extractor")
        if pin is not None and pin != identity["hub_revision"]:
            raise ValueError(
                f"the manifest's fingerprints pin {pin!r}, but its weights identity is "
                f"{identity['hub_revision']!r}; the pin and the identity must be one revision"
            )
    elif feature_revision != pin:
        raise ValueError(
            f"the manifest's fingerprints pin {pin!r}, but its feature_revision is "
            f"{feature_revision!r}; the checkpoint's feature-extractor revision must be the pin"
        )
    # ``model`` is shared too, so a comparison covers both the baseline and its revision.
    mismatched = [
        f"{field}: {getattr(decoded['checks'], field)!r} vs "
        f"{getattr(decoded['posteriors'], field)!r}"
        for field in _SHARED
        if getattr(decoded["checks"], field) != getattr(decoded["posteriors"], field)
    ]
    if mismatched:
        raise ValueError(
            "the manifest's checks and posteriors producers were decoded under different "
            f"settings ({'; '.join(mismatched)}), so they cannot be one decode"
        )
    for entry in manifest.get("items", ()):
        if not _DIGEST.fullmatch(str(entry.get("audio_sha256"))):
            raise ValueError(
                f"{entry.get('key')!r} records no audio SHA-256, so its margins have no audio "
                "provenance; produce the manifest with training.confidence_dial_produce"
            )
    return dict(producer)
