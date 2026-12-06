"""Run the confidence dial's τ sweep for one clean baseline (#338).

A slice manifest carries, per item, the Muraja checks, every word's dial margin
(:func:`training.confidence_dial.word_margins` on that item's posteriors) and the words whose
verdict is known, plus the producer record of the decode that measured them
(:func:`training.confidence_dial_produce.produce`). The runner refuses a producer for another
baseline, reference, decode fingerprint or missing audio digest before the harness opens, grades
the items through the harness at :data:`training.muraja_policy.CURRENT_COMMIT`, and writes the
τ tables (:mod:`training.confidence_dial_sweep`), the readout page, and the producer, audio
digests and frame summary with them. The fresh-look carve
(:mod:`training.confidence_dial_fresh`) writes the committed ``.json.gz`` manifest; ``run``
reads either that gzip form or a plain JSON one.

The manifest is checked by :func:`training.lineage.require_clean` before the producer record and
the harness: item keys and label sources are text this run reads from disk, so excluded lineage
is refused there rather than only in the report. A word's margin can be negative, so the first
default τ is ``-inf`` (written as JSON ``null``: the harness's own baseline); any other τ may be
a finite number or ``-inf``, never NaN or ``+inf``. The optional ``exposure`` maps each label
source to the pages its sampling population covers; only a source it names gets a population
false-flags-per-page estimate, and a key no label source uses is refused. Without a declaration
the weighted totals stay but the estimate is null: it is never inferred from sampled labels.

Manifest (JSON)::

    {
      "producer": {
        "model": "base",
        "model_ref": "obadx/muaalem-model-v3_2",
        "identity": {"model_ref": "obadx/muaalem-model-v3_2", "hub_revision": "…"},
        "fingerprints": {"checks": {…}, "posteriors": {…}}
      },
      "exposure": {"owner_panel": 12},
      "items": [
        {
          "key": "<audio file name>",
          "surah": 2, "ayah": 80, "start_word": 1,
          "checks": [{"hop": "…", "overlap": "", "flush": false}, …],
          "margins": {"1": 0.2, "2": 3.1, …},
          "labels": [{"word": 3, "label": "mistake", "source": "planted", "weight": 1.0}],
          "audio_sha256": "<the item audio's SHA-256>",
          "audio_samples": 80000
        }
      ]
    }

Usage (from ``tools/``)::

    python -m training.confidence_dial_run slice.json --model base --out reports/base.json

Only ``base`` and ``h448`` may be measured; any other model is refused before the harness opens.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from training import lineage
from training import muraja_policy as mp
from training.confidence_dial_fresh import read_manifest
from training.confidence_dial_produce import require_producer
from training.confidence_dial_sweep import (
    dial_words,
    manifest_items,
    render_markdown,
    require_baseline_model,
    sweep_report,
    write_report,
)

#: The τ grid the readout reports, in nats. ``-inf`` is the harness's own baseline (written as
#: JSON null); the rest are finite gates.
DEFAULT_TAUS = (-math.inf, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)


def run(manifest: Path, *, model: str, out: Path, taus: tuple[float, ...] = DEFAULT_TAUS) -> dict:
    """Grade ``manifest``'s items at ``model``, and write the report and the readout page."""
    require_baseline_model(model)
    raw = read_manifest(manifest)
    lineage.require_clean(raw)
    producer = require_producer(raw, model)
    harness = mp.require_harness(mp.CURRENT_COMMIT)
    report = sweep_report(
        dial_words(manifest_items(raw), harness, model=model), taus,
        model=model, commit=mp.CURRENT_COMMIT, producer=producer,
        audio={str(entry["key"]): str(entry["audio_sha256"]) for entry in raw["items"]},
        exposure=raw.get("exposure"), frame=raw.get("frame"),
    )
    write_report(report, out)
    Path(out).with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", type=Path, help="the slice manifest (JSON)")
    parser.add_argument("--model", required=True, choices=("base", "h448"))
    parser.add_argument("--out", type=Path, required=True, help="the report path (JSON)")
    parser.add_argument("--taus", default=",".join(str(tau) for tau in DEFAULT_TAUS),
                        help="comma-separated τ values; -inf is the harness baseline and needs "
                             "the equals form, e.g. --taus=-inf,0,2")
    args = parser.parse_args(argv)
    run(args.manifest, model=args.model, out=args.out,
        taus=tuple(float(tau) for tau in args.taus.split(",")))


if __name__ == "__main__":
    main()
