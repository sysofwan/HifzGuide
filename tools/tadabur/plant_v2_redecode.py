"""The base teacher's re-decode of a plant-v2 run's renders (#379; reported, never a gate).

The instrument in `plant_v2`'s module docstring: decode every rendered item with the base
teacher and ask whether the vowel the plant drops is still decoded right after the carrier.
It runs *after* `python -m tadabur.plant_v2 generate`, writes ``teacher_check.json`` beside
the run's other records, and decides nothing -- the gate is the owner's sitting.

For each item the carrier is anchored against the item's ``labelled_reference`` with two
characters of equal context either side (:func:`tadabur.synthetic_edit_plan.anchored_positions`),
and the answer is whether the next decoded character is the vowel at
``reference[reference_index + 1]``. A carrier the join moved out of any such aligned run is
``null``: the haraka is then neither confirmed nor excluded, and the record says so rather
than guessing.

Usage, from ``tools/`` on the host that holds the run and the weights::

  python -m tadabur.plant_v2_redecode --run-dir /root/scratch/issue-379/stage/plants1 \\
      --out tools/tadabur/plant_v2/teacher_check.json

CUDA decodes at the weights' bf16; any other device is timed at fp32, which
``training.decoding.Decoder.load`` requires off CUDA (the same rule
:func:`tadabur.synthetic_edits.timed_frames` follows).

The load passes ``revision=BASE_REVISION`` (:data:`tadabur.tlog_ident.BASE_REVISION`, the
same pin the labeller uses), so the hub's default branch cannot change the weights a
reproduction reads and ``Decoder.fingerprint`` names the model as
``obadx/muaalem-model-v3_2@01a1ef9f...``. The committed 2026-12-07 ``teacher_check.json``
predates the pin: its fingerprint carries the historical bare model name, taken over exactly
those weights. A fresh record is not byte-identical to it by design.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

from .audio import read_audio
from .resegment import BASE_TEACHER, DECODE_BATCH_SIZE, WEIGHTS_DTYPE
from .synthetic_edit_plan import anchored_positions
from .tlog_ident import BASE_REVISION
from .truth_sites import audio_sha256


def vowel_heard(item: Mapping, decode: str) -> bool | None:
    """Whether the carrier's next decoded character is the vowel the plant drops.

    ``None`` when the carrier is not anchored in the decode (the join moved the decoded
    neighbourhood), which is reported, not counted as either answer.
    """
    index = item["reference_index"]
    vowel = item["reference"][index + 1]
    anchors = anchored_positions(item["labelled_reference"], decode)
    if index not in anchors:
        return None
    return decode[anchors[index] + 1:].lstrip()[:1] == vowel


def re_decode(run_dir: Path, device: str = "cuda",
              revision: str = BASE_REVISION) -> dict:
    """Decode ``run_dir``'s renders and classify each (module docstring).

    Every render is verified against the manifest's checksum first, so a substituted WAV is
    refused rather than reported under another item's name. The load is pinned to
    ``revision`` -- :data:`tadabur.tlog_ident.BASE_REVISION`, the revision the run's
    provenance records -- so the hub's default branch cannot move the weights under a
    reproduction.
    """
    import torch

    from training.decoding import SPANS, Decoder

    items = [json.loads(line) for line in
             (run_dir / "plants.jsonl").read_text(encoding="utf-8").splitlines()]
    decoder = Decoder.load(
        BASE_TEACHER, device, revision=revision,
        weights_dtype="fp32" if torch.device(device).type != "cuda" else WEIGHTS_DTYPE,
        batch_size=DECODE_BATCH_SIZE,
    )
    rows = {}
    for item in items:
        path = run_dir / "audio" / item["output"]["audio_filename"]
        if audio_sha256(path) != item["output"]["audio_sha256"]:
            raise SystemExit(f"{path}: checksum differs from the manifest")
        (decode,) = decoder.decode_spans([read_audio(path, dtype="float32")[0]])
        rows[item["item_id"]] = {
            "role": item["role"],
            "vowel_heard": vowel_heard(item, decode),
            "decode": decode,
        }
    cells = Counter((row["role"], row["vowel_heard"]) for row in rows.values())
    return {
        "decode_fingerprint": decoder.fingerprint(SPANS).as_dict(),
        "vowel_heard_by_role": {
            role: {str(heard): cells[(role, heard)] for heard in (True, False, None)
                   if cells[(role, heard)]}
            for role in ("edit", "decoy")
        },
        "items": dict(sorted(rows.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="the directory ``plant_v2 generate`` wrote")
    parser.add_argument("--out", type=Path, default=None,
                        help="the record's path (default: <run-dir>/teacher_check.json)")
    parser.add_argument("--device", default="cuda",
                        help="the decoder's device; CUDA at bf16, any other at fp32")
    args = parser.parse_args()
    record = re_decode(args.run_dir, args.device)
    out = args.out or args.run_dir / "teacher_check.json"
    out.write_text(json.dumps(record, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
                   encoding="utf-8")
    print(json.dumps(record["vowel_heard_by_role"], indent=2, ensure_ascii=False,
                     sort_keys=True))


if __name__ == "__main__":
    main()
