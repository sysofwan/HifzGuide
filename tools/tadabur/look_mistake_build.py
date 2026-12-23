"""The committed look-mistake draw (#380): allocation, manifest, key, blind worklist, order.

Two commands, in this order, because the brief fixes it that way — the allocation is committed
**before** the draw::

  python -m tadabur.look_mistake_build allocation
  python -m tadabur.look_mistake_build draw

``allocation`` counts the frame's graded words per stratum after the #340 panel's heard words go,
then applies :func:`tadabur.look_mistake_draw.allocate_pilot` — or, with ``--previous``, grows a
frozen allocation by :func:`tadabur.look_mistake_draw.extend_allocation`, which keeps every seat
the frozen pilot had. ``draw`` re-reads the committed
frame and allocation, draws each cell's salted prefix, and writes ``draw.json`` (the manifest,
binding the allocation by digest), ``key.jsonl`` (never served), ``worklist.jsonl`` (the blind
page's file), ``order.jsonl`` and ``provenance.json``.

Every number is re-derived from the committed inputs: the #378 manifests, ``fresh/look.jsonl``,
the committed frame and the truth panel. Base is the only selector; h448 rides along in the key
as a context grade and never names a stratum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from tadabur import tlog_pool
from tadabur.look_mistake_draw import (
    HEADLINE_STRATA, PILOT_NONE, PILOT_TOTAL, allocate_pilot, draw_cells, extend_allocation,
    item_id, panel_heard_words,
)
from tadabur.look_mistake_frame import DIR, NONE, read_frame, stratum_of
from tadabur.tlog_index import (read_jsonl, repo_relative, sha256_file, write_json,
                                write_jsonl)
from tadabur.waqf_segments import uthmani_words
from training import lineage
from training import muraja_policy as mp
from training.confidence_dial_fresh import QURAN_DB, LOOK_PATH, read_manifest

#: The draw's recorded salt: every cell's order and every id hash downstream of it.
SALT = "look-mistake-draw:2026-12-06"
#: The #378 manifests, the frame's two grades.
DIAL = Path(__file__).resolve().parent / "confidence_dial"
BASE_MANIFEST = DIAL / "base" / "manifest.json.gz"
H448_MANIFEST = DIAL / "h448" / "manifest.json.gz"
#: The base teacher the frame was graded with; its hub revision is in the provenance.
BASE_MODEL_REF = "obadx/muaalem-model-v3_2"
BASE_REVISION = "01a1ef9fbe40d144ef845101e89ff924aed3fef5"


def _key_of(key: str) -> tuple[str, str, int]:
    split, shard, row = key.split(":")
    return split, shard, int(row)


def populations_of(frame: Sequence[Mapping], heard: set[tuple[str, int]]) -> Counter:
    """The graded words per stratum, after the words the owner already heard in #340."""
    return Counter(stratum for row in frame if (stratum := stratum_of(row)) is not None
                   and (row["key"], row["word"]) not in heard)


def _write_allocation(frame: Sequence[Mapping], *, out_dir: Path,
                      total: int = PILOT_TOTAL, none: int = PILOT_NONE,
                      previous: Path | None = None) -> dict:
    """Write the allocation: a fresh pilot, or a frozen one grown by :func:`extend_allocation`.

    ``previous`` is an ``allocation.json`` to extend; its populations must still be the
    frame's, so a regenerated frame cannot be extended from the old one's seats unseen.
    """
    heard = panel_heard_words({entry["key"]: entry["start_word"]
                               for entry in read_manifest(BASE_MANIFEST)["items"]})
    populations = populations_of(frame, heard)
    if previous is None:
        cells = allocate_pilot(dict(populations), total=total, none=none)
    else:
        frozen = json.loads(Path(previous).read_text(encoding="utf-8"))
        if frozen["populations"] != dict(populations):
            raise ValueError(f"{previous} was written over other populations: the frame gives "
                             f"{dict(populations)}")
        cells = extend_allocation(frozen["cells"], dict(populations), total=total, none=none)
    record = {"total": total, "none": none,
              "populations": dict(sorted(populations.items())), "cells": cells}
    write_json(record, Path(out_dir) / "allocation.json")
    return record


def _manifest_items() -> dict[str, dict]:
    return {entry["key"]: entry for entry in read_manifest(BASE_MANIFEST)["items"]}


def _look_rows() -> dict[tuple[str, str, int], dict]:
    return {tlog_pool.row_key(row): row for row in read_jsonl(LOOK_PATH)}


def _printed_word_index(text: mp.MurajaText, entry: Mapping, word: int) -> int:
    """The drawn Muraja word's 0-based printed place in its whole ayah.

    A phoneme word recited from several printed words cannot be highlighted as one word: the
    page asks one printed word, so the draw refuses it rather than silently asking the first.
    """
    printed = text.text_words(entry["surah"], entry["ayah"], word)
    if len(printed) != 1:
        raise ValueError(f"{entry['key']} word {word} is recited from printed words {printed}: "
                         "the page's single-word question cannot ask it")
    return printed[0] - 1


def _worklist_row(row: Mapping, entry: Mapping, look: Mapping, text: mp.MurajaText) -> dict:
    split, shard, number = _key_of(row["key"])
    surah_ayah = f"{entry['surah']}:{entry['ayah']}"
    word_index = _printed_word_index(text, entry, row["word"])
    words = uthmani_words(surah_ayah)
    return {
        "id": row["id"], "split": split, "shard_file": shard, "row": number,
        "audio_filename": look["audio_path"],
        "audio_sha256": look["audio_sha256"], "start_sample": 0,
        "end_sample": entry["audio_samples"], "surah_ayah": surah_ayah,
        "word_index": word_index, "word": words[word_index],
    }


def _key_row(row: Mapping, *, rank_in_cell: int, stratum: str, cell, manifests: Mapping,
             look: Mapping, salt: str = SALT) -> dict:
    return {"id": item_id(salt, row["key"], row["word"]), "stratum": stratum,
            "rank": rank_in_cell, "key": row["key"], "word": row["word"],
            "window_index": row["word"] - manifests[row["key"]]["start_word"],
            "weight": cell.weight, "pi": cell.pi,
            "group_key": look[_key_of(row["key"])]["group_key"],
            "base": row["base"], "h448": row["h448"]}


def _provenance(frame_path: Path) -> dict:
    h448 = json.loads((DIAL / "h448" / "provenance.json").read_text(encoding="utf-8"))
    h448_sha = h448["parents"][0]["sha256"]
    return {
        "kind": "label", "source": "tlog",
        "parents": [lineage.base_parent(BASE_REVISION)],
        "selector": {"models": ["base"], "scoring": mp.STRICT.name, "model_ref": BASE_MODEL_REF,
                     "hub_revision": BASE_REVISION},
        "context_grades": [{"model": "h448", "sha256": h448_sha, "selector": False}],
        "label_files": [
            {"path": repo_relative(frame_path), "sha256": sha256_file(frame_path)},
            {"path": repo_relative(BASE_MANIFEST), "sha256": sha256_file(BASE_MANIFEST)},
            {"path": repo_relative(H448_MANIFEST), "sha256": sha256_file(H448_MANIFEST)},
        ],
        "data_slices": [
            {"role": "fresh.look", "rows": len(read_jsonl(LOOK_PATH))},
            {"path": repo_relative(LOOK_PATH), "sha256": sha256_file(LOOK_PATH)},
        ],
    }


def _served_order(worklist_ids: set[str], previous_order: Path | None) -> list[dict]:
    """The served order: an earlier order kept verbatim as the prefix, then the new ids by salt.

    The owner listens in order, so extending a draw must not reshuffle the words already served.
    """
    rows: list[dict] = []
    if previous_order is not None:
        previous = read_jsonl(Path(previous_order))
        expected = list(range(1, len(previous) + 1))
        if [row.get("position") for row in previous] != expected:
            raise ValueError(f"{previous_order} positions are not 1..{len(previous)}")
        seen: set[str] = set()
        for row in previous:
            ident = row["id"]
            if ident not in worklist_ids:
                raise ValueError(f"{previous_order} names {ident}, which the draw lacks")
            if ident in seen:
                raise ValueError(f"{previous_order} repeats {ident}")
            seen.add(ident)
            rows.append({"id": ident, "position": row["position"]})
    taken = {row["id"] for row in rows}
    tail = sorted(worklist_ids - taken,
                  key=lambda ident: tlog_pool.rank(SALT, "order", ident))
    rows.extend({"id": ident, "position": position}
                for position, ident in enumerate(tail, len(rows) + 1))
    return rows


def build_draw(*, out_dir: Path = DIR, frame_path: Path | None = None,
               previous_order: Path | None = None) -> dict:
    """Draw the committed allocation's prefix and write the manifest, key, worklist and order.

    ``frame_path`` defaults to ``out_dir/frame.jsonl.gz``; ``previous_order`` keeps an earlier
    served order's rows as the prefix.
    """
    out_dir = Path(out_dir)
    frame_path = Path(frame_path) if frame_path is not None else out_dir / "frame.jsonl.gz"
    allocation_path = out_dir / "allocation.json"
    allocation = json.loads(allocation_path.read_text(encoding="utf-8"))
    frame = read_frame(frame_path)
    heard = panel_heard_words({entry["key"]: entry["start_word"]
                               for entry in read_manifest(BASE_MANIFEST)["items"]})
    populations = populations_of(frame, heard)
    if dict(populations) != allocation["populations"]:
        raise ValueError(f"{allocation_path} was written over other populations: the frame "
                         f"gives {dict(populations)}; re-run `allocation` first")
    draws = draw_cells(frame, salt=SALT, allocation=allocation["cells"], excluded=heard)
    text = mp.MurajaText(QURAN_DB)
    manifests, look = _manifest_items(), _look_rows()

    key_rows, worklist, ids = [], {}, set()
    for stratum, cell in draws.items():
        for rank_in_cell, row in enumerate(cell.rows):
            ident = item_id(SALT, row["key"], row["word"])
            if ident in ids:
                raise ValueError(f"two drawn words share the id {ident}")
            ids.add(ident)
            key_row = _key_row(row, rank_in_cell=rank_in_cell, stratum=stratum, cell=cell,
                               manifests=manifests, look=look)
            key_rows.append(key_row)
            worklist[ident] = _worklist_row(key_row, manifests[row["key"]],
                                            look[_key_of(row["key"])], text)
    key_rows.sort(key=lambda row: row["id"])

    graded = sum(row["base"]["graded"] for row in frame)
    in_frame = {(row["key"], row["word"]) for row in frame if row["base"]["graded"]}
    manifest = {
        "selector": {"models": ["base"], "scoring": mp.STRICT.name, "fold": "none", "tau": None,
                     "muraja_commit": mp.CURRENT_COMMIT},
        "seed": SALT,
        "allocation_sha256": hashlib.sha256(allocation_path.read_bytes()).hexdigest(),
        "frame": {"items": len({row["key"] for row in frame}), "words": len(frame),
                  "graded": graded, "ungraded": len(frame) - graded,
                  "heard_excluded": len(heard & in_frame)},
        "cells": {stratum: {"population": cell.population, "drawn": cell.n, "pi": cell.pi,
                            "weight": cell.weight} for stratum, cell in draws.items()},
        "estimand": {"name": "catch_retention_within_base_flagged",
                     "strata": list(HEADLINE_STRATA), "excludes": [NONE]},
    }
    write_json(manifest, out_dir / "draw.json")
    write_jsonl(key_rows, out_dir / "key.jsonl", sort_keys=True)
    write_jsonl([worklist[ident] for ident in sorted(worklist)], out_dir / "worklist.jsonl",
                sort_keys=True)
    write_jsonl(_served_order(set(worklist), previous_order), out_dir / "order.jsonl",
                sort_keys=True)
    write_json(_provenance(frame_path), out_dir / "provenance.json")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tadabur.look_mistake_build",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    allocation = commands.add_parser("allocation",
                                     help="count the populations and write allocation.json first")
    allocation.add_argument("--out-dir", type=Path, default=DIR)
    allocation.add_argument("--frame", type=Path, default=None,
                            help="the frame (default: OUT_DIR/frame.jsonl.gz)")
    allocation.add_argument("--total", type=int, default=PILOT_TOTAL)
    allocation.add_argument("--none", type=int, default=PILOT_NONE)
    allocation.add_argument("--previous", type=Path, default=None,
                            help="grow this frozen allocation instead of re-sampling it")
    draw = commands.add_parser("draw", help="draw the allocation's prefix and write the manifest")
    draw.add_argument("--out-dir", type=Path, default=DIR)
    draw.add_argument("--frame", type=Path, default=None,
                      help="the frame (default: OUT_DIR/frame.jsonl.gz)")
    draw.add_argument("--previous-order", type=Path, default=None,
                      help="keep this served order's rows as the prefix (an extension)")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    if args.command == "allocation":
        frame_path = args.frame if args.frame is not None else out_dir / "frame.jsonl.gz"
        record = _write_allocation(read_frame(frame_path), out_dir=out_dir,
                                   total=args.total, none=args.none, previous=args.previous)
        print(f"populations {record['populations']}; cells {record['cells']}", flush=True)
    else:
        manifest = build_draw(out_dir=out_dir, frame_path=args.frame,
                              previous_order=args.previous_order)
        print(f"{sum(cell['drawn'] for cell in manifest['cells'].values())} drawn -> {out_dir}",
              flush=True)


if __name__ == "__main__":
    main()
