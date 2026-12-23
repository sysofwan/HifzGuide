"""The look-mistake frame (#380): which words base grades, flags and files under which cell.

The frame is #378's fresh.look manifest pair (``confidence_dial/{base,h448}/manifest.json.gz``)
replayed under Muraja's strict scoring, fold ``none``, τ = −∞, at :data:`CURRENT_COMMIT`. **Base's
strict grade is the only selector** (owner, 2026-12-06): h448's grade is read beside it as
context and never decides a cell. The balanced (``shipped_default``) grade appears nowhere here.

A graded word base flags falls in one of five ``base_flagged`` cells by the causes
:func:`training.word_flags.flag` gives its kept grade: ``skipped``, ``shaddah``, ``tashkeel``,
``consonant`` (every consonant cause) and ``unrecorded`` (a flag with no attributable cause). A
word carrying several causes lands in the first cell of :data:`CAUSE_CELLS` it carries, so
skipped outranks shaddah, which outranks tashkeel and then consonant. A word base passes is
``none``; a word base did not grade (``pending``, or absent from the harness result) is in no
cell at all.

The committed ``look_mistake/frame.jsonl.gz`` is this module's rows. Build it on the machine with
the Muraja harness (``bash tools/muraja_harness/build.sh 028bc51…``)::

  python -m tadabur.look_mistake_frame build --out tadabur/look_mistake/frame.jsonl.gz

It reads no audio and no C95/r2/r3 file: only the two manifests, and ``quran.db`` for each
word's phonemes and ``phoneme_groups`` rows (the rows the errors' group index names).
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path

from training import muraja_policy as mp
from training import word_flags

#: The five ``base_flagged`` cells, in cause precedence: a word carrying several causes lands in
#: the first of these it carries.
CAUSE_CELLS = ("skipped", "shaddah", "tashkeel", "consonant", "unrecorded")
#: Base's passing stratum: the word is graded and the app shows it correct.
NONE = "none"

#: The ``word_flags`` causes that name each cell. ``soft_pair``, ``target_pair`` and
#: ``other_consonant`` are one consonant cell.
_CELL_CAUSES = {
    "skipped": (word_flags.SKIPPED,),
    "shaddah": (word_flags.SHADDAH_CAUSE,),
    "tashkeel": (word_flags.TASHKEEL,),
    "consonant": (word_flags.SOFT_PAIR, word_flags.TARGET_PAIR, word_flags.OTHER_CONSONANT),
    "unrecorded": (word_flags.UNRECORDED,),
}

#: The directory the committed frame and its draw live in.
DIR = Path(__file__).resolve().parent / "look_mistake"
FRAME_PATH = DIR / "frame.jsonl.gz"


#: Every cause, mapped to the one cell it names.
CAUSE_OF_CELL = {cause: cell for cell, causes in _CELL_CAUSES.items() for cause in causes}


def cell_of(causes: Sequence[str]) -> str:
    """The one cell a flagged word's causes name, by :data:`CAUSE_CELLS` precedence.

    No cause, or a cause outside :data:`training.word_flags.CAUSES`, is refused: an unknown
    cause would silently drop the word from every cell.
    """
    causes = tuple(causes)
    if not causes:
        raise ValueError("a flagged word has no cause")
    unknown = [cause for cause in causes if cause not in CAUSE_OF_CELL]
    if unknown:
        raise ValueError(f"{unknown} is not a word_flags cause: {word_flags.CAUSES}")
    cells = {CAUSE_OF_CELL[cause] for cause in causes}
    return next(cell for cell in CAUSE_CELLS if cell in cells)


def stratum_of(row: Mapping) -> str | None:
    """A frame row's stratum from base's grade alone.

    ``"base_flagged:<cell>"`` when base flags the word, :data:`NONE` when base grades it and
    passes, ``None`` when base did not grade it. h448's grade is never read.
    """
    base = row["base"]
    if not base["graded"]:
        return None
    if not base["flagged"]:
        return NONE
    return f"base_flagged:{cell_of(base['causes'])}"


def graded_words(item: Mapping, result: Mapping, phonemes: Sequence[str],
                 rows_of: Callable[[int], Sequence[str]] | None = None) -> list[dict]:
    """One row per word of a manifest item's margins, ascending: its strict grade and causes.

    ``result`` is the harness result of ``item`` under :data:`training.muraja_policy.STRICT`;
    ``phonemes`` are Muraja's phoneme words of the ayah, so word ``w`` is ``phonemes[w - 1]``.
    ``rows_of(w)`` is the word's ``phoneme_groups`` rows, which the errors' ``group_index``
    names at :data:`training.muraja_policy.CURRENT_COMMIT` (Muraja 028bc51); without it a
    deletion is read against the word's units and can name the wrong cause. A word the result
    lacks, or whose quality is ``pending``, is not graded. A graded word is flagged when the app
    shows it as not correct; its causes are :func:`training.word_flags.flag`'s from the shown
    grade.
    """
    kept = {grade["word"]: grade for grade in result["final"]}
    rows = []
    for raw in sorted(item["margins"], key=int):
        word = int(raw)
        grade = kept.get(word)
        graded = grade is not None and grade["quality"] != mp.PENDING
        flagged = graded and mp.displayed(grade["quality"], mp.STRICT) != mp.CORRECT
        causes: list[str] = []
        if flagged:
            shown = mp.displayed(grade["quality"], mp.STRICT)
            flag = word_flags.flag(mp.SiteGrade(mp.FLAGGED, shown, tuple(grade["errors"])),
                                   phonemes[word - 1],
                                   rows=None if rows_of is None else rows_of(word))
            causes = list(flag.causes)
        rows.append({"key": item["key"], "word": word, "graded": graded,
                     "flagged": flagged, "causes": causes})
    return rows


def _grade(row: Mapping) -> dict:
    return {"graded": row["graded"], "flagged": row["flagged"], "causes": list(row["causes"])}


def join_models(base: Sequence[Mapping], h448: Sequence[Mapping]) -> list[dict]:
    """The two models' graded rows joined into frame rows, sorted by ``(key, word)``.

    Both sides must cover exactly the same ``(key, word)`` set: a frame that paired one model's
    word with another's, or dropped one, would misstate every population.
    """
    left = {(row["key"], row["word"]): row for row in base}
    right = {(row["key"], row["word"]): row for row in h448}
    if set(left) != set(right):
        only_base = sorted(set(left) - set(right))[:3]
        only_h448 = sorted(set(right) - set(left))[:3]
        raise ValueError(f"the two models' word sets differ: base-only {only_base}, "
                         f"h448-only {only_h448}")
    return [{"key": key, "word": word, "base": _grade(left[(key, word)]),
             "h448": _grade(right[(key, word)])}
            for key, word in sorted(left)]


def read_frame(path: Path = FRAME_PATH) -> list[dict]:
    """The committed frame: gzip JSONL rows, sorted by ``(key, word)``."""
    with gzip.open(Path(path), "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_frame(rows: Sequence[Mapping], path: Path = FRAME_PATH) -> Path:
    """Write the frame as deterministic gzip JSONL (UTF-8, sorted keys, ``mtime=0``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0, compresslevel=9) as out:
        out.write(body.encode("utf-8"))
    path.write_bytes(buffer.getvalue())
    return path


# --- building the frame from the manifests ------------------------------------------------------

def _margins(entry: Mapping) -> dict[int, float]:
    return {int(word): float(margin) for word, margin in entry["margins"].items()}


def _requests(manifest: Mapping, scorings: Sequence[mp.Scoring] = (mp.STRICT,)) -> list[dict]:
    """One harness request per item, its margins as placed sites, under ``scorings``."""
    return [mp.request(
        mp.Item(str(entry["key"]), (), tuple(entry["checks"])),
        mp.Placement(int(entry["surah"]), int(entry["ayah"]), int(entry["start_word"]), {
            str(word): mp.MurajaSite(int(entry["surah"]), int(entry["ayah"]), word, None)
            for word in _margins(entry)}),
        list(scorings)) for entry in manifest["items"]]


def replay(manifest: Mapping, *, harness: mp.Harness,
           text: mp.MurajaText) -> list[dict]:
    """Every margin word of ``manifest`` graded under strict, one row per word."""
    entries = manifest["items"]
    requests = _requests(manifest)
    build, results = harness.run(requests)
    if len(results) != len(requests):
        raise ValueError(f"the harness gave {len(results)} results for {len(requests)} items")
    by_item = {result["item"]: result for result in results}
    phoneme_cache: dict[tuple[int, int], str] = {}
    rows: list[dict] = []
    for entry in entries:
        where = (int(entry["surah"]), int(entry["ayah"]))
        if where not in phoneme_cache:
            phoneme_cache[where] = text.phonemes(*where)
        result = by_item[str(entry["key"])]
        rows.extend(graded_words(entry, result, phoneme_cache[where].split(" "),
                                 rows_of=partial(text.word_rows, *where)))
    return rows


def build_frame(*, harness: mp.Harness, text: mp.MurajaText, manifests: Mapping[str, Path]
                ) -> list[dict]:
    """The frame: base's and h448's strict grades of the same items, joined."""
    from training.confidence_dial_fresh import read_manifest

    graded = {model: replay(read_manifest(Path(path)), harness=harness, text=text)
              for model, path in manifests.items()}
    return join_models(graded["base"], graded["h448"])


def main(argv: Sequence[str] | None = None) -> None:
    from training.confidence_dial_fresh import QURAN_DB, read_manifest

    dial = Path(__file__).resolve().parent / "confidence_dial"
    parser = argparse.ArgumentParser(prog="python -m tadabur.look_mistake_frame",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="replay both manifests and write the frame")
    build.add_argument("--out", type=Path, default=FRAME_PATH)
    build.add_argument("--base", type=Path, default=dial / "base" / "manifest.json.gz")
    build.add_argument("--h448", type=Path, default=dial / "h448" / "manifest.json.gz")
    args = parser.parse_args(argv)
    harness = mp.require_harness(mp.CURRENT_COMMIT)
    rows = build_frame(harness=harness, text=mp.MurajaText(QURAN_DB),
                       manifests={"base": args.base, "h448": args.h448})
    write_frame(rows, args.out)
    flagged = sum(row["base"]["flagged"] for row in rows)
    print(f"{len(rows)} words, base flags {flagged} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
