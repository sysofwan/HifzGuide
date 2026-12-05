"""Carry the owner's truth-panel answers over to a redrawn panel (#340).

The first panel drew every window one word late (:mod:`tadabur.truth_panel` sliced the ident
tree's 1-based span as if it were 0-based), so its answers were given on words the clip did not
recite. The redraw fixes the window, which changes every item id. An answer is still the answer
to its new item when that item is **the same question about the same audio**:

* the same clip (``audio_sha256``) and the same ayah (``surah_ayah``);
* the same target word **by its number in the ayah**, not by its text — 2:155 recites ``من`` at
  words 3 and 7, and the corrected window's word-3 ``من`` is a new question;
* for a site, the same prescribed mark and the same carrier **by its position in that word**,
  not by its letter: 24:37's ``تَتَقَلَّبُ`` carries fatha on two ``ت``, and they are two
  questions. The position is the page's own (the stripped Uthmani character the page marks, via
  :func:`tadabur.truth_panel_worklist._carrier`); a word item carries its whole word's reference.

The worklist does not record where its window starts in the ayah, so each row's start is
recovered from its reference exactly as the page does it
(:func:`tadabur.truth_panel_worklist.reference_window`), and the prescribed mark is read from the
draw's key. Anything that differs drops the old answer; an answer whose id is not an item of the
old draw is refused rather than carried silently.

The result is written in the listening page's verdict format
(:func:`tadabur.listening_session.write_verdicts`), keyed by the new ids, so the redeployed page's
``verdicts.jsonl`` can be seeded from it. Usage, after the redraw has written the new panel::

  python -m tadabur.truth_panel_carryover

The defaults read the committed panel: the old draw, worklist and answers under
``truth_panel/superseded/``, the new ones under ``truth_panel/``, and write
``truth_panel/carried_verdicts.jsonl``. It phonetizes every window it places, so it needs the
``quran-transcript`` environment the draw needs.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from .listening_session import Verdict, read_verdicts, write_verdicts
from .truth_panel import PANEL_DIR
from .truth_panel_worklist import SITE, _carrier, parse_panel_row, reference_window
from .tlog_index import read_jsonl

#: Where the panel this module carries from lives: the old draw, its worklist and its answers.
SUPERSEDED_DIR = PANEL_DIR / "superseded"
#: The carried answers, in the page's verdict format, keyed by the new panel's ids.
CARRIED_PATH = PANEL_DIR / "carried_verdicts.jsonl"

#: A question's identity across draws: (clip, ayah, word number, prescribed mark, carrier
#: position in that word — ``None`` for a word item, which marks the whole word).
Target = tuple[str, str, int, str | None, int | None]


def _target(data: Mapping, prescribed: str | None) -> Target:
    """The question one worklist row asks, in terms the two draws' windows share.

    A site's carrier is the position the page marks in the word (its stripped Uthmani
    character), so two occurrences of one letter with one mark stay two questions."""
    row = parse_panel_row(data, f"worklist row {data.get('id')!r}")
    start, window, realized = reference_window(row)
    if row.kind == SITE:
        word, position = _carrier(row, window, realized)
        return row.site.audio_sha256, row.site.surah_ayah, start + word, prescribed, position
    word = start + row.word_index
    return row.site.audio_sha256, row.site.surah_ayah, word, prescribed, None


def _targets(worklist: Sequence[Mapping], draw: Mapping) -> dict[Target, str]:
    """Every worklist row's target, keyed to the row; two rows asking one question refuse."""
    prescribed = {item["item_id"]: item.get("prescribed") for item in draw["items"]}
    targets: dict[Target, str] = {}
    for data in sorted(worklist, key=lambda row: row["id"]):
        target = _target(data, prescribed[data["id"]])
        if target in targets:
            raise ValueError(f"{targets[target]} and {data['id']} are the same question: "
                             "one of them must be the same draw twice")
        targets[target] = data["id"]
    return targets


def carried_verdicts(old_draw: Mapping, old_worklist: Sequence[Mapping],
                     new_draw: Mapping, new_worklist: Sequence[Mapping],
                     answers: Mapping[str, Verdict]) -> dict[str, Verdict]:
    """The old answers on the new panel's ids, where the new item asks the same question.

    ``old_draw`` and ``new_draw`` are the parsed ``draw.json`` manifests, the worklists their
    ``worklist.jsonl`` rows, and ``answers`` the old verdicts keyed by old site id. Each carried
    verdict keeps the old ``heard`` and ``note`` verbatim under its new id; an answer with no
    matching new item is dropped. An answer that is not an item of the old draw is a
    ``ValueError``: a snapshot from another panel must not be carried silently."""
    old_items = {item["item_id"]: item for item in old_draw["items"]}
    stray = sorted(set(answers) - set(old_items))
    if stray:
        raise ValueError(f"{stray[0]} is not an item of the old draw: the answers do not belong "
                         "to this panel")
    old_rows = {data["id"]: data for data in old_worklist}
    new_targets = _targets(new_worklist, new_draw)
    carried: dict[str, Verdict] = {}
    claimed: dict[str, str] = {}
    for site_id in sorted(answers):
        if site_id not in old_rows:
            raise ValueError(f"{site_id} is an item of the old draw but not its worklist")
        old_target = _target(old_rows[site_id], old_items[site_id].get("prescribed"))
        new_id = new_targets.get(old_target)
        if new_id is None:
            continue
        if new_id in carried:
            raise ValueError(f"{claimed[new_id]} and {site_id} are the same question on the "
                             "new panel")
        claimed[new_id] = site_id
        carried[new_id] = Verdict(new_id, answers[site_id].heard, answers[site_id].note)
    return carried


def _draw(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="truth_panel_carryover", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old-draw", type=Path, default=SUPERSEDED_DIR / "draw.json")
    parser.add_argument("--old-worklist", type=Path, default=SUPERSEDED_DIR / "worklist.jsonl")
    parser.add_argument("--old-verdicts", type=Path, default=SUPERSEDED_DIR / "verdicts.jsonl")
    parser.add_argument("--new-draw", type=Path, default=PANEL_DIR / "draw.json")
    parser.add_argument("--new-worklist", type=Path, default=PANEL_DIR / "worklist.jsonl")
    parser.add_argument("--out", type=Path, default=CARRIED_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Carry the committed old answers onto the committed new panel's ids."""
    args = build_parser().parse_args(argv)
    answers = read_verdicts(args.old_verdicts)
    carried = carried_verdicts(_draw(args.old_draw), read_jsonl(args.old_worklist),
                               _draw(args.new_draw), read_jsonl(args.new_worklist), answers)
    write_verdicts(carried, args.out)
    print(f"truth panel: carried {len(carried)} of {len(answers)} answers to {args.out}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
