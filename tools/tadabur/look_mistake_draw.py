"""The look-mistake draw (#380): allocation, the salted prefix, HT weights, the estimand.

The frame is :mod:`tadabur.look_mistake_frame`'s: base's strict grade alone names each word's
stratum. The pilot's 150 words are allocated before the draw and the allocation is committed
(``look_mistake/allocation.json``) before any row is selected. ``none`` words are a miss bound
only: their HT weight (about 1,650 each) would swamp a population estimate, so they never enter
the headline.

**Headline estimand:** catch retention within the base-flagged set — of the real mistakes base
flagged, how many a model still flags — Horvitz–Thompson weighted over the five
:data:`HEADLINE_STRATA` cells. h448's grade, and the balanced grade, are context columns; neither
enters :func:`catch_retention`.

Each cell's rows are ordered by :func:`tadabur.tlog_pool.rank` on the recorded salt and the row's
own ``(key, word)``, so the order is a function of the set and the salt only and growing a cell
appends to its prefix. The committed draw re-derives from the committed frame, salt, allocation
and excluded words.

Usage (``look_mistake_build`` writes the committed files)::

  python -m tadabur.look_mistake_build
"""

from __future__ import annotations

import bisect
import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from tadabur.look_mistake_frame import CAUSE_CELLS, NONE, stratum_of
from tadabur.tlog_pool import rank

#: The five ``base_flagged`` strata the headline estimator reads, never :data:`NONE`.
HEADLINE_STRATA = tuple(f"base_flagged:{cell}" for cell in CAUSE_CELLS)

#: The pilot's size and its ``none`` words (owner-approved 2026-12-06).
PILOT_TOTAL = 150
PILOT_NONE = 20
#: Expected confirmed-mistake yield per flagged word, fixed before the draw and unmeasured: a
#: tashkeel flag confirms about 3% of the time (the brief's figure), a skipped word is often a
#: real omission, and the consonant cell is the largest. The pilot's budget is split in
#: proportion to ``population × yield``, so the two high-yield cells draw a larger share of
#: their population than the tashkeel cell does.
PILOT_YIELD = {
    "base_flagged:consonant": 0.25,
    "base_flagged:shaddah": 0.20,
    "base_flagged:tashkeel": 0.03,
    "base_flagged:skipped": 0.35,
    "base_flagged:unrecorded": 0.15,
}

PANEL_DIR = Path(__file__).resolve().parent / "truth_panel"


# --- the allocation -----------------------------------------------------------------------------

def _apportion(capacities: Mapping[str, int], weights: Mapping[str, float], total: int) -> dict:
    """``total`` over the cells, weighted, by largest remainder, at least one each and at most
    each cell's capacity. The floors are paid first; a cell whose share exceeds its capacity
    takes the capacity and the rest is reapportioned by the same remainders."""
    if total < len(capacities):
        raise ValueError(f"a total of {total} cannot give each of the {len(capacities)} cells "
                         "at least one word")
    if total > sum(capacities.values()):
        raise ValueError(f"a total of {total} is more than the cells' {sum(capacities.values())}")
    split = {cell: 1 for cell in capacities}
    remaining = total - len(split)
    if not remaining:
        return split
    pool = sum(weights[cell] for cell in capacities)
    exact = {cell: remaining * weights[cell] / pool for cell in capacities}
    take = {cell: min(capacities[cell] - 1, int(exact[cell])) for cell in capacities}
    left = remaining - sum(take.values())
    order = sorted(capacities, key=lambda cell: (-(exact[cell] - int(exact[cell])),
                                                 -capacities[cell], cell))
    position = 0
    while left:
        cell = order[position % len(order)]
        if split[cell] + take[cell] < capacities[cell]:
            take[cell] += 1
            left -= 1
        position += 1
    return {cell: split[cell] + take[cell] for cell in capacities}


def allocate_pilot(populations: Mapping[str, int], *, total: int = PILOT_TOTAL,
                   none: int = PILOT_NONE) -> dict[str, int]:
    """The pilot's words per stratum: ``none`` exactly, the rest by :data:`PILOT_YIELD`.

    A stratum never gets more than its population and every populated one gets at least one.
    A ``none`` population below ``none``, or a total the populations cannot fill, is refused.

    This rule writes a **fresh** pilot; largest remainder is not house-monotone (the Alabama
    paradox: a larger total can round a cell down). Growing a pilot goes through
    :func:`extend_allocation`, which appends to the frozen allocation and never unseats one.
    """
    if total < 0 or none < 0 or none > total:
        raise ValueError(f"a pilot of {total} cannot hold {none} none words")
    if populations.get(NONE, 0) < none:
        raise ValueError(f"the none population is {populations.get(NONE, 0)}, under the "
                         f"pilot's {none} none words")
    populated = {cell: populations.get(cell, 0) for cell in HEADLINE_STRATA
                 if populations.get(cell, 0) > 0}
    split = _apportion(populated, {cell: populated[cell] * PILOT_YIELD[cell] for cell in populated},
                       total - none)
    return {**{cell: 0 for cell in (*HEADLINE_STRATA, NONE)}, NONE: none, **split}


def extend_allocation(previous: Mapping[str, int], populations: Mapping[str, int], *,
                      total: int, none: int | None = None) -> dict[str, int]:
    """A frozen allocation's cells plus the seats a larger pilot adds; no cell loses one.

    Growing a pilot must not re-sample it: largest remainder can round a cell down at a larger
    total, and the same salt then drops a word the smaller pilot drew. ``previous``'s seats are
    kept and the new ones are appended by a fixed priority — ``population × yield`` over
    ``seats + 1``, the D'Hondt divisor — each to a cell below its capacity, so every grown
    allocation extends the frozen one and its draw is a nested prefix.

    ``none`` defaults to ``previous``'s; a ``total`` or ``none`` that would unseat a word the
    previous pilot draws is refused.
    """
    unknown = sorted(set(previous) - {NONE, *HEADLINE_STRATA})
    if unknown:
        raise ValueError(f"the previous allocation names strata the frame does not have: "
                         f"{unknown}")
    start = {cell: int(previous.get(cell, 0)) for cell in (*HEADLINE_STRATA, NONE)}
    none = start[NONE] if none is None else none
    if none < start[NONE]:
        raise ValueError(f"{none} none words are under the frozen allocation's {start[NONE]}")
    flagged = total - none
    held = sum(start[cell] for cell in HEADLINE_STRATA)
    if flagged < held:
        raise ValueError(f"a total of {total} with {none} none words holds {flagged} flagged "
                         f"words, under the frozen allocation's {held}")
    seats = dict(start)
    while sum(seats[cell] for cell in HEADLINE_STRATA) < flagged:
        open_cells = [cell for cell in HEADLINE_STRATA
                      if seats[cell] < populations.get(cell, 0)]
        if not open_cells:
            raise ValueError(f"a total of {total} is more than the cells' populations")
        best = max(open_cells, key=lambda cell: (
            populations.get(cell, 0) * PILOT_YIELD[cell] / (seats[cell] + 1), cell))
        seats[best] += 1
    seats[NONE] = none
    return seats


# --- the draw -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class CellDraw:
    """One cell's draw: its size, the drawn rows in draw order and its HT weight."""

    stratum: str
    n: int
    population: int
    rows: list[dict]

    @property
    def pi(self) -> float:
        """The cell's inclusion probability: its ``n`` over its population."""
        return self.n / self.population

    @property
    def weight(self) -> float:
        """The cell's Horvitz–Thompson weight: ``population / n``."""
        return self.population / self.n


def item_id(salt: str, key: str, word: int) -> str:
    """A drawn word's opaque id: stable under the salt, and saying nothing about the word."""
    return hashlib.sha256(f"look-mistake:{salt}:{key}:{word}".encode("utf-8")).hexdigest()[:16]


def draw_cells(frame: Sequence[Mapping], *, salt: str, allocation: Mapping[str, int],
               excluded: Iterable[tuple[str, int]] = frozenset()) -> dict[str, CellDraw]:
    """Each stratum's salted order and the first ``n`` of it.

    ``excluded`` are the ``(key, word)`` words the owner already heard in the #340 panel: they
    leave the population and are never drawn. Ungraded rows and rows outside the allocation's
    strata are in no cell, and a cell the allocation gives no words has no draw and no weight,
    so it is left out. A cell's rows are ordered by :func:`tadabur.tlog_pool.rank`, so a larger
    ``n`` keeps every earlier row and the frame's own order never matters.
    """
    unknown = sorted(set(allocation) - {NONE, *HEADLINE_STRATA})
    if unknown:
        raise ValueError(f"the allocation names strata the frame does not have: {unknown}")
    excluded = set(excluded)
    grouped: dict[str, list[Mapping]] = defaultdict(list)
    for row in frame:
        stratum = stratum_of(row)
        if stratum is None or (row["key"], row["word"]) in excluded:
            continue
        grouped[stratum].append(row)
    draws: dict[str, CellDraw] = {}
    for stratum, n in allocation.items():
        rows = grouped.get(stratum, [])
        if n > len(rows):
            raise ValueError(f"{stratum}: the allocation draws {n} of {len(rows)} words")
        if not n:
            continue
        ordered = sorted(rows, key=lambda row: rank(salt, stratum, row["key"], row["word"]))
        draws[stratum] = CellDraw(stratum, n, len(rows), ordered[:n])
    return draws


# --- the headline estimator ---------------------------------------------------------------------

def catch_retention(rows: Iterable[Mapping]) -> float:
    """The HT ratio of caught mistakes to real mistakes over the base-flagged cells.

    A row is ``{"stratum", "weight", "mistake", "caught"}``: the word was heard as a mistake and
    some model still flags it. ``none`` rows and every other field (h448's grade, the balanced
    grade) are ignored. No confirmed base-flagged mistake is refused rather than divided by zero.
    """
    caught = mistake = 0.0
    for row in rows:
        if row["stratum"] not in HEADLINE_STRATA or not row["mistake"]:
            continue
        mistake += row["weight"]
        if row["caught"]:
            caught += row["weight"]
    if not mistake:
        raise ValueError("no confirmed base-flagged mistake: catch retention is undefined")
    return caught / mistake


# --- the panel's heard words --------------------------------------------------------------------

def heard_words(draw: Mapping, worklist: Sequence[Mapping],
                start_words: Mapping[str, int]) -> set[tuple[str, int]]:
    """The Muraja words one truth panel draw asked about, restricted to the frame's items.

    A site asks about the word holding its ``reference_index`` in its ``word_offsets`` (each
    word's start, then the end); a word item about its ``word_index``. Both are the window's
    index, so the Muraja word is ``start_words[key]`` plus it. An item whose clip the frame
    does not hold is skipped.
    """
    by_id = {row["id"]: row for row in worklist}
    heard: set[tuple[str, int]] = set()
    for item in draw["items"]:
        key = f"{item['split']}:{item['shard_file']}:{item['row']}"
        if key not in start_words:
            continue
        row = by_id.get(item["item_id"])
        if row is None:
            raise ValueError(f"the panel draw names {item['item_id']}, which its worklist lacks")
        if item["kind"] == "site":
            index = bisect.bisect_right(row["word_offsets"], row["reference_index"]) - 1
        else:
            index = row["word_index"]
        heard.add((key, int(start_words[key]) + index))
    return heard


def panel_heard_words(start_words: Mapping[str, int],
                      panel_dir: Path = PANEL_DIR) -> set[tuple[str, int]]:
    """Every word the owner heard in #340: the current draw and its superseded one."""
    panel_dir = Path(panel_dir)
    heard: set[tuple[str, int]] = set()
    for name in ("draw.json", "superseded/draw.json"):
        draw = json.loads((panel_dir / name).read_text(encoding="utf-8"))
        worklist = [json.loads(line) for line in
                    (panel_dir / name).with_name("worklist.jsonl")
                    .read_text(encoding="utf-8").splitlines() if line.strip()]
        heard |= heard_words(draw, worklist, start_words)
    return heard
