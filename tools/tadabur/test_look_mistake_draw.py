"""The look-mistake draw (#380): allocation, the nested prefix, HT weights, exclusions, the estimand.

Committed before ``tadabur/look_mistake_draw.py`` exists and **locked**: later turns may add tests
but never weaken or rewrite these.

Contract this file pins (``tadabur.look_mistake_draw``)
-------------------------------------------------------
* ``HEADLINE_STRATA``: the five ``base_flagged:<cell>`` strata (``look_mistake_frame.CAUSE_CELLS``)
  and never ``none``: the headline estimand is **catch retention within the base-flagged set**.
* ``allocate_pilot(populations, *, total=150, none=20) -> {stratum: n}``: ``populations`` maps each
  stratum (``base_flagged:<cell>`` and ``none``) to its word count. ``none`` gets exactly ``none``;
  the other strata share ``total - none`` so the result sums to ``total``. A stratum never gets
  more than its population and a non-empty one gets at least one. The split leans on the
  ``consonant`` and ``skipped`` cells: each gets a larger share of the draw than of the
  population (tashkeel yield is about 3%). A ``none`` population below ``none``, or a ``total``
  the populations cannot fill, is ``ValueError``.
* ``draw_cells(frame, *, salt, allocation, excluded=frozenset()) -> {stratum: CellDraw}``:
  ``frame`` is ``look_mistake_frame`` rows; ``allocation`` maps strata to ``n``; ``excluded`` is a
  set of ``(key, word)`` (the words the owner already heard). A row's stratum is
  ``look_mistake_frame.stratum_of``; ungraded rows and excluded words belong to no cell. A cell's
  rows are put in a salted order that depends on the salt and the set of rows only, and the cell's
  draw is the first ``n`` of them, so growing ``n`` keeps every earlier row (a nested prefix).
  ``CellDraw`` has ``stratum``, ``n``, ``population`` (the cell's rows **after** exclusion),
  ``rows`` (frame rows, drawn order), ``pi`` (``n / population``) and ``weight`` (``population /
  n``, the HT weight). An ``n`` above the population, or a stratum the frame has no name for, is
  ``ValueError``.
* ``catch_retention(rows) -> float``: rows are ``{"stratum", "weight", "mistake", "caught"}`` (a
  confirmed mistake; a model still flags it). The HT ratio over the :data:`HEADLINE_STRATA` rows:
  ``Σ w·[mistake ∧ caught] / Σ w·[mistake]``. ``none`` rows, and any other field (h448's grade, a
  balanced grade), never enter it. No base-flagged mistake is ``ValueError``.
* ``heard_words(draw, worklist, start_words) -> set[(key, word)]``: the Muraja words one truth
  panel draw asked about. ``draw`` is the panel's ``draw.json``, ``worklist`` its blind worklist
  rows (joined to the draw's ``items`` by ``item_id`` == worklist ``id``) and ``start_words`` maps
  a frame item key ``"split:shard_file:row"`` to its ``start_word``. A site item's word is the one
  holding its ``reference_index`` (``word_offsets`` are word starts then the end); a word item's
  is its ``word_index``; the Muraja word is ``start_word`` plus that window index. An item whose
  clip is not in ``start_words`` (not in the frame) is skipped.
* ``panel_heard_words(start_words, panel_dir=PANEL_DIR) -> set[(key, word)]``: the union of
  ``heard_words`` over the panel's current draw and its ``superseded/`` draw.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from tadabur.look_mistake_draw import (
    HEADLINE_STRATA,
    allocate_pilot,
    catch_retention,
    draw_cells,
    extend_allocation,
    heard_words,
    panel_heard_words,
)
from tadabur.look_mistake_frame import CAUSE_CELLS, NONE, stratum_of

PANEL = Path(__file__).resolve().parent / "truth_panel"
CELLS = [f"base_flagged:{cell}" for cell in CAUSE_CELLS]
#: The real strict base populations (4,183 flagged; 33,187 pass) before the panel words go.
REAL = {"base_flagged:consonant": 2776, "base_flagged:shaddah": 268,
        "base_flagged:tashkeel": 592, "base_flagged:skipped": 176,
        "base_flagged:unrecorded": 371, NONE: 33187}


def grade(flagged: bool, causes=(), graded=True) -> dict:
    return {"graded": graded, "flagged": flagged, "causes": list(causes)}


def frame_row(key: str, word: int, base: dict, h448: dict | None = None) -> dict:
    return {"key": key, "word": word, "base": base, "h448": h448 or grade(False)}


CAUSE_OF = {"base_flagged:consonant": "other_consonant", "base_flagged:shaddah": "shaddah",
            "base_flagged:tashkeel": "tashkeel", "base_flagged:skipped": "skipped",
            "base_flagged:unrecorded": "unrecorded"}


def make_frame(counts: dict[str, int], *, ungraded: int = 0) -> list[dict]:
    rows = []
    for stratum, count in counts.items():
        for number in range(count):
            key = f"clean:{stratum}:{number // 4}"
            rows.append(frame_row(key, number % 4 + 1, grade(stratum != NONE, [CAUSE_OF[stratum]]
                                                            if stratum != NONE else [])))
    rows += [frame_row(f"clean:ungraded:{n}", 1, grade(False, graded=False),
                       grade(True, ["other_consonant"])) for n in range(ungraded)]
    return rows


COUNTS = {"base_flagged:consonant": 60, "base_flagged:shaddah": 12, "base_flagged:tashkeel": 25,
          "base_flagged:skipped": 9, "base_flagged:unrecorded": 14, NONE: 200}
ALLOCATION = {"base_flagged:consonant": 6, "base_flagged:shaddah": 3, "base_flagged:tashkeel": 3,
              "base_flagged:skipped": 3, "base_flagged:unrecorded": 3, NONE: 4}


# --- the allocation ---------------------------------------------------------------------------
def test_the_headline_strata_are_the_five_base_flagged_cells_and_never_none():
    assert HEADLINE_STRATA == tuple(CELLS)
    assert NONE not in HEADLINE_STRATA


def test_the_pilot_is_150_with_exactly_20_none_words():
    allocation = allocate_pilot(REAL)
    assert set(allocation) == set(REAL)
    assert sum(allocation.values()) == 150
    assert allocation[NONE] == 20
    assert sum(allocation[cell] for cell in CELLS) == 130


def test_no_stratum_gets_more_than_its_population_and_no_populated_one_none():
    allocation = allocate_pilot(REAL)
    assert all(1 <= allocation[stratum] <= REAL[stratum] for stratum in REAL)
    tiny = {**REAL, "base_flagged:skipped": 2, "base_flagged:shaddah": 1}
    allocation = allocate_pilot(tiny)
    assert allocation["base_flagged:skipped"] <= 2 and allocation["base_flagged:shaddah"] == 1
    assert sum(allocation.values()) == 150


def test_the_allocation_leans_on_the_consonant_and_skipped_cells():
    allocation = allocate_pilot(REAL)
    flagged = sum(REAL[cell] for cell in CELLS)
    for cell in ("base_flagged:consonant", "base_flagged:skipped"):
        assert allocation[cell] / 130 > REAL[cell] / flagged, cell


def test_the_total_and_the_none_size_are_parameters():
    allocation = allocate_pilot(REAL, total=60, none=10)
    assert allocation[NONE] == 10 and sum(allocation.values()) == 60


#: The committed draw's allocation: the frozen pilot every extension starts from.
COMMITTED = Path(__file__).resolve().parent / "look_mistake" / "allocation.json"


def test_growing_the_pilot_through_the_allocator_and_the_drawer_keeps_every_word():
    frozen = json.loads(COMMITTED.read_text(encoding="utf-8"))
    populations = frozen["populations"]
    frame = make_frame(populations)
    small = extend_allocation(frozen["cells"], populations, total=285)
    large = extend_allocation(frozen["cells"], populations, total=286)
    assert sum(small.values()) == 285 and sum(large.values()) == 286
    assert small[NONE] == frozen["none"] == large[NONE]
    assert all(small[cell] <= large[cell] <= populations[cell] for cell in small)
    drawn = ids(draw_cells(frame, salt="s", allocation=small))
    bigger = ids(draw_cells(frame, salt="s", allocation=large))
    for stratum, words in drawn.items():
        assert bigger[stratum][:len(words)] == words, stratum


def test_extension_keeps_the_frozen_pilot_and_refuses_to_shrink_it():
    frozen = json.loads(COMMITTED.read_text(encoding="utf-8"))
    populations = frozen["populations"]
    assert extend_allocation(frozen["cells"], populations, total=150) == frozen["cells"]
    with pytest.raises(ValueError):
        extend_allocation(frozen["cells"], populations, total=100)
    with pytest.raises(ValueError):
        extend_allocation(frozen["cells"], populations, total=150, none=10)


def test_a_population_that_cannot_fill_the_pilot_is_refused():
    with pytest.raises(ValueError):
        allocate_pilot({**REAL, NONE: 19})
    with pytest.raises(ValueError):
        allocate_pilot({cell: 5 for cell in REAL})


# --- the draw: determinism, the nested prefix -------------------------------------------------
def ids(draws) -> dict[str, list[tuple[str, int]]]:
    return {stratum: [(row["key"], row["word"]) for row in cell.rows]
            for stratum, cell in draws.items()}


def test_the_draw_is_deterministic_and_independent_of_the_frames_order():
    frame = make_frame(COUNTS, ungraded=5)
    first = draw_cells(frame, salt="s", allocation=ALLOCATION)
    shuffled = frame[:]
    random.Random(7).shuffle(shuffled)
    assert ids(draw_cells(shuffled, salt="s", allocation=ALLOCATION)) == ids(first)
    assert ids(draw_cells(frame, salt="s", allocation=ALLOCATION)) == ids(first)


def test_a_different_salt_draws_different_words():
    frame = make_frame(COUNTS)
    assert ids(draw_cells(frame, salt="a", allocation=ALLOCATION))[NONE] != ids(
        draw_cells(frame, salt="b", allocation=ALLOCATION))[NONE]


def test_a_larger_allocation_extends_every_cell_as_a_nested_prefix():
    frame = make_frame(COUNTS)
    small = ids(draw_cells(frame, salt="s", allocation=ALLOCATION))
    bigger = {stratum: n + 2 for stratum, n in ALLOCATION.items()}
    large = ids(draw_cells(frame, salt="s", allocation=bigger))
    for stratum, drawn in small.items():
        assert large[stratum][:len(drawn)] == drawn
        assert len(large[stratum]) == len(drawn) + 2


def test_a_drawn_word_is_in_the_cell_its_base_grade_names():
    draws = draw_cells(make_frame(COUNTS, ungraded=5), salt="s", allocation=ALLOCATION)
    for stratum, cell in draws.items():
        assert {stratum_of(row) for row in cell.rows} == {stratum}
        assert len(cell.rows) == cell.n == ALLOCATION[stratum]


def test_an_ungraded_word_is_in_no_cell_whatever_h448_says():
    frame = make_frame(COUNTS, ungraded=50)
    draws = draw_cells(frame, salt="s", allocation=ALLOCATION)
    assert all(not row["key"].startswith("clean:ungraded") for cell in draws.values()
               for row in cell.rows)
    assert sum(cell.population for cell in draws.values()) == sum(COUNTS.values())


# --- HT weights, π, exclusion -----------------------------------------------------------------
def test_pi_and_the_ht_weight_are_n_over_population_and_its_inverse():
    draws = draw_cells(make_frame(COUNTS), salt="s", allocation=ALLOCATION)
    for stratum, cell in draws.items():
        assert cell.population == COUNTS[stratum]
        assert cell.pi == pytest.approx(ALLOCATION[stratum] / COUNTS[stratum])
        assert cell.weight == pytest.approx(COUNTS[stratum] / ALLOCATION[stratum])


def test_a_cell_the_allocation_gives_no_words_has_no_draw_and_no_weight():
    """A populated stratum can thin to nothing or empty entirely; the allocation then gives it
    zero and the draw leaves it out, so no manifest divides by a zero ``n``."""
    frame = make_frame({**COUNTS, "base_flagged:shaddah": 0})
    draws = draw_cells(frame, salt="s", allocation={**ALLOCATION, "base_flagged:shaddah": 0})
    assert "base_flagged:shaddah" not in draws
    assert sum(cell.population for cell in draws.values()) == (
        sum(COUNTS.values()) - COUNTS["base_flagged:shaddah"])


def test_the_drawn_weights_sum_to_the_frame_and_the_base_flagged_ones_to_its_flags():
    draws = draw_cells(make_frame(COUNTS, ungraded=9), salt="s", allocation=ALLOCATION)
    total = sum(cell.weight * len(cell.rows) for cell in draws.values())
    flagged = sum(cell.weight * len(cell.rows) for stratum, cell in draws.items()
                  if stratum != NONE)
    assert total == pytest.approx(sum(COUNTS.values()))
    assert flagged == pytest.approx(sum(COUNTS[cell] for cell in CELLS))


def test_excluded_words_are_never_drawn_and_leave_the_population():
    frame = make_frame(COUNTS)
    drawn = ids(draw_cells(frame, salt="s", allocation=ALLOCATION))
    excluded = {word for words in drawn.values() for word in words}
    again = draw_cells(frame, salt="s", allocation=ALLOCATION, excluded=excluded)
    assert not excluded & {word for words in ids(again).values() for word in words}
    for stratum, cell in again.items():
        assert cell.population == COUNTS[stratum] - len(set(drawn[stratum]))
        assert cell.pi == pytest.approx(cell.n / cell.population)
    total = sum(cell.weight * len(cell.rows) for cell in again.values())
    assert total == pytest.approx(sum(COUNTS.values()) - len(excluded))


def test_excluding_a_word_outside_the_frame_changes_nothing():
    frame = make_frame(COUNTS)
    base = ids(draw_cells(frame, salt="s", allocation=ALLOCATION))
    assert ids(draw_cells(frame, salt="s", allocation=ALLOCATION,
                          excluded={("clean:nowhere:0", 9)})) == base


def test_h448_never_changes_what_is_drawn():
    plain = make_frame(COUNTS)
    flipped = [{**row, "h448": grade(not row["h448"]["flagged"],
                                     [] if row["h448"]["flagged"] else ["skipped"])}
               for row in plain]
    assert ids(draw_cells(plain, salt="s", allocation=ALLOCATION)) == ids(
        draw_cells(flipped, salt="s", allocation=ALLOCATION))


def test_an_allocation_above_a_population_or_for_an_unknown_stratum_is_refused():
    frame = make_frame(COUNTS)
    with pytest.raises(ValueError):
        draw_cells(frame, salt="s", allocation={**ALLOCATION, "base_flagged:skipped": 10})
    with pytest.raises(ValueError):
        draw_cells(frame, salt="s", allocation={**ALLOCATION, "base_flagged:bogus": 1})


# --- the headline estimand --------------------------------------------------------------------
def lab(stratum, weight, mistake, caught, **extra) -> dict:
    return {"stratum": stratum, "weight": weight, "mistake": mistake, "caught": caught, **extra}


def test_catch_retention_is_the_ht_ratio_over_the_base_flagged_cells():
    rows = [lab("base_flagged:consonant", 10.0, True, True),
            lab("base_flagged:consonant", 10.0, True, False),
            lab("base_flagged:skipped", 2.0, True, True),
            lab("base_flagged:tashkeel", 5.0, False, True)]
    assert catch_retention(rows) == pytest.approx((10 + 2) / (10 + 10 + 2))


def test_none_words_never_enter_the_headline_however_heavy():
    rows = [lab("base_flagged:consonant", 10.0, True, True),
            lab("base_flagged:consonant", 10.0, True, False)]
    swamped = [*rows, lab(NONE, 4000.0, True, False), lab(NONE, 4000.0, True, True)]
    assert catch_retention(swamped) == catch_retention(rows) == pytest.approx(0.5)


def test_no_other_grade_changes_the_headline():
    rows = [lab("base_flagged:consonant", 10.0, True, True, h448="flagged"),
            lab("base_flagged:skipped", 5.0, True, False, h448="flagged")]
    other = [lab("base_flagged:consonant", 10.0, True, True, h448="passed", shipped_default="x"),
             lab("base_flagged:skipped", 5.0, True, False, h448="passed", shipped_default="y")]
    assert catch_retention(rows) == catch_retention(other)


def test_retention_with_no_confirmed_base_flagged_mistake_is_refused():
    with pytest.raises(ValueError):
        catch_retention([lab("base_flagged:consonant", 3.0, False, True),
                         lab(NONE, 9.0, True, True)])


# --- the panel's heard words ------------------------------------------------------------------
KEY = "unclean:unclean-00134-of-00332:536"
OFFSETS = [0, 7, 20, 28, 35]


def panel_draw(items) -> dict:
    return {"items": [{"item_id": ident, "split": "unclean", "shard_file": "unclean-00134-of-00332",
                       "row": row, "kind": kind} for ident, row, kind in items]}


def panel_row(ident: str, **place) -> dict:
    return {"id": ident, "word_offsets": OFFSETS, **place}


def test_a_site_asks_about_the_word_holding_its_reference_index():
    draw = panel_draw([("a", 536, "site"), ("b", 536, "site")])
    worklist = [panel_row("a", reference_index=14), panel_row("b", reference_index=20)]
    # index 14 is in window word 1 (7..20), index 20 starts window word 2; start_word 3
    assert heard_words(draw, worklist, {KEY: 3}) == {(KEY, 4), (KEY, 5)}


def test_a_word_item_asks_about_its_word_index():
    draw = panel_draw([("a", 536, "word")])
    assert heard_words(draw, [panel_row("a", word_index=3)], {KEY: 2}) == {(KEY, 5)}


def test_a_panel_item_whose_clip_is_not_in_the_frame_is_skipped():
    draw = panel_draw([("a", 536, "word")])
    assert heard_words(draw, [panel_row("a", word_index=1)], {"clean:other:1": 1}) == set()


def test_the_real_panels_heard_words_are_both_draws_in_frame_items_only():
    start_words = {f"{item['split']}:{item['shard_file']}:{item['row']}": 1
                   for name in ("draw.json", "superseded/draw.json")
                   for item in json.loads((PANEL / name).read_text(encoding="utf-8"))["items"]}
    heard = panel_heard_words(start_words)
    current = heard_words(
        json.loads((PANEL / "draw.json").read_text(encoding="utf-8")),
        [json.loads(line) for line in (PANEL / "worklist.jsonl").read_text(encoding="utf-8")
         .splitlines()], start_words)
    old = heard_words(
        json.loads((PANEL / "superseded" / "draw.json").read_text(encoding="utf-8")),
        [json.loads(line) for line in (PANEL / "superseded" / "worklist.jsonl")
         .read_text(encoding="utf-8").splitlines()], start_words)
    assert heard == current | old
    assert len(current) >= 100 and old - current
    assert {key for key, _ in heard} <= set(start_words)
