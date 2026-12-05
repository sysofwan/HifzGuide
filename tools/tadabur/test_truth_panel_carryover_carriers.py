"""Regression tests for the carry-over's carrier identity (#340 review, R1.1).

The first carry-over keyed a site's carrier by the reference's letter value. The 2:155 fixture
never puts one letter under one mark twice, so it could not see that two carriers of one letter
are two questions. 24:37's ``تَتَقَلَّبُ`` carries fatha on both its ``ت``: the late window shows
the word first (window carriers ``(0, 0)`` and ``(0, 1)``), the corrected window second
(``(1, 0)`` and ``(1, 1)``), so the Uthmani carrier keeps its position while the reference index
moves. An answer follows the character the page marks, never the letter value.
"""

from __future__ import annotations

import pytest

from tadabur.listening_session import Verdict
from tadabur.truth_panel_worklist import panel_text, parse_panel_row

pytest.importorskip("hafs_phonetizer")
from tadabur import truth_panel_carryover  # noqa: E402
from tadabur.test_truth_panel_carryover import _panel  # noqa: E402

LABEL = "24:37"
CLIP = "c" * 64
#: ``تَتَقَلَّبُ``'s 0-based word in 24:37: the late window starts at it, the corrected one before.
WORD = 15
OLD_START, NEW_START, COUNT = WORD, WORD - 1, 3
#: The word's two ``ت`` carriers, by their position in the word (0-based window word, character).
OLD_FIRST, OLD_SECOND = (0, 0), (0, 1)
NEW_FIRST, NEW_SECOND = (1, 0), (1, 1)


def _rows(panel) -> dict[str, dict]:
    return {row["id"]: row for row in panel[1]}


def _id_at(panel, carrier: tuple[int, int]) -> str:
    return next(site_id for site_id, row in _rows(panel).items()
                if panel_text(parse_panel_row(row, site_id)).carrier == carrier)


def _slice(panel, carrier: tuple[int, int]) -> tuple[dict, list[dict]]:
    """The panel cut down to the one site whose page carrier is ``carrier``."""
    draw = panel[0]
    site_id = _id_at(panel, carrier)
    return ({"items": [item for item in draw["items"] if item["item_id"] == site_id]},
            [_rows(panel)[site_id]])


def _carry(old_panel, new_panel, answers) -> dict[str, Verdict]:
    return truth_panel_carryover.carried_verdicts(
        old_panel[0], old_panel[1], new_panel[0], new_panel[1], answers)


@pytest.fixture(scope="module")
def old_panel():
    return _panel(LABEL, OLD_START, COUNT, CLIP)


@pytest.fixture(scope="module")
def new_panel():
    return _panel(LABEL, NEW_START, COUNT, CLIP)


@pytest.fixture(scope="module")
def answer(old_panel):
    site_id = _id_at(old_panel, OLD_FIRST)
    return site_id, Verdict(site_id, "fatha", "the word's first ت")


def test_the_two_fatha_carriers_of_one_letter_are_two_questions(new_panel):
    first, second = _id_at(new_panel, NEW_FIRST), _id_at(new_panel, NEW_SECOND)
    rows = _rows(new_panel)
    items = {item["item_id"]: item for item in new_panel[0]["items"]}

    assert first != second
    assert (items[first]["prescribed"], items[second]["prescribed"]) == ("fatha", "fatha")
    # The letter value alone could not tell them apart: both are the same reference letter.
    assert rows[first]["reference"][rows[first]["reference_index"]] == \
        rows[second]["reference"][rows[second]["reference_index"]]
    # With both carriers in one panel, no question is a duplicate of another.
    targets = truth_panel_carryover._targets(new_panel[1], new_panel[0])
    assert len(targets) == len(new_panel[1])


def test_an_answer_does_not_move_to_another_carrier_of_the_same_letter(old_panel, new_panel,
                                                                      answer):
    site_id, verdict = answer

    carried = _carry(old_panel, _slice(new_panel, NEW_SECOND), {site_id: verdict})

    assert carried == {}


def test_an_answer_carries_to_the_same_carrier_across_the_shifted_windows(old_panel, new_panel,
                                                                          answer):
    site_id, verdict = answer
    new_id = _id_at(new_panel, NEW_FIRST)

    carried = _carry(old_panel, new_panel, {site_id: verdict})

    assert set(carried) == {new_id}  # not the second ت's item
    assert carried[new_id] == Verdict(new_id, verdict.heard, verdict.note)
