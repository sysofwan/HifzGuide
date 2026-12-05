"""Acceptance tests for carrying the owner's #340 answers over to the redrawn panel.

Committed before ``tadabur.truth_panel_carryover`` exists and **locked**: later turns may add tests but
never weaken or rewrite these. The first panel showed every window one word late, so its 26 answers
were given on the wrong words. The redraw has new item ids; an answer carries over only when the new
item is the same question about the same audio.

Contract this file pins
-----------------------
``carried_verdicts(old_draw, old_worklist, new_draw, new_worklist, answers) -> dict[str, Verdict]``

* ``old_draw`` / ``new_draw`` are the parsed ``draw.json`` manifests, ``old_worklist`` /
  ``new_worklist`` the parsed rows of ``worklist.jsonl`` (plain dicts), ``answers`` the old panel's
  verdicts as :func:`tadabur.listening_session.read_verdicts` returns them (keyed by old site id).
* The result maps each **new** site id to a ``Verdict`` carrying that new id and the old answer's
  ``heard`` and ``note`` verbatim.
* A site answer carries over to the new site with the same clip (``audio_sha256``), the same ayah
  (``surah_ayah``), the same target word **by its number in the ayah, not by its text** (2:155 recites
  ``من`` at words 3 and 7), the same prescribed mark and the same carrier letter. The two panels'
  windows start at different words, so the number is recovered from the window each worklist row's
  reference was realized from (:func:`tadabur.truth_panel_worklist.panel_text` does the same).
  Anything that differs is not carried; an old answer with no such new site is dropped.
* An answer whose id is not an item of ``old_draw`` is a ``ValueError``: a snapshot that does not
  belong to the old draw must not be carried silently.

The fixture is real: 2:155 through the real phonetizer, the old (one word late) window and the new one,
so the carrier letters and the wasl hamza the window start adds are the phonetizer's own.
"""

from __future__ import annotations

import bisect

import pytest

from tadabur import truth_panel
from tadabur.listening_session import Verdict
from tadabur.truth_panel_worklist import SITE, blind_row

pytest.importorskip("hafs_phonetizer")
from tadabur import truth_panel_carryover  # noqa: E402  (needs the phonetizer's environment)
from tadabur.listening_session import uthmani_tanween  # noqa: E402
from tadabur.waqf_segments import hafs_segment_reference, uthmani_words  # noqa: E402

LABEL = "2:155"
CLIP = "a" * 64
OTHER_CLIP = "b" * 64
#: The first draw's window of the span 3-7 (0-based start 3) and the corrected one (start 2).
OLD_START, NEW_START, COUNT = 3, 2, 5


def _panel(label: str, start: int, count: int, clip: str) -> tuple[dict, list[dict], dict]:
    """A one-clip panel holding every item of ``label``'s words ``[start:start + count]``.

    Returns its ``draw.json`` manifest, its worklist rows and, per item id, the target the item
    questions as an independent oracle sees it: ``(word number, prescribed, carrier letter)``."""
    window = uthmani_words(label)[start:start + count]
    reference, offsets = hafs_segment_reference()(window)
    tanween = uthmani_tanween()(label)[start:start + count]
    row = {"split": "clean", "shard_file": "shard-0", "row": 0, "group_key": "g0",
           "assigned_label": label, "audio_sha256": clip, "label_source": "both",
           "id_floor_ok": True, "straddles": False}
    frame = truth_panel.build_frame([row], {("clean", "shard-0", 0): "teacher"},
                                    reference_of=lambda _: (reference, list(offsets), tanween))
    manifest = truth_panel.draw_panel(
        frame, seed="carryover-test", sizes={"random": 0, "teacher_flagged": 0,
                                             "teacher_passed": len(frame)},
        is_flagged=lambda item: False)
    worklist = [blind_row(item) for item in frame]
    targets = {
        item["item_id"]: (start + bisect.bisect_right(offsets, item["reference_index"]) - 1,
                          item["prescribed"], reference[item["reference_index"]])
        for item in frame if item["kind"] == SITE}
    return manifest, worklist, targets


def _answers(targets: dict) -> dict[str, Verdict]:
    """One distinguishable answer per old site."""
    return {site_id: Verdict(site_id, "fatha" if number % 2 else "unclear", f"note {number}")
            for number, site_id in enumerate(sorted(targets))}


@pytest.fixture(scope="module")
def old_panel():
    return _panel(LABEL, OLD_START, COUNT, CLIP)


@pytest.fixture(scope="module")
def new_panel():
    return _panel(LABEL, NEW_START, COUNT, CLIP)


def _carry(old_panel, new_panel, answers) -> dict[str, Verdict]:
    (old_draw, old_worklist, _), (new_draw, new_worklist, _) = old_panel, new_panel
    return truth_panel_carryover.carried_verdicts(
        old_draw, old_worklist, new_draw, new_worklist, answers)


def test_the_two_windows_overlap_in_sites_but_each_holds_ones_the_other_lacks(old_panel, new_panel):
    """The fixture's premise: carrying is a real intersection, not all-or-nothing."""
    old_targets, new_targets = set(old_panel[2].values()), set(new_panel[2].values())

    assert len(old_panel[2]) == len(old_targets) and len(new_panel[2]) == len(new_targets)
    assert old_targets & new_targets
    assert old_targets - new_targets   # the wasl hamza the old window start adds
    assert new_targets - old_targets   # word 3, which the old window never showed


def test_an_answer_carries_to_the_new_site_with_the_same_clip_word_mark_and_letter(
        old_panel, new_panel):
    answers = _answers(old_panel[2])
    new_by_target = {target: site_id for site_id, target in new_panel[2].items()}

    carried = _carry(old_panel, new_panel, answers)

    expected = {
        new_by_target[target]: Verdict(new_by_target[target], answers[site_id].heard,
                                       answers[site_id].note)
        for site_id, target in old_panel[2].items() if target in new_by_target}
    assert carried == expected
    assert carried  # not vacuous
    assert all(site_id in new_panel[2] for site_id in carried)


def test_the_same_word_text_at_another_word_number_is_not_the_same_target(old_panel, new_panel):
    """2:155 recites ``من`` at words 3 and 7 (0-based 2 and 6): only the word-7 kasra is in both
    windows, so the new window's word-3 kasra is a new question, not the old one's."""
    kasras = {target[0]: site_id for site_id, target in new_panel[2].items()
              if target[1] == "kasra"}
    assert set(kasras) == {2, 6}
    assert {target[0] for target in old_panel[2].values() if target[1] == "kasra"} == {6}

    carried = _carry(old_panel, new_panel, _answers(old_panel[2]))

    assert kasras[6] in carried
    assert kasras[2] not in carried


def test_nothing_carries_to_the_same_ayah_on_another_clip(old_panel):
    other_clip = _panel(LABEL, NEW_START, COUNT, OTHER_CLIP)

    assert _carry(old_panel, other_clip, _answers(old_panel[2])) == {}


def test_nothing_carries_to_another_ayah_even_on_the_same_clip(old_panel):
    other_ayah = _panel("2:156", 0, 4, CLIP)

    assert _carry(old_panel, other_ayah, _answers(old_panel[2])) == {}


def test_an_old_site_without_an_answer_carries_nothing(old_panel, new_panel):
    answers = _answers(old_panel[2])
    new_targets = set(new_panel[2].values())
    shared = next(site_id for site_id in sorted(answers) if old_panel[2][site_id] in new_targets)

    carried = _carry(old_panel, new_panel, {shared: answers[shared]})

    assert [verdict.note for verdict in carried.values()] == [answers[shared].note]


def test_an_answer_that_is_not_an_item_of_the_old_draw_is_refused(old_panel, new_panel):
    stray = {"0" * 16: Verdict("0" * 16, "fatha", "")}

    with pytest.raises(ValueError, match="0000000000000000"):
        _carry(old_panel, new_panel, stray)


def test_carrying_is_deterministic_and_independent_of_the_answers_order(old_panel, new_panel):
    answers = _answers(old_panel[2])
    reversed_answers = dict(reversed(list(answers.items())))

    assert _carry(old_panel, new_panel, answers) == _carry(old_panel, new_panel, reversed_answers)
