"""The dial carve's own edges (#338 phase 1): provider refusals and the window placement.

``truth_panel._look_inputs``'s provider reaches the phonetizer before it can wrap a failure in
:class:`tadabur.truth_panel.UnphraseableRow`, and ``hafs_phonetizer.phonetize`` raises
``KeyError`` / ``IndexError`` / ``ValueError`` on the ayat it cannot handle. One such ayah in
the real fresh.look slice must be a counted ``unphraseable`` skip, never a frame that aborts --
and anything else the provider raises must still abort.

The placement is read from the identifier's window through Muraja's own ``word_map``, not by
aligning the realized reference's text: the phonetizer writes a prothetic hamza on a segment's
first word, so string edges are not word edges. The unit cases below pin that mapping, the skip
of the ayah-number marker, the refusal of a reference two windows disagree on, and the refusal
of a reference the provider never built.
"""

from __future__ import annotations

import pytest

from tadabur import tlog_ident, tlog_pool, truth_panel
from tadabur import truth_panel_fixtures as fx
from training.confidence_dial_fresh import (
    ParityStop,
    carve_frame,
    item_key,
    window_placement,
)

REFERENCE = "بَنَ"
OFFSETS = [0, 2, 4]


def _rows(count: int) -> list[dict]:
    template = fx.look_rows()[0]
    return [{**template, "row": n, "audio_path": f"1_1_{n:09d}.flac", "group_key": f"g{n}",
             "u": n} for n in range(count)]


def _carve(rows, provider):
    return carve_frame(
        rows, decodes={tlog_pool.row_key(row): REFERENCE for row in rows},
        reference_of=provider, muraja_placement=lambda surah, ayah, reference: (1, 2))


def test_a_phonetizer_refusal_is_a_counted_unphraseable_skip_not_an_abort():
    rows = _rows(3)

    def provider(row):
        if row["row"] == 1:
            raise KeyError("ش")
        return REFERENCE, list(OFFSETS), [False, False]

    frame = _carve(rows, provider)
    assert frame.skipped == {"unphraseable": 1}
    assert [tlog_pool.row_key(item.row) for item in frame.rows] == [
        tlog_pool.row_key(row) for row in (rows[0], rows[2])]


def test_a_provider_bug_that_is_not_a_refusal_still_aborts():
    def provider(row):
        raise TypeError("a programming error, not an unphraseable row")

    with pytest.raises(TypeError):
        _carve(_rows(1), provider)


class _Text:
    """``MurajaText.phoneme_word`` for a fixed ``word_map``; a missing printed word raises."""

    def __init__(self, mapping: dict[tuple[int, int, int], int]) -> None:
        self.mapping = mapping

    def phoneme_word(self, surah: int, ayah: int, text_word: int) -> int:
        try:
            return self.mapping[(surah, ayah, text_word)]
        except KeyError:
            raise KeyError(f"{surah}:{ayah} has no printed word {text_word}") from None


def _facts(row: int, *, word_from: int, word_to: int, straddles: bool = False,
           label: str = "1:1") -> dict:
    return {"split": "clean", "shard_file": "s", "row": row, "assigned_label": label,
            "word_from": word_from, "word_to": word_to, "straddles": straddles}


def _provider(references: dict[int, str]):
    def reference_of(facts):
        try:
            reference = references[facts["row"]]
        except KeyError:
            raise truth_panel.UnphraseableRow(f"row {facts['row']} has no reference") from None
        return reference, [0, 1], [False]

    return reference_of


def test_a_window_is_placed_by_its_printed_words_phoneme_words():
    # The ident tree's span is 1-based and inclusive, as is word_map's text_word.
    text = _Text({(1, 1, 1): 2, (1, 1, 2): 3, (1, 1, 3): 4})
    place = window_placement(
        text, [_facts(0, word_from=1, word_to=3)], _provider({0: "REALIZED"}))
    assert place(1, 1, "REALIZED") == (2, 3)


def test_the_placement_does_not_shift_the_one_based_span():
    text = _Text({(1, 1, 1): 2, (1, 1, 2): 3})
    place = window_placement(
        text, [_facts(0, word_from=1, word_to=2)], _provider({0: "REALIZED"}))
    assert place(1, 1, "REALIZED") == (2, 2)  # words 1..2, never 2..3


def test_the_ayah_number_marker_is_not_a_recited_word():
    text = _Text({(1, 1, 4): 4})  # printed word 5 is the marker, with no phoneme word
    place = window_placement(
        text, [_facts(0, word_from=4, word_to=5)], _provider({0: "REALIZED"}))
    assert place(1, 1, "REALIZED") == (4, 1)


def test_a_reference_two_windows_disagree_on_is_refused():
    text = _Text({(1, 1, 1): 2, (1, 1, 2): 5})
    place = window_placement(
        text, [_facts(0, word_from=1, word_to=1), _facts(1, word_from=2, word_to=2)],
        _provider({0: "SAME", 1: "SAME"}))
    assert place(1, 1, "SAME") == (1, 0)


def test_a_row_the_model_never_confirmed_is_not_in_the_frame():
    rows = _rows(2)
    rows[0] = {**rows[0], "label_source": tlog_ident.FILENAME}
    frame = _frame_of(rows)
    assert frame.skipped == {"not_confirmed": 1}
    assert [item.row["row"] for item in frame.rows] == [1]


def test_a_reference_the_provider_never_built_is_refused():
    place = window_placement(_Text({}), [], _provider({}))
    assert place(1, 1, "REALIZED") == (1, 0)


# --- the panel's frame and a refusal the producer finds only after its decode ------------------
def _frame_of(rows):
    """The carve for rows whose two realized words Muraja reads as two words."""
    return carve_frame(
        rows, decodes={tlog_pool.row_key(row): REFERENCE for row in rows},
        reference_of=lambda facts: (REFERENCE, list(OFFSETS), [False, False]),
        muraja_placement=lambda surah, ayah, reference: (1, 2))


def _whole_frame(count: int):
    return _frame_of(_rows(count))


def test_a_post_decode_refusal_is_counted_like_a_carve_skip():
    frame = _whole_frame(60)
    refused = [item_key(row) for row in _rows(60)[:1]]

    kept = frame.without(refused, reason="frames_short")

    assert kept.skipped == {**frame.skipped, "frames_short": 1}
    assert len(kept.rows) == 59
    assert (kept.look_rows, frame.summary()["items"]) == (60, 60)  # the frame itself is untouched


def test_the_budget_stops_a_post_decode_refusal_above_two_percent():
    frame = _whole_frame(60)
    refused = [item_key(row) for row in _rows(60)[:2]]

    with pytest.raises(ParityStop, match=r"2 of 60"):
        frame.without(refused, reason="frames_short")


def test_a_key_in_no_frame_row_is_refused_rather_than_miscounted():
    frame = _whole_frame(2)

    with pytest.raises(ValueError, match="in no frame row"):
        frame.without(["clean:nowhere:0"], reason="frames_short")
