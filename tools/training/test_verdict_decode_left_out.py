"""The carve keeps the rows it leaves out (#410, first PR), locked.

The frame list names every manifest row, so the carve must remember the rows it refuses and why.
``confidence_dial_fresh.carve_frame`` only counted them. It now also returns them, and the
producer's own refusal (``Frame.without``, the ``frames_short`` of a decode) does the same.

Contract this file pins (``training.confidence_dial_fresh``)
------------------------------------------------------------
* ``LeftOut(row, reason)``: a frozen record of one refused manifest row and its reason from
  ``SKIP_REASONS``.
* ``Frame.left_out``: a tuple of ``LeftOut``, default ``()``. ``carve_frame`` fills it with every
  row it skips, one entry per row, under the reason it counts in ``Frame.skipped``.
  ``Frame.without(keys, reason=...)`` adds the rows it removes, under that reason.
* Nothing about the fresh.look output moves: ``Frame.summary()`` is still the four keys the
  committed manifests carry, so their bytes do not change.
"""

from __future__ import annotations

from collections import Counter

from tadabur import tlog_ident, tlog_pool
from tadabur import truth_panel_fixtures as fx
from training.confidence_dial_fresh import FRAMES_SHORT, LeftOut, carve_frame, item_key

REFERENCE = "بَنَ"
OFFSETS = [0, 2, 4]


def _rows(count: int) -> list[dict]:
    template = fx.look_rows()[0]
    return [{**template, "row": n, "audio_path": f"1_1_{n:09d}.flac", "group_key": f"g{n}",
             "u": n} for n in range(count)]


def _carve(rows, *, decodes=None):
    decodes = {tlog_pool.row_key(row): REFERENCE for row in rows} if decodes is None else decodes
    return carve_frame(rows, decodes=decodes,
                       reference_of=lambda row: (REFERENCE, list(OFFSETS), [False, False]),
                       muraja_placement=lambda surah, ayah, reference: (3, 2))


def _mixed() -> list[dict]:
    rows = _rows(8)
    rows[1] = {**rows[1], "straddles": True}
    rows[2] = {**rows[2], "assigned_label": None}
    rows[3] = {**rows[3], "label_source": tlog_ident.FILENAME}
    return rows


def test_every_skipped_row_is_kept_with_the_reason_it_is_counted_under():
    rows = _mixed()
    undecoded = {tlog_pool.row_key(row): REFERENCE for row in rows if row["row"] != 4}
    frame = _carve(rows, decodes=undecoded)
    assert {item_key(left.row): left.reason for left in frame.left_out} == {
        item_key(rows[1]): "straddles", item_key(rows[2]): "no_ayah",
        item_key(rows[3]): "not_confirmed", item_key(rows[4]): "not_decoded"}
    assert Counter(left.reason for left in frame.left_out) == Counter(frame.skipped)


def test_a_left_out_row_is_the_manifest_row_itself():
    rows = _mixed()
    frame = _carve(rows)
    assert [left.row for left in frame.left_out if left.reason == "straddles"] == [rows[1]]


def test_a_frame_that_skips_nothing_leaves_nothing_out():
    assert _carve(_rows(3)).left_out == ()


def test_without_adds_the_rows_it_removes_under_its_reason():
    rows = _rows(60)
    frame = _carve(rows).without([item_key(rows[7])], reason=FRAMES_SHORT)
    assert [(item_key(left.row), left.reason) for left in frame.left_out] == [
        (item_key(rows[7]), FRAMES_SHORT)]
    assert item_key(rows[7]) not in {item_key(record.row) for record in frame.rows}


def test_the_summary_keeps_its_four_keys():
    frame = _carve(_mixed())
    assert set(frame.summary()) == {"look_rows", "items", "gating_items", "skipped"}
