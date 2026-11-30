"""The dial carve's refusal boundary (#338 phase 1): a phonetizer refusal skips, a bug raises.

``truth_panel._look_inputs``'s provider reaches the phonetizer before it can wrap a failure in
:class:`tadabur.truth_panel.UnphraseableRow`, and ``hafs_phonetizer.phonetize`` raises
``KeyError`` / ``IndexError`` / ``ValueError`` on the ayat it cannot handle. One such ayah in
the real fresh.look slice must be a counted ``unphraseable`` skip, never a frame that aborts --
and anything else the provider raises must still abort, so a real defect is not hidden as a
skip.
"""

from __future__ import annotations

import pytest

from tadabur import tlog_pool
from tadabur import truth_panel_fixtures as fx
from training.confidence_dial_fresh import carve_frame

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
