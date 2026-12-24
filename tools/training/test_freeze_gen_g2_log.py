"""How G2's n is counted from the deliberate-take log (amendment A4; #409, round 2).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
Amendment A4: "recording ... may stop at any whole site with n >= 100 ``mid_word`` sites (both
takes kept)"; S4 mirrors the same n; the freeze records it. The log is ``takes.jsonl``, the
append-only rows of :data:`tadabur.deliberate_takes.ROW_FIELDS` (one JSON object per line); a
redo is a new row and the earlier take's row stays with ``kept`` false.

* ``training.freeze_calc.g2_site_count(rows) -> int`` counts the ``mid_word`` sites (the
  ``site_id`` is ``<stratum>:<surah>:<ayah>:<c1_index>``) that have a **kept** ``correct`` take
  and a **kept** ``drop`` take. A site with one kept intent only is not whole and does not count;
  ``final_wasl`` sites never count (A4's n is the mid-word list); a take that was redone
  (``kept`` false) is ignored. A site with two kept takes of one intent is a corrupt log: it
  raises ``ValueError`` naming the site, as ``tadabur.deliberate_takes.check_complete`` does for
  its own sites.
* ``freeze_calc.g2_site_count_from_log(path) -> int`` reads the ``takes.jsonl`` at ``path`` (blank
  lines skipped), refuses a row ``deliberate_takes.validate_row`` refuses, and counts as above.
  A file that does not exist raises ``FileNotFoundError``.

The count then goes through the existing :func:`freeze_calc.g2_s4`, whose 100-200 window refuses
anything outside it; this file checks the two compose.
"""

from __future__ import annotations

import json

import pytest

from tadabur import deliberate_takes
from training import freeze_calc

SHA = "a" * 64


def _row(site_id: str, intent: str, *, kept: bool = True, take_n: int = 1) -> dict:
    row = {"site_id": site_id, "intent": intent, "order": 1, "take_n": take_n, "device": "mac",
           "sha256": SHA, "duration": 3.5, "kept": kept,
           "audio_filename": deliberate_takes.take_filename(site_id, intent, take_n),
           "recorded_at": "2026-12-24T09:00:00+00:00"}
    deliberate_takes.validate_row(row)
    return row


def _whole(site_id: str) -> list[dict]:
    return [_row(site_id, "correct"), _row(site_id, "drop")]


def _mid_word(index: int) -> str:
    return f"mid_word:2:{index}:{index * 3}"


def test_a_site_with_both_takes_kept_counts_once():
    rows = _whole(_mid_word(1)) + _whole(_mid_word(2))

    assert freeze_calc.g2_site_count(rows) == 2


def test_an_empty_log_has_no_sites():
    assert freeze_calc.g2_site_count([]) == 0


def test_a_site_with_one_intent_kept_is_not_whole():
    rows = _whole(_mid_word(1)) + [_row(_mid_word(2), "correct")]
    rows += [_row(_mid_word(3), "drop")]

    assert freeze_calc.g2_site_count(rows) == 1


def test_final_wasl_sites_do_not_count():
    rows = _whole(_mid_word(1)) + _whole("final_wasl:2:7:21") + _whole("final_wasl:3:9:5")

    assert freeze_calc.g2_site_count(rows) == 1


def test_a_redone_take_is_ignored_and_its_replacement_counts():
    site = _mid_word(1)
    rows = [_row(site, "correct", kept=False, take_n=1), _row(site, "correct", take_n=2),
            _row(site, "drop")]

    assert freeze_calc.g2_site_count(rows) == 1


def test_a_site_whose_only_take_of_an_intent_was_redone_is_not_whole():
    site = _mid_word(1)
    rows = [_row(site, "correct"), _row(site, "drop", kept=False, take_n=1)]

    assert freeze_calc.g2_site_count(rows) == 0


def test_the_count_does_not_depend_on_row_order():
    rows = [_row(_mid_word(2), "drop"), _row(_mid_word(1), "correct"),
            _row(_mid_word(2), "correct"), _row(_mid_word(1), "drop")]

    assert freeze_calc.g2_site_count(rows) == 2
    assert freeze_calc.g2_site_count(list(reversed(rows))) == 2


def test_two_kept_takes_of_one_intent_are_a_corrupt_log_naming_the_site():
    site = _mid_word(4)
    rows = _whole(site) + [_row(site, "drop", take_n=2)]

    with pytest.raises(ValueError, match=site):
        freeze_calc.g2_site_count(rows)


# --- reading the log --------------------------------------------------------------------------


def _write_log(tmp_path, rows: list[dict]):
    path = tmp_path / "takes.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + "\n", encoding="utf-8")
    return path


def test_the_count_is_read_from_the_log_file(tmp_path):
    rows = [row for index in range(1, 121) for row in _whole(_mid_word(index))]
    rows += _whole("final_wasl:2:7:21")

    n = freeze_calc.g2_site_count_from_log(_write_log(tmp_path, rows))

    assert n == 120
    g2, s4 = freeze_calc.g2_s4(n)
    assert (g2["n_mid_word"], g2["margin_pts"], s4["ceiling_sites"]) == (120, -20, 6)


def test_the_log_of_160_sites_gives_the_smaller_margin(tmp_path):
    rows = [row for index in range(1, 161) for row in _whole(_mid_word(index))]

    n = freeze_calc.g2_site_count_from_log(_write_log(tmp_path, rows))

    assert freeze_calc.g2_s4(n)[0]["margin_pts"] == -15


def test_a_log_under_100_whole_sites_cannot_be_frozen(tmp_path):
    rows = [row for index in range(1, 100) for row in _whole(_mid_word(index))]

    n = freeze_calc.g2_site_count_from_log(_write_log(tmp_path, rows))

    assert n == 99
    with pytest.raises(ValueError, match="100"):
        freeze_calc.g2_s4(n)


def test_a_row_the_take_log_schema_refuses_is_refused_when_reading(tmp_path):
    bad = {**_row(_mid_word(1), "correct"), "intent": "shout"}

    with pytest.raises(ValueError, match="intent"):
        freeze_calc.g2_site_count_from_log(_write_log(tmp_path, [bad]))


def test_a_missing_log_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        freeze_calc.g2_site_count_from_log(tmp_path / "takes.jsonl")
