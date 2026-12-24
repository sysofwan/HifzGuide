"""G2's n against the committed site list and A4's file-order rule (#409, round 2 corrections).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (amendment A4; architect r27 C1)
--------------------------------------------------------
A4 fixes the population (the committed 210-row list ``deliberate_sites``) and the order:
"Recording proceeds in file order and may stop at any whole site with n >= 100 ``mid_word``
sites (both takes kept)". ``training.freeze_calc.g2_n(rows, site_ids) -> int``, where ``rows`` are
the take log's rows and ``site_ids`` the ``mid_word`` site ids of the list in file order:

* n is the length of the longest prefix of ``site_ids`` whose sites are all whole (a kept
  ``correct`` take and a kept ``drop`` take; a redone take, ``kept`` false, is ignored);
* a whole site after the first site that is not whole breaks file order: ``ValueError`` naming
  that first missing site, whether it was partly recorded or never recorded;
* a trailing partial site (recording stopped mid-site) is ignored;
* a kept ``mid_word`` take whose site is not on the list is refused, naming it;
* ``final_wasl`` rows are not counted and never break the prefix, wherever they fall in the log;
* two kept takes of one intent in a site are a corrupt log: ``ValueError`` naming the site.

``g2_site_count`` (see ``test_freeze_gen_g2_log.py``) stays a helper; the generator uses ``g2_n``.
"""

from __future__ import annotations

import pytest

from tadabur import deliberate_takes
from training import freeze_calc

SHA = "a" * 64
LIST = [f"mid_word:2:{index}:{index * 3}" for index in range(1, 201)]


def _row(site_id: str, intent: str, *, kept: bool = True, take_n: int = 1) -> dict:
    row = {"site_id": site_id, "intent": intent, "order": 1, "take_n": take_n, "device": "mac",
           "sha256": SHA, "duration": 3.5, "kept": kept,
           "audio_filename": deliberate_takes.take_filename(site_id, intent, take_n),
           "recorded_at": "2026-12-24T09:00:00+00:00"}
    deliberate_takes.validate_row(row)
    return row


def _whole(site_id: str) -> list[dict]:
    return [_row(site_id, "correct"), _row(site_id, "drop")]


def _log(sites) -> list[dict]:
    return [row for site in sites for row in _whole(site)]


def test_n_is_the_length_of_the_recorded_prefix_of_the_list():
    assert freeze_calc.g2_n(_log(LIST[:120]), LIST) == 120


def test_an_empty_log_has_no_sites():
    assert freeze_calc.g2_n([], LIST) == 0


def test_n_feeds_the_signed_margin_and_s4():
    n = freeze_calc.g2_n(_log(LIST[:160]), LIST)

    g2, s4 = freeze_calc.g2_s4(n)

    assert (n, g2["margin_pts"], s4["ceiling_sites"]) == (160, -15, 8)


def test_a_whole_site_after_a_partial_one_breaks_file_order_naming_the_partial_site():
    rows = _log(LIST[:99]) + [_row(LIST[99], "correct")] + _log(LIST[100:130])

    with pytest.raises(ValueError, match=LIST[99]):
        freeze_calc.g2_n(rows, LIST)


def test_a_whole_site_after_a_site_never_recorded_breaks_file_order_naming_it():
    rows = _log(LIST[:99]) + _log(LIST[100:130])

    with pytest.raises(ValueError, match=LIST[99]):
        freeze_calc.g2_n(rows, LIST)


def test_a_site_whose_only_take_of_an_intent_was_redone_counts_as_not_whole():
    rows = (_log(LIST[:99]) + [_row(LIST[99], "correct"),
                               _row(LIST[99], "drop", kept=False, take_n=1)]
            + _log(LIST[100:110]))

    with pytest.raises(ValueError, match=LIST[99]):
        freeze_calc.g2_n(rows, LIST)


def test_a_redone_take_is_replaced_by_its_kept_successor():
    site = LIST[100]
    rows = (_log(LIST[:100]) + [_row(site, "correct", kept=False, take_n=1),
                                _row(site, "correct", take_n=2), _row(site, "drop")])

    assert freeze_calc.g2_n(rows, LIST) == 101


def test_a_trailing_partial_site_is_ignored():
    rows = _log(LIST[:120]) + [_row(LIST[120], "correct")]

    assert freeze_calc.g2_n(rows, LIST) == 120


def test_a_mid_word_take_that_is_not_on_the_list_is_refused_naming_it():
    stray = "mid_word:9:9:99"
    rows = _log(LIST[:100]) + _whole(stray)

    with pytest.raises(ValueError, match=stray):
        freeze_calc.g2_n(rows, LIST)


def test_an_off_list_take_is_refused_even_when_it_is_the_only_row():
    with pytest.raises(ValueError, match="mid_word:9:9:99"):
        freeze_calc.g2_n([_row("mid_word:9:9:99", "drop")], LIST)


def test_final_wasl_sites_interleaved_in_the_log_do_not_break_or_extend_the_prefix():
    finals = [f"final_wasl:3:{index}:{index}" for index in range(1, 11)]
    rows = []
    for index, site in enumerate(LIST[:110]):
        rows += _whole(site)
        if index % 11 == 5:
            rows += _whole(finals[index // 11])

    assert freeze_calc.g2_n(rows, LIST) == 110


def test_a_partial_final_wasl_site_does_not_matter():
    rows = _log(LIST[:100]) + [_row("final_wasl:3:1:1", "correct")]

    assert freeze_calc.g2_n(rows, LIST) == 100


def test_the_count_does_not_depend_on_the_order_of_the_rows_in_the_log():
    rows = list(reversed(_log(LIST[:105])))

    assert freeze_calc.g2_n(rows, LIST) == 105


def test_two_kept_takes_of_one_intent_are_a_corrupt_log_naming_the_site():
    rows = _log(LIST[:5]) + [_row(LIST[2], "drop", take_n=2)]

    with pytest.raises(ValueError, match=LIST[2]):
        freeze_calc.g2_n(rows, LIST)
