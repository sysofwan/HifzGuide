"""The ``.md`` discloses what the arm-decode scan cannot see in qdat output (#409, reviewer r1 R1.6).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (architect r27 §4; amendment A5)
---------------------------------------------------------
Architect r27 accepted that the scan does not recognise the qdat decoder's report-only layout
(``nonpro_eval/report.json`` with ``decodes.<model>.jsonl.gz``: no manifest, no ``eval``
provenance) on the condition that the ``.md`` says so. ``freeze_render.render_md`` prints a short
A5 note, outside the raw "Record values" block, that

* names the layout (``nonpro_eval/report.json`` and ``decodes.<model>.jsonl.gz``) and qdat;
* says the scan of committed artifacts does not establish "no arm decoded" for it;
* says the guard and the operator's attestation cover it.

The note is a function of the code only (the same for every record), so the ``.md`` stays a pure
function of the JSON bytes. The scan itself is not broadened (``test_freeze_gen_scan*.py``).
"""

from __future__ import annotations

import re

from training import freeze_fixtures as fixtures
from training import freeze_render


def _md(record: dict) -> str:
    return freeze_render.render_md(freeze_render.serialize(record))


def _outside_record_values(md: str) -> str:
    return md.split("\n## Record values\n", 1)[0]


def _note(md: str) -> str:
    """The paragraph-sized block of the ``.md`` (outside Record values) that names the layout."""
    blocks = re.split(r"\n(?=## )", _outside_record_values(md))
    named = [block for block in blocks if "nonpro_eval/report.json" in block]
    assert len(named) == 1, "the A5 scan limitation is not disclosed in exactly one section"
    return named[0]


def test_the_md_names_the_qdat_layout_the_scan_does_not_recognise():
    note = _note(_md(fixtures.valid_record()))

    assert "qdat" in note
    assert "decodes.<model>.jsonl.gz" in note


def test_the_md_says_the_scan_does_not_establish_the_attestation_for_that_layout():
    note = _note(_md(fixtures.valid_record()))

    assert "A5" in note
    assert re.search(r"scan", note, re.IGNORECASE)
    assert re.search(r"does not (establish|prove|show|cover|see|recognis|recogniz)|"
                     r"cannot (establish|prove|show|see)|not (establish|prove)", note,
                     re.IGNORECASE), note


def test_the_md_says_the_guard_and_the_operators_attestation_cover_it():
    note = _note(_md(fixtures.valid_record()))

    assert re.search(r"guard", note, re.IGNORECASE)
    assert re.search(r"attest", note, re.IGNORECASE)


def test_the_note_is_the_same_for_every_record():
    other = fixtures.valid_record()
    other["g2"] = {**other["g2"], "n_mid_word": 150}

    assert _note(_md(fixtures.valid_record())) == _note(_md(other))


def test_the_note_is_not_part_of_the_record_values_block():
    md = _md(fixtures.valid_record())

    assert "nonpro_eval/report.json" in _outside_record_values(md)
    assert "nonpro_eval/report.json" not in md.split("\n## Record values\n", 1)[1]
