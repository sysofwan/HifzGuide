"""The captions' record boundary and the take-log disclosure (self-check r1 S1.1).

The schema accepts a bare four-key ``flag_cause_split`` (locked
``test_the_bare_four_key_split_is_still_accepted_by_the_schema``), so rendering a record without
``at_pin`` must refuse with a clear ``ValueError`` naming ``flag_cause_split.at_pin`` instead of
crashing with ``KeyError``; ``write_freeze`` writes nothing in that case. The take-log correction
also states that both re-records were made at the owner's request (misread takes) and before any
model decoded a take.
"""

from __future__ import annotations

import re

import pytest

from training import freeze_fixtures as fixtures
from training import freeze_record, freeze_render


def _bare_split_record() -> dict:
    record = fixtures.valid_record()
    del record["flag_cause_split"]["at_pin"]
    return record


def test_a_bare_split_record_still_passes_the_schema():
    assert freeze_record.validate(_bare_split_record()) is None


def test_rendering_a_bare_split_record_refuses_naming_the_missing_anchor():
    data = freeze_render.serialize(_bare_split_record())

    with pytest.raises(ValueError, match=r"flag_cause_split\.at_pin"):
        freeze_render.render_md(data)


def test_writing_a_bare_split_record_refuses_before_writing_any_file(tmp_path):
    out = tmp_path / "docs"

    with pytest.raises(ValueError, match=r"flag_cause_split\.at_pin"):
        freeze_render.write_freeze(_bare_split_record(), out)

    assert not out.exists() or not any(out.iterdir())


def test_the_take_log_correction_states_the_owner_request_and_timing():
    record = fixtures.valid_record()
    md = freeze_render.render_md(freeze_render.serialize(record))
    text = md.split("\n## Record values\n", 1)[0]

    assert re.search(r"owner'?s? request", text, re.IGNORECASE), text
    assert re.search(r"misread takes", text, re.IGNORECASE), text
    assert re.search(r"before any model decoded a take", text, re.IGNORECASE), text
