"""What the ``.md`` must say before the pair is signed (#409, captions; principal r14 changes 2-4).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
The ``.md`` stays a pure function of the JSON bytes; every sentence below is in the prose of its
section (the lines that are not the section's compact JSON) or, for the take-log correction, in
the part of the ``.md`` before "Record values".

* **power.** Says that ``h4`` and ``h5`` are the share of the base - h448 gap a candidate must
  close for 80% power and are not probabilities; that ``product`` covers the seven margin guards
  only (G1 G2 G3 G6 G8 G9 X1) and assumes independence; and that it leaves out H1, G4, G5, X2,
  S3, S4 and G7.
* **flag_cause_split.** Labels the record's four values with the commit they were graded at
  (``pins.muraja_regression_commit``, 028bc51) and prints ``flag_cause_split.at_pin`` beside
  them labelled with ``pins.muraja_commit`` (18d300b4): shares as one-decimal percentages and
  counts with thousands separators. It says this is an anchor that no bar reads.
* **Take-log correction.** Names the two re-recorded takes (``mid_word:75:38:28`` correct,
  ``mid_word:84:5:4`` drop) and the pre-correction log digest. These are fixed text, not record
  values: the correction is history, and ``test_freeze_gen_captions`` checks them against the
  committed log.
"""

from __future__ import annotations

import json
import re

import pytest

from training import freeze_fixtures as fixtures
from training import freeze_render

PIN = "18d300b4f9fe15da9cf50108695849fc7c7c44fd"
REGRESSION = "028bc513eeb233caa7240a5c37c423da59f3d9d7"
PRE_CORRECTION_SHA256 = "50adf02fc7f3d549da4764ace968423395572ef30c9da971875317bbd0f4f863"


def _record() -> dict:
    """The draft's split (graded at 028bc51) and principal r14's split at the pin."""
    record = fixtures.valid_record()
    record["pins"]["muraja_commit"] = PIN
    record["pins"]["muraja_regression_commit"] = REGRESSION
    record["flag_cause_split"] = {
        "other_consonant_only_share": 0.6935683790111555,
        "tashkeel_only_share": 0.07629803057430105,
        "h448_only_words": 4454,
        "h448_only_other_consonant_only": 3336,
        "at_pin": {
            "h448_flagged_words": 7202,
            "other_consonant_only_share": 0.6914745903915579,
            "tashkeel_only_share": 0.07831158011663426,
            "h448_only_words": 4428,
            "h448_only_other_consonant_only": 3296,
        },
    }
    return record


def _md(record: dict) -> str:
    return freeze_render.render_md(freeze_render.serialize(record))


def _prose(md: str, heading: str) -> str:
    """The section's text without its compact JSON line."""
    body = md.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]
    return "\n".join(line for line in body.splitlines() if not line.startswith("{"))


# --- power -------------------------------------------------------------------------------------


def test_the_power_caption_says_h4_and_h5_are_gap_shares_not_probabilities():
    prose = _prose(_md(fixtures.valid_record()), "power")

    assert "h4" in prose and "h5" in prose
    assert re.search(r"not\s+(a\s+)?probabilit", prose, re.IGNORECASE), prose
    assert "80%" in prose
    assert "h448" in prose and "base" in prose
    assert re.search(r"\bgap\b", prose) and re.search(r"\bclose", prose)


def test_the_power_caption_says_the_product_covers_the_seven_margin_guards_only():
    prose = _prose(_md(fixtures.valid_record()), "power")

    assert "product" in prose
    for guard in ("G1", "G2", "G3", "G6", "G8", "G9", "X1"):
        assert guard in prose, guard
    assert re.search(r"independen", prose, re.IGNORECASE), prose


def test_the_power_caption_names_what_the_product_leaves_out():
    prose = _prose(_md(fixtures.valid_record()), "power")

    for left_out in ("H1", "G4", "G5", "X2", "S3", "S4", "G7"):
        assert re.search(rf"\b{left_out}\b", prose), left_out
    assert re.search(r"\b(leaves? out|omits?|excludes?|not cover|does not include)", prose), prose


def test_the_power_caption_does_not_change_the_printed_values():
    record = fixtures.valid_record()
    compact = json.dumps(record["power"], ensure_ascii=False, sort_keys=True)

    assert compact in _md(record).splitlines()


# --- the flag-cause split ----------------------------------------------------------------------


def test_the_cause_split_labels_the_commit_each_split_was_graded_at():
    prose = _prose(_md(_record()), "flag_cause_split")

    assert "028bc51" in prose and "18d300b4" in prose


def test_the_cause_split_prints_the_draft_values_beside_their_commit():
    prose = _prose(_md(_record()), "flag_cause_split")
    frame_line = next(line for line in prose.splitlines() if "028bc51" in line)

    for text in ("69.4%", "7.6%", "4,454", "3,336"):
        assert text in frame_line, (text, frame_line)


def test_the_cause_split_prints_principal_r14s_values_beside_the_pin():
    prose = _prose(_md(_record()), "flag_cause_split")
    pin_line = next(line for line in prose.splitlines() if "18d300b4" in line)

    # 0.69147 is 69.1% to one decimal; principal r14's "69.2%" is a rounding slip.
    for text in ("69.1%", "7.8%", "7,202", "4,428", "3,296"):
        assert text in pin_line, (text, pin_line)


def test_the_cause_split_calls_the_pin_split_an_anchor_no_bar_reads():
    prose = _prose(_md(_record()), "flag_cause_split")

    assert re.search(r"\banchor\b", prose, re.IGNORECASE), prose
    assert re.search(r"no bar\b", prose, re.IGNORECASE), prose


def test_the_cause_split_labels_follow_the_records_pins():
    record = _record()
    record["pins"]["muraja_commit"] = "abcdef0" + "1" * 33
    record["pins"]["muraja_regression_commit"] = "1234567" + "2" * 33

    prose = _prose(_md(record), "flag_cause_split")

    assert "abcdef0" in prose and "1234567" in prose
    assert "18d300b4" not in prose and "028bc51" not in prose


def test_the_cause_split_still_prints_the_records_value_line():
    record = _record()
    compact = json.dumps(record["flag_cause_split"], ensure_ascii=False, sort_keys=True)

    assert compact in _md(record).splitlines()


# --- the take-log correction -------------------------------------------------------------------


def _before_record_values(md: str) -> str:
    return md.split("\n## Record values\n", 1)[0]


def test_the_md_names_the_two_re_recorded_takes_with_their_intent():
    text = _before_record_values(_md(fixtures.valid_record()))
    by_site = {site: [line for line in text.splitlines() if site in line]
               for site in ("mid_word:75:38:28", "mid_word:84:5:4")}

    assert by_site["mid_word:75:38:28"] and by_site["mid_word:84:5:4"]
    assert any(re.search(r"\bcorrect\b", line) for line in by_site["mid_word:75:38:28"])
    assert any(re.search(r"\bdrop\b", line) for line in by_site["mid_word:84:5:4"])


def test_the_md_prints_the_pre_correction_log_digest():
    text = _before_record_values(_md(fixtures.valid_record()))

    assert PRE_CORRECTION_SHA256 in text
    assert re.search(r"re-?record", text, re.IGNORECASE), text


def test_the_correction_text_is_the_same_for_every_record():
    # A fixed disclosure, not a record value: it cannot drift with the JSON.
    plain = _before_record_values(_md(fixtures.valid_record()))
    other = _before_record_values(_md(_record()))

    for text in ("mid_word:75:38:28", "mid_word:84:5:4", PRE_CORRECTION_SHA256):
        assert text in plain and text in other


# --- the .md is still a function of the JSON bytes ---------------------------------------------


@pytest.mark.parametrize("make", [fixtures.valid_record, _record])
def test_the_md_is_a_function_of_the_json_bytes_alone(make):
    record = make()

    assert _md(record) == _md(json.loads(json.dumps(record)))
