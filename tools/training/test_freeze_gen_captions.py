"""The flag-cause split at the pin, and the take-log correction the ``.md`` names (#409, captions).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (principal r14, required changes 3 and 4)
------------------------------------------------------------------
* ``freeze_calc.flag_cause_at_pin(sizing_rows) -> dict`` is the same split as
  ``flag_cause_split`` (prereg §6, disclosure 5) read from the committed sizing words, which were
  graded at the pin (18d300b4), not from the look frame (graded at 028bc51). It joins the two
  models' **strict** rows by ``(key, word)`` and returns the four ``flag_cause_split`` keys plus
  ``h448_flagged_words``, the number of words h448 flags. The ``shipped_default`` rows are not
  read. On the committed files it gives principal r14's 7,202 flags, 4,428 h448-only words,
  3,296 of them other-consonant-only, shares 0.6915 and 0.0783.
* ``record["flag_cause_split"]`` keeps its four keys and values and gains ``at_pin``: the five
  keys above. ``freeze_record.validate`` checks ``at_pin``'s types when it is present. It cannot
  require it: the locked ``test_freeze_gen_calc`` validates the bare four-key split. The
  generator's own gate is ``clean_tlog_freeze.assemble_record``, which refuses a
  ``flag_cause_split`` section without ``at_pin``.
* The take log's correction (README "The recorded takes"): reverting the two ``kept`` edits and
  dropping the two appended rows reproduces the digest the ``.md`` prints. That digest and the
  two takes are fixed text in the renderer (``test_freeze_gen_captions_render``); this file
  checks them against the committed log.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tadabur import substitution_sizing
from tadabur.look_mistake_frame import FRAME_PATH, read_frame
from training import clean_tlog_freeze, freeze_calc, freeze_record
from training import freeze_fixtures as fixtures
from training import test_freeze_gen_assembly as assembly

REPO = Path(__file__).resolve().parents[2]
TAKE_LOG = REPO / "tools" / "tadabur" / "deliberate_takes" / "takes.jsonl"
PRE_CORRECTION_SHA256 = "50adf02fc7f3d549da4764ace968423395572ef30c9da971875317bbd0f4f863"
RE_RECORDED = (("mid_word:75:38:28", "correct"), ("mid_word:84:5:4", "drop"))
AT_PIN_KEYS = ("h448_flagged_words", "other_consonant_only_share", "tashkeel_only_share",
               "h448_only_words", "h448_only_other_consonant_only")


# --- the split at the pin ----------------------------------------------------------------------


def _row(model, key, word, causes, *, flagged=True, scoring="strict") -> dict:
    return {"model": model, "key": key, "word": word, "scoring": scoring,
            "flagged": flagged, "causes": list(causes), "graded": True}


def _pair(word, base_causes, h448_causes, *, base_flagged=None, h448_flagged=True,
          scoring="strict") -> list[dict]:
    base_flagged = bool(base_causes) if base_flagged is None else base_flagged
    return [_row("base", "k", word, base_causes, flagged=base_flagged, scoring=scoring),
            _row("h448", "k", word, h448_causes, flagged=h448_flagged, scoring=scoring)]


def test_the_split_at_the_pin_counts_strict_rows_joined_by_key_and_word():
    rows = [
        *_pair(1, [], ["other_consonant"]),                               # h448-only
        *_pair(2, [], ["other_consonant"]),                               # h448-only
        *_pair(3, [], ["tashkeel"]),                                      # h448-only
        *_pair(4, [], ["other_consonant", "tashkeel"]),                   # h448-only, mixed
        *_pair(5, ["tashkeel"], ["other_consonant"]),                     # both flag
        *_pair(6, ["skipped"], [], h448_flagged=False),                   # h448 passes
    ]

    split = freeze_calc.flag_cause_at_pin(rows)

    assert split == {"h448_flagged_words": 5, "other_consonant_only_share": 3 / 5,
                     "tashkeel_only_share": 1 / 5, "h448_only_words": 4,
                     "h448_only_other_consonant_only": 2}


def test_the_split_at_the_pin_ignores_the_shipped_default_rows():
    strict = _pair(1, [], ["other_consonant"])
    shipped = [*_pair(1, [], ["tashkeel"], scoring="shipped_default"),
               *_pair(2, [], ["tashkeel"], scoring="shipped_default")]

    assert freeze_calc.flag_cause_at_pin(strict + shipped) == freeze_calc.flag_cause_at_pin(strict)


def test_the_split_at_the_pin_is_the_frame_split_of_the_same_words():
    # Same words, same flags: the two derivations differ only in where the rows come from.
    base_and_h448 = [(1, [], ["other_consonant"]), (2, ["tashkeel"], ["tashkeel"]),
                     (3, [], ["tashkeel"])]
    sizing = [row for word, base, h448 in base_and_h448 for row in _pair(word, base, h448)]
    frame = [{"key": "k", "word": word,
              "base": {"flagged": bool(base), "causes": base, "graded": True},
              "h448": {"flagged": True, "causes": h448, "graded": True}}
             for word, base, h448 in base_and_h448]

    at_pin = freeze_calc.flag_cause_at_pin(sizing)
    from_frame = freeze_calc.flag_cause_split(frame)

    assert {name: at_pin[name] for name in from_frame} == from_frame
    assert at_pin["h448_flagged_words"] == 3


def test_a_sizing_without_an_h448_flag_has_no_split():
    with pytest.raises(ValueError, match="flag"):
        freeze_calc.flag_cause_at_pin(_pair(1, [], [], h448_flagged=False))


def test_the_committed_sizing_gives_principal_r14s_split_at_the_pin():
    split = freeze_calc.flag_cause_at_pin(substitution_sizing.read_words())

    assert split["h448_flagged_words"] == 7202
    assert split["h448_only_words"] == 4428
    assert split["h448_only_other_consonant_only"] == 3296
    assert round(split["other_consonant_only_share"], 4) == 0.6915
    assert round(split["tashkeel_only_share"], 4) == 0.0783


def test_the_split_at_the_frames_grading_is_still_the_drafts():
    # No value changes: the four keys are the signed draft's, at 028bc51.
    split = freeze_calc.flag_cause_split(read_frame(FRAME_PATH))

    assert (split["h448_only_words"], split["h448_only_other_consonant_only"]) == (4454, 3336)
    assert round(split["other_consonant_only_share"], 3) == 0.694
    assert round(split["tashkeel_only_share"], 3) == 0.076


# --- the schema --------------------------------------------------------------------------------


def _refused(record: dict, path: str) -> None:
    with pytest.raises(ValueError, match=path.replace(".", r"\.")):
        freeze_record.validate(record)


def test_the_fixture_carries_the_split_at_the_pin_and_is_accepted():
    record = fixtures.valid_record()

    assert set(record["flag_cause_split"]["at_pin"]) == set(AT_PIN_KEYS)
    assert freeze_record.validate(record) is None


def test_the_bare_four_key_split_is_still_accepted_by_the_schema():
    record = fixtures.valid_record()
    del record["flag_cause_split"]["at_pin"]

    assert freeze_record.validate(record) is None


@pytest.mark.parametrize("name", AT_PIN_KEYS)
def test_a_split_at_the_pin_missing_a_key_is_refused_naming_it(name):
    record = fixtures.valid_record()
    del record["flag_cause_split"]["at_pin"][name]

    _refused(record, f"flag_cause_split.at_pin.{name}")


@pytest.mark.parametrize(("name", "value"), [
    ("h448_flagged_words", "7202"), ("h448_flagged_words", 7202.5),
    ("h448_only_words", None), ("h448_only_other_consonant_only", "3296"),
    ("other_consonant_only_share", "0.69"), ("tashkeel_only_share", None),
])
def test_a_split_at_the_pin_with_a_mistyped_value_is_refused_naming_it(name, value):
    record = fixtures.valid_record()
    record["flag_cause_split"]["at_pin"][name] = value

    _refused(record, f"flag_cause_split.at_pin.{name}")


def test_a_split_at_the_pin_that_is_not_an_object_is_refused():
    record = fixtures.valid_record()
    record["flag_cause_split"]["at_pin"] = [7202, 4428, 3296]

    _refused(record, "flag_cause_split.at_pin")


# --- the generator's gate ----------------------------------------------------------------------


def test_the_assembler_keeps_the_split_at_the_pin_in_the_record():
    sections = assembly._sections()

    record = assembly._assemble(sections)

    assert record["flag_cause_split"] == sections["flag_cause_split"]
    assert set(record["flag_cause_split"]["at_pin"]) == set(AT_PIN_KEYS)


def test_the_assembler_refuses_a_cause_split_without_the_split_at_the_pin():
    sections = assembly._sections()
    sections["flag_cause_split"] = {
        name: value for name, value in sections["flag_cause_split"].items() if name != "at_pin"}

    with pytest.raises(ValueError, match="at_pin"):
        clean_tlog_freeze.assemble_record(sections, frozen_on="2026-12-24", h4=0.21, h5=0.85)


# --- the correction to the take log ------------------------------------------------------------


def _log_before_the_correction() -> bytes:
    """The committed log with the two ``kept`` edits reverted and the two appended rows dropped."""
    rows = [json.loads(line) for line in TAKE_LOG.read_text(encoding="utf-8").splitlines()]
    reverted = []
    for row in rows:
        take = (row["site_id"], row["intent"])
        if take in RE_RECORDED and row["take_n"] == 2:
            continue
        if take in RE_RECORDED and row["take_n"] == 1:
            row = {**row, "kept": True}
        reverted.append(json.dumps(row, ensure_ascii=False))
    return ("\n".join(reverted) + "\n").encode("utf-8")


def test_reverting_the_two_corrections_reproduces_the_pre_correction_digest():
    assert hashlib.sha256(_log_before_the_correction()).hexdigest() == PRE_CORRECTION_SHA256


def test_each_re_recorded_take_is_kept_only_as_its_second_take():
    rows = [json.loads(line) for line in TAKE_LOG.read_text(encoding="utf-8").splitlines()]

    for site, intent in RE_RECORDED:
        takes = {row["take_n"]: row["kept"] for row in rows
                 if (row["site_id"], row["intent"]) == (site, intent)}
        assert takes == {1: False, 2: True}, (site, intent)
