"""G1's blocks, stop evidence and parity at the pin (#409 round 3; r28 §4, §5; principal r13 §5).

Contract this file pins (``training.freeze_calc``)
--------------------------------------------------
* ``g1_blocks(pilot_ids, extension_ids, verdict_ids) -> int``: the number of committed #381
  extensions with a verdict on an id that is NEW in it, i.e. not in the previous allocation's key
  (the pilot's for extension 1, extension k-1's for k). ``extension_ids`` lists each extension's
  CUMULATIVE id set in order. (r13 §5: "any snip with a verdict" counts the 150 pilot ids again,
  since ``extension_1``'s worklist repeats them, and gives 1 today; the right answer is 0.)
* ``g1_pin_report(key, verdicts, sizing_rows) -> dict``: ``look_mistake_power.power_check`` over
  the key whose ``base`` and ``h448`` entries (``causes``, ``flagged``, ``graded``) are replaced by
  the sizing's strict rows at the pin for the same ``(key, word)`` (P:116: every freeze input is
  graded at ``18d300b4``; the committed key was graded at ``028bc51``). A key row with no sizing row
  refuses (``ValueError`` naming it). On the committed key, verdicts and sizing it gives
  ``power.json``'s n 42, x 40, p10 0.72944, p15 0.97107.
* ``g1_checked(power, pin_report, *, verdict_rows, blocks, owner_amendment=None) -> dict``: the
  record's ``g1`` section from the committed ``power.json`` after three refusals (``ValueError``):
  ``power["answered"]`` not equal to ``verdict_rows`` (power not recomputed after the last
  verdict: names ``answered``); ``stop`` or ``block_boundary`` false without an owner amendment
  (names ``stop``); and any of n, x, ``se_used`` (the larger SE), p10, p15 differing between
  ``power`` and ``pin_report`` (names ``pin``). It returns ``g1_section(power, blocks=blocks,
  owner_amendment=owner_amendment)``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tadabur import look_mistake_power as power_module
from tadabur import substitution_sizing as sizing_module
from tadabur.look_mistake_ui import VOCABULARY
from tadabur.tlog_index import read_jsonl
from training import freeze_calc

LOOK = Path(__file__).resolve().parents[1] / "tadabur" / "look_mistake"


@pytest.fixture(scope="module")
def key() -> list[dict]:
    return read_jsonl(LOOK / "key.jsonl")


@pytest.fixture(scope="module")
def verdicts(key) -> dict:
    return power_module.read_verdicts(LOOK / "verdicts.jsonl", key, vocabulary=VOCABULARY)


@pytest.fixture(scope="module")
def sizing_rows() -> list[dict]:
    return sizing_module.read_words()


@pytest.fixture(scope="module")
def power() -> dict:
    return json.loads((LOOK / "power.json").read_text(encoding="utf-8"))


# --- blocks ----------------------------------------------------------------------------------


def test_an_unserved_extension_is_no_block_even_though_it_repeats_the_pilot_ids():
    pilot = {"a", "b", "c"}
    extension = {"a", "b", "c", "d", "e"}

    assert freeze_calc.g1_blocks(pilot, [extension], verdict_ids={"a", "b", "c"}) == 0


def test_a_verdict_on_a_new_id_makes_the_extension_a_block():
    assert freeze_calc.g1_blocks({"a"}, [{"a", "d", "e"}], verdict_ids={"a", "e"}) == 1


def test_each_extension_counts_by_the_ids_new_in_it():
    pilot = {"a"}
    first = {"a", "b", "c"}
    second = {"a", "b", "c", "d", "e"}

    assert freeze_calc.g1_blocks(pilot, [first, second], verdict_ids={"a", "b"}) == 1
    assert freeze_calc.g1_blocks(pilot, [first, second], verdict_ids={"a", "b", "e"}) == 2
    assert freeze_calc.g1_blocks(pilot, [first, second], verdict_ids={"a", "e"}) == 1


def test_no_extension_is_zero_blocks():
    assert freeze_calc.g1_blocks({"a"}, [], verdict_ids={"a"}) == 0


def test_the_committed_files_give_zero_blocks(key, verdicts):
    extension = {row["id"] for row in read_jsonl(LOOK / "extension_1" / "worklist.jsonl")}

    blocks = freeze_calc.g1_blocks({row["id"] for row in key}, [extension], set(verdicts))

    assert (len(extension), blocks) == (195, 0)


# --- parity at the pin -----------------------------------------------------------------------


def test_the_committed_key_regraded_at_the_pin_reproduces_the_power_check(
        key, verdicts, sizing_rows, power):
    report = freeze_calc.g1_pin_report(key, verdicts, sizing_rows)

    assert (report["n"], report["x"]) == (42, 40)
    assert report["p10"] == pytest.approx(0.72944, abs=1e-5)
    assert report["p15"] == pytest.approx(0.97107, abs=1e-5)
    for name in ("n", "x", "p10", "p15", "se_bootstrap", "se_binomial", "stop",
                 "block_boundary", "answered"):
        assert report[name] == pytest.approx(power[name], rel=1e-9), name


def _flip_a_retained_mistake(key, verdicts, sizing_rows) -> list[dict]:
    """The sizing's h448 grade of one confirmed G1 mistake h448 retains, made a pass."""
    target = next(row for row in key
                  if row["id"] in verdicts and verdicts[row["id"]]["verdict"] == "mistake"
                  and row["stratum"] in power_module.G1_CELLS
                  and row["h448"]["graded"] and row["h448"]["flagged"])
    flipped = copy.deepcopy(sizing_rows)
    for row in flipped:
        if (row["model"], row["scoring"], row["key"], row["word"]) == (
                "h448", "strict", target["key"], target["word"]):
            row["flagged"], row["causes"] = False, []
    return flipped


def test_a_confirmed_mistake_graded_differently_at_the_pin_changes_the_report(
        key, verdicts, sizing_rows):
    report = freeze_calc.g1_pin_report(
        key, verdicts, _flip_a_retained_mistake(key, verdicts, sizing_rows))

    assert (report["n"], report["x"]) == (42, 39)


def test_a_key_row_without_a_sizing_row_is_refused_naming_it(key, verdicts, sizing_rows):
    target = key[0]
    rows = [row for row in sizing_rows
            if (row["key"], row["word"]) != (target["key"], target["word"])]

    with pytest.raises(ValueError, match=target["key"]):
        freeze_calc.g1_pin_report(key, verdicts, rows)


# --- the checked section ---------------------------------------------------------------------


def test_the_checked_section_is_g1_section_of_the_power_record(power):
    section = freeze_calc.g1_checked(power, dict(power), verdict_rows=150, blocks=0)

    assert section == freeze_calc.g1_section(power, blocks=0)
    assert (section["margin_pts"], section["stop_reason"], section["blocks"]) == (-15, "power", 0)


def test_power_not_recomputed_after_the_last_verdict_is_refused(power):
    with pytest.raises(ValueError, match="answered"):
        freeze_calc.g1_checked(power, dict(power), verdict_rows=151, blocks=0)


@pytest.mark.parametrize("field", ["stop", "block_boundary"])
def test_a_check_that_has_not_stopped_at_a_boundary_is_refused_without_an_amendment(
        power, field):
    unstopped = {**power, field: False}

    with pytest.raises(ValueError, match="stop"):
        freeze_calc.g1_checked(unstopped, dict(unstopped), verdict_rows=150, blocks=0)


@pytest.mark.parametrize(("field", "value"), [
    ("n", 41), ("x", 39), ("p10", 0.5), ("p15", 0.9), ("se_bootstrap", 0.5),
    ("se_binomial", 0.5)])
def test_a_pin_report_that_differs_from_the_power_record_is_refused(power, field, value):
    with pytest.raises(ValueError, match="pin"):
        freeze_calc.g1_checked(power, {**power, field: value}, verdict_rows=150, blocks=0)
