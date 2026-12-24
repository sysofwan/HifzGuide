"""What the ``.md`` must still print: H1's feasibility lines, the cause split, power (#409).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (selfcheck r1 S1.3 and S1.6)
----------------------------------------------------
* **S1.3.** The H1 section of ``freeze_render.render_md`` prints the two feasibility lines of
  fresh-slices §6 (prereg §6 line 281), computed from the record's ``h1`` alone so the ``.md``
  stays a pure function of the JSON bytes. With ``margin = bar_upper - bar_point`` and
  ``SE = se_confirm_1_projected``: ``P(upper < bar_upper | true ratio bar_point) =
  Phi(margin / SE - 1.96)`` and the ratio at which the upper bound clears 1.00 with 85% power,
  ``bar_point - z_0.85 x SE`` (``z_0.85 = 1.03643``). Neither 0.20 nor 1.0364 is a literal: the
  margin follows the record's bars and ``z`` is the normal quantile.
  Hand-worked: SE 0.1 with the signed bars 0.80 and 1.00 gives Phi(0.04) = 0.5160 and
  0.80 - 0.10364 = 0.6964; with a point bar of 0.70 it gives Phi(1.04) = 0.8508 and 0.5964.
  The values may be printed as proportions or percentages, to any number of decimals from three:
  the test reads the numbers in the section's prose and accepts a match within 6e-4.
* **S1.6.** ``flag_cause_split`` (prereg §6, disclosure 5) and ``power`` (prereg §6) each have a
  section of their own that prints the section's value and cites the signed text, instead of only
  the raw JSON block under "Record values".
"""

from __future__ import annotations

import json
import re

import pytest

from training import freeze_fixtures as fixtures
from training import freeze_render


def _md(record: dict) -> str:
    return freeze_render.render_md(freeze_render.serialize(record))


def _blocks(md: str) -> dict[str, str]:
    """The ``.md``'s sections by heading, each with its heading's body."""
    parts = md.split("\n## ")[1:]
    return {part.split("\n", 1)[0]: part for part in parts}


def _h1_record(se: float, bar_point: float = 0.80) -> dict:
    record = fixtures.valid_record()
    record["h1"] = {**record["h1"], "se_confirm_1_projected": se, "bar_point": bar_point}
    return record


def _h1_numbers(record: dict) -> list[float]:
    """The numbers in the H1 section's prose, each also as a proportion if it is a percentage."""
    body = _blocks(_md(record))["H1"]
    prose = "\n".join(line for line in body.splitlines() if not line.startswith("{"))
    found = [float(number) for number in re.findall(r"(?<![\w.])-?\d+\.\d+", prose)]
    return found + [number / 100 for number in found]


def _prints(record: dict, expected: float) -> bool:
    return any(abs(number - expected) < 6e-4 for number in _h1_numbers(record))


@pytest.mark.parametrize("bar_point, probability, ratio", [
    (0.80, 0.5160, 0.6964),
    (0.70, 0.8508, 0.5964),
])
def test_the_h1_section_prints_the_two_feasibility_lines(bar_point, probability, ratio):
    record = _h1_record(0.1, bar_point)

    assert _prints(record, probability), _h1_numbers(record)
    assert _prints(record, ratio), _h1_numbers(record)


def test_the_feasibility_lines_move_with_the_se():
    # Phi(0.20 / 0.05 - 1.96) = Phi(2.04) = 0.9793; 0.80 - 1.03643 x 0.05 = 0.7482.
    narrow = _h1_record(0.05)

    assert _prints(narrow, 0.9793) and _prints(narrow, 0.7482), _h1_numbers(narrow)
    assert not _prints(narrow, 0.5160)


def test_the_feasibility_lines_are_a_function_of_the_json_bytes_alone():
    record = _h1_record(0.1)

    assert _md(record) == _md(json.loads(json.dumps(record)))


# --- S1.6 -------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["flag_cause_split", "power"])
def test_the_cause_split_and_the_power_table_have_a_section_citing_the_signed_text(key):
    record = fixtures.valid_record()
    compact = json.dumps(record[key], ensure_ascii=False, sort_keys=True)

    owners = [heading for heading, body in _blocks(_md(record)).items()
              if compact in body.splitlines() and heading != "Record values"]

    assert len(owners) == 1, f"{key} has no section of its own"
    body = _blocks(_md(record))[owners[0]]
    assert re.search(r"[Pp]rereg\w*\s*§\s*6|§\s*6", body), body


def test_the_new_sections_do_not_replace_any_old_one():
    headings = list(_blocks(_md(fixtures.valid_record())))

    for name in ("H1", "G1", "G2", "G3", "G6", "G8", "G9", "X1", "S1", "S3", "S4", "A8", "G7"):
        assert name in headings
