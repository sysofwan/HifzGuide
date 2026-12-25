"""Assembling a complete freeze record from computed sections, end to end (#409, round 2).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
``training.clean_tlog_freeze.assemble_record(sections, *, frozen_on, h4, h5, remedies=()) -> dict``
builds the record the schema (``freeze_record``) validates:

* ``sections`` holds the sections computed from the inputs: ``generator``, ``documents``,
  ``pins``, ``keepers``, ``inputs``, ``decode``, ``preconditions``, ``h1``, ``g1``, ``g2``,
  ``g3``, ``g6``, ``g8``, ``g9``, ``x1``, ``s1``, ``s3``, ``s4``, ``flag_cause_split`` and
  ``a8``. A missing one raises ``ValueError`` naming it.
* It adds what the signed text fixes: ``schema``, ``status == "complete"``, ``frozen_on`` (an ISO
  date, else ``ValueError`` naming it), ``statistics`` (``freeze_calc.statistics_section()``),
  ``ungradable``, ``tau``, ``tau_s`` and ``g7``, the ``remedies`` it is given, and ``power``:
  ``per_bar`` is each bar's own ``p_pass`` (G1's is the power of its selected margin), the
  product leaves out a demoted G8 or G9 (``freeze_calc.power_section``), and ``h4`` and ``h5``
  are the arguments.
* The record it returns has passed ``freeze_record.validate``: an inconsistent section (here a G3
  whose ``se3`` is not ``se3_look`` projected) raises ``ValueError`` naming the key.

``freeze_render.serialize`` of the same sections gives the same bytes however the ``sections``
dict was ordered, and ``render_md`` of those bytes carries the Record line with the JSON's
SHA-256, a G3 section whose prose prints the both-graded values as reported lines, and an S3
section whose prose says the count is a projection.

The sections the tests compute from hand-worked inputs are G2 and S4 (120 sites), G3 (the
dataset of ``test_freeze_gen_g3``: gap 1.0 pt, both-graded gap -0.5), S3 (1,000 slots projected
to 1,919), X1 (100 discordant) and the pins; the rest are the schema fixture's.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from pathlib import Path
from statistics import NormalDist

import pytest

from training import clean_tlog_freeze, freeze_calc, freeze_record, freeze_render
from training import freeze_fixtures as fixtures

SIZING = Path(__file__).resolve().parents[2] / "docs" / "substitution-sizing.json"
FROM_FIXTURE = ("generator", "documents", "keepers", "inputs", "decode", "preconditions", "h1",
                "g1", "g8", "g9", "s1", "flag_cause_split", "a8")
REQUIRED = (*FROM_FIXTURE, "pins", "g2", "g3", "g6", "s3", "s4", "x1")
REMEDY = {"kind": "owner_amendment", "bar": "G1", "commit": "a" * 40, "date": "2026-12-24"}


def _g3_words() -> list[dict]:
    both = [{"surah": s, "base": (10, 1000), "h448": (20 if s <= 5 else 10, 1000)}
            for s in range(1, 11)]
    return both + [{"surah": s, "base": (100, 1000), "h448": None} for s in (11, 12)]


def _sections() -> dict:
    template = fixtures.valid_record()
    g2, s4 = freeze_calc.g2_s4(120)
    sizing = json.loads(SIZING.read_text(encoding="utf-8"))
    sections = {name: template[name] for name in FROM_FIXTURE}
    sections.update(
        pins=freeze_calc.pins_section(sizing, harness_binary_sha256="3" * 64,
                                      quran_db_sha256="4" * 64),
        g2=g2, s4=s4,
        g3=freeze_calc.g3_section(_g3_words(), look_gating=2828, confirm_1_gating=5428),
        g6={**template["g6"], "p_pass": NormalDist().cdf(3.0 - 1.96)},
        s3={**freeze_calc.s3_section(1000, look_gating=2828, confirm_1_gating=5428),
            "cases": template["s3"]["cases"], "engine": template["s3"]["engine"]},
        x1={**freeze_calc.x1_section(100),
            "engine": template["x1"]["engine"], "sites": template["x1"]["sites"]},
    )
    return sections


def _assemble(sections=None, **overrides) -> dict:
    arguments = {"frozen_on": "2026-12-24", "h4": 0.21, "h5": 0.85, **overrides}
    return clean_tlog_freeze.assemble_record(sections or _sections(), **arguments)


@pytest.fixture(scope="module")
def record() -> dict:
    return _assemble()


def _prose(md: str, heading: str) -> str:
    """The section's text without its compact JSON line."""
    body = md.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]
    return "\n".join(line for line in body.splitlines() if not line.startswith("{"))


# --- the record ---------------------------------------------------------------------------


def test_the_assembled_record_passes_the_schema(record):
    assert freeze_record.validate(record) is None
    assert (record["schema"], record["status"], record["frozen_on"]) == (
        "clean-tlog-freeze/1", "complete", "2026-12-24")


def test_the_assembled_record_carries_the_computed_sections(record):
    sections = _sections()

    for name in REQUIRED:
        assert record[name] == sections[name], name


def test_the_signed_literals_are_added(record):
    template = fixtures.valid_record()

    assert record["statistics"] == freeze_calc.statistics_section()
    for name in ("ungradable", "tau", "tau_s", "g7"):
        assert record[name] == template[name], name


def test_the_power_table_is_each_bars_own_power_and_their_product(record):
    expected = {"G1": record["g1"]["p_10"], "G2": record["g2"]["p_pass"],
                "G3": record["g3"]["p_pass"], "G6": record["g6"]["p_pass"],
                "G8": record["g8"]["p_pass"], "G9": record["g9"]["p_pass"],
                "X1": record["x1"]["p_pass"]}

    assert record["power"]["per_bar"] == pytest.approx(expected, rel=1e-12)
    assert record["power"]["product"] == pytest.approx(math.prod(expected.values()), rel=1e-12)
    assert (record["power"]["h4"], record["power"]["h5"]) == (0.21, 0.85)


def test_a_demoted_hurdle_leaves_the_product_and_stays_in_the_table():
    sections = _sections()
    sections["g8"] = fixtures.hurdle(discordant=5, demoted=True,
                                     demotion_reason="fewer than 10 discordant")

    record = _assemble(sections)

    per_bar = record["power"]["per_bar"]
    assert "G8" in per_bar
    assert record["power"]["product"] == pytest.approx(
        math.prod(p for bar, p in per_bar.items() if bar != "G8"), rel=1e-12)


def test_the_remedies_given_are_recorded():
    assert _assemble(remedies=[REMEDY])["remedies"] == [REMEDY]
    assert _assemble()["remedies"] == []


@pytest.mark.parametrize("name", REQUIRED)
def test_a_missing_section_is_refused_by_name(name):
    sections = _sections()
    del sections[name]

    with pytest.raises(ValueError, match=name):
        _assemble(sections)


def test_an_inconsistent_section_is_refused_by_the_schema():
    sections = _sections()
    sections["g3"] = {**sections["g3"], "se3": sections["g3"]["se3_look"]}

    with pytest.raises(ValueError, match=r"g3\.se3"):
        _assemble(sections)


@pytest.mark.parametrize("frozen_on", ["24-12-2026", "2026-13-40", "", None])
def test_a_freeze_date_that_is_not_an_iso_date_is_refused(frozen_on):
    with pytest.raises(ValueError, match="frozen_on"):
        _assemble(frozen_on=frozen_on)


# --- the bytes and the .md -----------------------------------------------------------------


def test_the_same_inputs_give_the_same_bytes_whatever_the_section_order():
    shuffled = list(_sections().items())
    random.Random(3).shuffle(shuffled)

    first = freeze_render.serialize(_assemble())
    second = freeze_render.serialize(_assemble(dict(shuffled)))

    assert first == second == freeze_render.serialize(_assemble())


def test_the_md_names_the_json_by_its_digest(record):
    data = freeze_render.serialize(record)

    md = freeze_render.render_md(data)

    assert (f"Record: docs/clean-tlog-freeze.json, SHA-256 {hashlib.sha256(data).hexdigest()}"
            in md.splitlines())
    assert freeze_render.render_md(data) == md


def test_the_g3_section_prints_the_both_graded_values_as_reported_lines(record):
    prose = _prose(freeze_render.render_md(freeze_render.serialize(record)), "G3")

    assert "both-graded" in prose
    assert "reported" in prose.lower()
    assert re.search(r"-0\.(5|49)\d*", prose), prose    # the both-graded gap, -0.5 pt


def test_the_s3_section_says_the_count_is_a_projection(record):
    prose = _prose(freeze_render.render_md(freeze_render.serialize(record)), "S3")

    assert "projection" in prose.lower()
    assert "1000" in prose.replace(",", "") and "1919" in prose.replace(",", "")
