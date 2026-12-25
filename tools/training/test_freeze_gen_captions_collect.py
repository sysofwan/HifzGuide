"""The collector emits the split at the pin, and the written ``.md`` carries the captions (#409).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (principal r14, required changes 2-4; companion to
``test_freeze_gen_collect_e2e``, whose synthetic checkout it shares)
-----------------------------------------------------------------------------------------------
* ``collect_sections(...).sections["flag_cause_split"]`` is the look frame's four values
  (``freeze_calc.flag_cause_split`` on the committed frame, unchanged: no value moves) plus
  ``at_pin`` = ``freeze_calc.flag_cause_at_pin`` on the committed sizing words.
* The record that ``assemble_record`` builds from them validates, and its ``.md`` labels the two
  splits with the record's own ``pins.muraja_regression_commit`` and ``pins.muraja_commit``,
  and carries the power caption and the take-log correction.
* The write path's ``.md`` is still ``render_md`` of the written JSON bytes.
"""

from __future__ import annotations

import pytest

from tadabur import substitution_sizing
from tadabur.look_mistake_frame import FRAME_PATH, read_frame
from training import clean_tlog_freeze, freeze_calc, freeze_record, freeze_render
from training import freeze_collect_fixtures as fx
from training import muraja_policy as mp

PRE_CORRECTION_SHA256 = "50adf02fc7f3d549da4764ace968423395572ef30c9da971875317bbd0f4f863"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return fx.shared(tmp_path_factory)


@pytest.fixture(scope="module")
def collected(world):
    return clean_tlog_freeze.collect_sections(
        world.root, attest_no_arm_decoded=True, attest_confirm_1_sealed=True,
        harness_root=world.harness_root, grade_qdat=fx.grade_all)


@pytest.fixture(scope="module")
def record(collected):
    return clean_tlog_freeze.assemble_record(
        collected.sections, frozen_on="2026-12-24", h4=collected.h4, h5=collected.h5,
        remedies=collected.remedies)


def test_the_four_frame_values_are_unchanged(collected):
    section = collected.sections["flag_cause_split"]
    frame_split = freeze_calc.flag_cause_split(read_frame(FRAME_PATH))

    assert {name: section[name] for name in frame_split} == frame_split


def test_the_split_at_the_pin_is_read_from_the_committed_sizing_words(collected):
    section = collected.sections["flag_cause_split"]

    assert section["at_pin"] == freeze_calc.flag_cause_at_pin(substitution_sizing.read_words())
    assert (section["at_pin"]["h448_flagged_words"], section["at_pin"]["h448_only_words"],
            section["at_pin"]["h448_only_other_consonant_only"]) == (7202, 4428, 3296)


def test_the_section_holds_the_four_frame_values_and_at_pin_only(collected):
    assert set(collected.sections["flag_cause_split"]) == {
        "other_consonant_only_share", "tashkeel_only_share", "h448_only_words",
        "h448_only_other_consonant_only", "at_pin"}


def test_the_assembled_record_validates_with_the_split_at_the_pin(record, collected):
    assert freeze_record.validate(record) is None
    assert record["flag_cause_split"] == collected.sections["flag_cause_split"]


def test_the_rendered_md_labels_each_split_with_the_commit_it_was_graded_at(record):
    md = freeze_render.render_md(freeze_render.serialize(record))
    prose = md.split("\n## flag_cause_split\n", 1)[1].split("\n## ", 1)[0]

    assert record["pins"]["muraja_commit"] == mp.SUKUN_COMMIT
    assert record["pins"]["muraja_regression_commit"][:7] == "028bc51"
    assert mp.SUKUN_COMMIT[:8] in prose and "028bc51" in prose
    assert "7,202" in prose and "4,428" in prose and "3,296" in prose
    assert "4,454" in prose and "3,336" in prose


def test_the_rendered_md_carries_the_power_caption_and_the_take_log_correction(record):
    md = freeze_render.render_md(freeze_render.serialize(record))
    power = md.split("\n## power\n", 1)[1].split("\n## ", 1)[0]

    assert "independen" in power.lower() and "G4" in power and "X2" in power
    for text in ("mid_word:75:38:28", "mid_word:84:5:4", PRE_CORRECTION_SHA256):
        assert text in md.split("\n## Record values\n", 1)[0]


def test_the_written_md_is_the_rendering_of_the_written_json(world, collected, tmp_path,
                                                             monkeypatch):
    from training import freeze_scan

    monkeypatch.setattr(freeze_scan, "slice_commit_available", lambda *a, **k: True)
    out = tmp_path / "docs"

    code = clean_tlog_freeze.main(
        ["--repo", str(world.root), "--harness-root", str(world.harness_root),
         "--frozen-on", "2026-12-24", "--attest-no-arm-decoded", "--attest-confirm-1-sealed",
         "--out-dir", str(out)],
        grade_qdat=fx.grade_all)

    assert code == 0
    written = (out / "clean-tlog-freeze.json").read_bytes()
    assert (out / "clean-tlog-freeze.md").read_text(encoding="utf-8") == (
        freeze_render.render_md(written))
