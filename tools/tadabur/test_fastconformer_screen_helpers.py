"""The fastconformer screen's helpers live in neutral modules, not in a removed comparison.

The screen once borrowed its decode-line reader, rate view and recording sources from another
screen's modules; those are gone (docs/adr/0013-no-quran-lab-comparisons.md), so the screen
must resolve them from its own package and from ``training.screen_sources``.
"""

from __future__ import annotations

from pathlib import Path

from tadabur.fastconformer_screen import readout

PACKAGE = Path(__file__).resolve().parent / "fastconformer_screen"


def test_the_decode_readers_and_rate_view_come_from_the_screens_own_readout():
    for name in ("read_lines", "rate_view", "whole_item_texts", "STUDENTS"):
        assert hasattr(readout, name), name


def test_the_recording_sources_come_from_the_neutral_screen_sources_module():
    from training import screen_sources

    for name in ("pending_items", "recordings", "ship_a_recordings", "qdat_recordings",
                 "edit_recordings"):
        assert callable(getattr(screen_sources, name)), name


def test_the_students_edits_decodes_are_committed_beside_the_screen():
    directory = PACKAGE / "student_decodes"
    for model in readout.STUDENTS:
        assert (directory / f"edits.{model}.jsonl.gz").is_file(), model
        assert (directory / f"edits.{model}.identity.json").is_file(), model


def test_the_students_whole_item_texts_cover_the_300_edit_items():
    texts = readout.whole_item_texts("edits")
    assert set(texts) == set(readout.STUDENTS)
    assert {len(by_key) for by_key in texts.values()} == {300}
    assert len({frozenset(by_key) for by_key in texts.values()}) == 1


def test_the_screen_imports_no_module_of_the_removed_comparison():
    sources = [p for p in sorted(PACKAGE.glob("*.py"))]
    assert sources
    for path in sources:
        text = path.read_text(encoding="utf-8")
        assert "training.zip" not in text and "from training import zip" not in text, path.name
