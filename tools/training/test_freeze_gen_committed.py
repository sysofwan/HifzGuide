"""The freeze's numbers on the committed data they come from (#409, round 1).

Locked: later turns may add tests but never weaken or rewrite these.

Each test reads a committed file and checks the generator's section against a number the signed
text or the brief fixes: the oracle is the signed text and the file's own fields, never the
code under test. Nothing here needs a harness, a GPU, an arm or ``fresh.confirm.*``.

* G1: ``tadabur/look_mistake/power.json`` is the committed #381 power check; the brief fixes the
  margin at -15 (P(10) = 0.729 < 0.85, P(15) = 0.971).
* G8, G9, H4, H5: ``docs/substitution-sizing.json`` (prereg §6); principal r12 §3 quotes
  SE₉ 0.398 and SE₈ 7.09 on confirm.1.
* The flag-cause split: ``tadabur/look_mistake/frame.jsonl.gz`` reproduces prereg §5.1's 7,261
  strict h448 frame flags, 69.4% other-consonant-only, 7.6% tashkeel-only and disclosure 5's
  4,454 words h448 flags and base does not, 3,336 of them other-consonant-only.
* ``freeze_calc.documents_section(root)`` and ``freeze_calc.generator_section(repo)`` (the
  ``documents`` and ``generator`` keys).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tadabur.look_mistake_frame import FRAME_PATH, read_frame
from training import freeze_calc
from training import freeze_fixtures as fixtures
from training import freeze_record

REPO = Path(__file__).resolve().parents[2]
POWER = REPO / "tools" / "tadabur" / "look_mistake" / "power.json"
SIZING = REPO / "docs" / "substitution-sizing.json"


@pytest.fixture(scope="module")
def sizing() -> dict:
    return json.loads(SIZING.read_text(encoding="utf-8"))


# --- G1 --------------------------------------------------------------------------------------


def test_g1_on_the_committed_pilot_check_is_minus_15_with_a_power_stop():
    report = json.loads(POWER.read_text(encoding="utf-8"))

    g1 = freeze_calc.g1_section(report, blocks=0)

    assert (g1["n"], g1["x"]) == (42, 40)
    assert g1["margin_pts"] == -15
    assert g1["p_10"] == pytest.approx(0.729, abs=1e-3)
    assert g1["p_15"] == pytest.approx(0.971, abs=1e-3)
    assert g1["se_used"] == max(report["se_bootstrap"], report["se_binomial"])
    assert (g1["stop_reason"], g1["blocks"], g1["listening_minutes"]) == ("power", 0, None)


def test_the_committed_g1_section_passes_the_schema():
    g1 = freeze_calc.g1_section(json.loads(POWER.read_text(encoding="utf-8")), blocks=0)
    record = fixtures.valid_record()
    record["g1"] = g1
    record["power"]["per_bar"]["G1"] = g1["p_15"]

    assert freeze_record.validate(fixtures.reprice(record)) is None


# --- G8, G9, H4, H5 --------------------------------------------------------------------------


@pytest.mark.parametrize(("bar", "se_confirm"), [("G8", 7.09), ("G9", 0.398)])
def test_the_committed_sizing_gives_the_hurdles_the_text_quotes(sizing, bar, se_confirm):
    guard = sizing["populations"]["gating"]["guards"][bar]

    section = freeze_calc.hurdle_section(sizing, bar)

    assert section["se_look"] == guard["se_look"]
    assert section["se_confirm_1"] == guard["se_confirm"]
    assert section["se_confirm_1"] == pytest.approx(se_confirm, abs=0.01)
    assert section["margin"] == pytest.approx(guard["m"], rel=1e-9)
    assert section["h448_look_rate"] == guard["h448_rate"]
    assert section["discordant"] == guard["discordant"]
    assert section["demoted"] is False   # prereg §5.2: "On the counts above, both stay active"


def test_the_committed_planning_closures_are_the_signed_about_21_and_85_percent(sizing):
    closures = freeze_calc.planning_closures(sizing)

    assert 0.18 <= closures["h4"] <= 0.26     # "about 21%" of the base - h448 wrong-vowel gap
    assert 0.75 <= closures["h5"] <= 0.90     # "about 85%" of the ط→ق gap


# --- the flag-cause split --------------------------------------------------------------------


def test_the_cause_split_reproduces_the_signed_anchors_on_the_committed_frame():
    rows = read_frame(FRAME_PATH)
    assert sum(row["h448"]["flagged"] for row in rows) == 7261

    split = freeze_calc.flag_cause_split(rows)

    assert round(split["other_consonant_only_share"], 3) == 0.694
    assert round(split["tashkeel_only_share"], 3) == 0.076
    assert split["h448_only_words"] == 4454
    assert split["h448_only_other_consonant_only"] == 3336


# --- documents and generator -----------------------------------------------------------------


def test_the_documents_section_pins_the_committed_texts():
    documents = freeze_calc.documents_section(REPO)

    assert documents == fixtures.valid_record()["documents"]


def test_a_changed_pre_registration_is_refused_by_name(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    for name in ("clean-tlog-preregistration.md", "clean-tlog-preregistration-amendment-1.md"):
        shutil.copy(REPO / "docs" / name, docs / name)
    with open(docs / "clean-tlog-preregistration.md", "a", encoding="utf-8") as handle:
        handle.write("\nan edit\n")

    with pytest.raises(ValueError, match="preregistration"):
        freeze_calc.documents_section(tmp_path)


def test_a_missing_amendment_is_refused_by_name(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    shutil.copy(REPO / "docs" / "clean-tlog-preregistration.md",
                docs / "clean-tlog-preregistration.md")

    with pytest.raises(ValueError, match="amendment"):
        freeze_calc.documents_section(tmp_path)


def test_the_generator_section_names_its_module_and_the_checkouts_head(tmp_path):
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True)
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "a.txt"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@e.x",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "c"], check=True)
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()

    generator = freeze_calc.generator_section(tmp_path)

    assert generator == {"module": "training.clean_tlog_freeze", "git_commit": head}
