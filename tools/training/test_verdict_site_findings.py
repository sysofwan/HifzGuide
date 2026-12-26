"""Regressions for Sol's review r1 (R1.10, R1.11, R1.12) and architect r30 §6 and §7 items 3 and 5
(#348, PR 3a), written before the code. The other findings are pinned where their rows live:
R1.1/R1.3/R1.4 in ``test_verdict_site_rows_slots.py``, R1.2 in ``test_verdict_site_rows_x2_a8.py``,
R1.5/R1.6 in ``test_verdict_sites_format.py`` and ``test_verdict_site_manifests.py``,
R1.7/R1.8/R1.9 in ``test_verdict_site_lines.py``.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* **R1.10, inclusive ceilings are exact.** ``verdict_stats.gap_within_ceiling(hits_a, n_a, hits_b,
  n_b, ceiling_pts)`` is true iff ``hits_a/n_a - hits_b/n_b <= ceiling_pts / 100`` computed in
  ``fractions.Fraction`` (the ceiling read as ``Fraction(str(value))``, never as a binary float):
  X2's and S3's verdicts both go through it. Subtracting two rounded rates gave 1.0000000000000009
  for X2's 31/100 against 30/100 (fail at +1 pt) and 5.000000000000004 for S3's 55/100 against
  50/100 (fail at +5 pts).
* **R1.11, PLANTS.** The seven admitted pairs are DERIVED from the committed #379 inputs the way
  ``plant_v2.readout`` does (``tadabur.planted_edits_admission.read_admission_and_judged``);
  every model's ``plants`` file holds both roles of each of them and nothing else (``ValueError``
  naming ``plants``). The committed ``plant_v2/verdicts.jsonl`` must be the digest
  ``plant_v2/readout.json`` records (``ValueError`` naming ``verdicts_sha256``).
* **R1.12, once.** What does not depend on tau (X2's models, ``vs_base``, ``vs_h448`` and h448's dial
  difference) is computed once and reused in every dial entry: the scorer
  (``minimal_pairs.decoded_words``) runs on each decode at most once per stream, whatever the
  number of tau values.
* **r30 §7 item 5.** ``stratum``, ``prescribed`` and ``intent`` of the #341 takes and ``prescribed``
  of the panel rows are read from the frozen ``deliberate_sites`` / take log / panel draw; a row
  value that differs is refused (``ValueError`` naming the field).
* **r30 §6, ``flag_tashkeel``.** For h448, control and labels_sukun (strict; flag off, off, on) the
  file holds exactly one row per (key, word) of that model's confirm.1 grade file (gating or not)
  that is graded, flagged and has ``tashkeel`` among its causes, each with a non-empty error list;
  a missing row, another row or an empty list is a ``ValueError`` naming ``flag_tashkeel``.
"""

from __future__ import annotations

import json

import pytest

from training import minimal_pairs, verdict_stats, x2_sizing
from training import verdict_readout_fixtures as fx
from training import verdict_readout_site_fixtures as sfx
from training import verdict_sites

# --- R1.10 -------------------------------------------------------------------------------------


@pytest.mark.parametrize("hits_a,n_a,hits_b,n_b,ceiling,expected", [
    (31, 100, 30, 100, 1.0, True),      # X2 exactly at +1 pt
    (32, 100, 30, 100, 1.0, False),     # X2 the smallest count above it
    (55, 100, 50, 100, 5.0, True),      # S3 exactly at +5 pts
    (56, 100, 50, 100, 5.0, False),
    (11, 20, 10, 20, 5.0, True),        # 0.55 - 0.5 = 0.05000000000000004 in binary floats
    (12, 20, 10, 20, 5.0, False),
    (1, 10, 0, 10, 10.0, True),
    (1, 3, 0, 3, 33.3333, False),       # one third is above 33.3333 points ...
    (1, 3, 0, 3, 33.3334, True),        # ... and below 33.3334
    (0, 7, 0, 7, 0.0, True),
    (30, 100, 31, 100, 1.0, True)])
def test_an_inclusive_ceiling_is_decided_in_exact_rationals(
        hits_a, n_a, hits_b, n_b, ceiling, expected):
    assert verdict_stats.gap_within_ceiling(hits_a, n_a, hits_b, n_b, ceiling) is expected


def test_x2_passes_at_exactly_one_point_and_fails_one_word_above(tmp_path):
    """On the 100 registered ambiguous words, control 31 right against base's 30 is +1.0 pt."""
    def counts(control):
        return {"world": {"x2_correct": {"base": 30, "h448": 60, "control": control,
                                         "labels_sukun": 74}}}

    at = sfx.readout(tmp_path / "at", knobs=counts(31))
    assert at["rows"]["X2"]["value"]["candidates"]["control"]["point"] == pytest.approx(1.0)
    assert at["verdicts"]["control"]["X2"] == "pass"
    above = sfx.readout(tmp_path / "above", knobs=counts(32))
    assert above["verdicts"]["control"]["X2"] == "fail"


# --- R1.12 -------------------------------------------------------------------------------------


def test_the_scorer_runs_once_per_decode_not_once_per_tau(tmp_path, monkeypatch):
    calls = []
    real = minimal_pairs.decoded_words

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(minimal_pairs, "decoded_words", counted)
    monkeypatch.setattr(x2_sizing, "decoded_words", counted)
    sfx.readout(tmp_path)
    gating = sum(1 for item in fx.items(fx.CONFIRM_1) if item["gating"])
    streams = 5  # base, h448, control and labels_sukun's `checks` and its stripped stream
    assert 0 < len(calls) <= streams * gating
    assert len(sfx.TAUS) > 1


# --- R1.11 and r30 §7 item 3 ------------------------------------------------------------------

PAIRS = sfx.admitted_plant_pairs()


def test_the_admitted_pairs_are_the_seven_the_committed_inputs_admit():
    assert len(PAIRS) == 7


def test_a_tidy_run_reports_exactly_the_admitted_pairs(tmp_path):
    out = sfx.readout(tmp_path)
    assert sorted(out["rows"]["PLANTS"]["value"]["models"]["control"]["pairs"]) == PAIRS


def test_a_model_with_a_pair_the_inputs_did_not_admit_is_refused(tmp_path):
    def extra(files):
        key = verdict_sites.SiteKey("plants", "control", "")
        files[key].rows.extend({**row, "pair_id": "plant_not_admitted"}
                               for row in list(files[key].rows)[:2])

    with pytest.raises(ValueError, match="plants"):
        sfx.readout(tmp_path, files_edit=extra)


def test_dropping_both_roles_of_an_admitted_pair_from_every_file_is_refused(tmp_path):
    """R1.11: the pair ids were whatever each file had, so a pair lost from all four passed."""
    def lose(files):
        for model in sfx.MODELS:
            key = verdict_sites.SiteKey("plants", model, "")
            files[key].rows[:] = [r for r in files[key].rows if r["pair_id"] != PAIRS[0]]

    with pytest.raises(ValueError, match="plants"):
        sfx.readout(tmp_path, files_edit=lose)


@pytest.mark.parametrize("role", ["plant", "decoy"])
def test_one_model_missing_one_role_of_a_pair_is_refused(tmp_path, role):
    def lose(files):
        key = verdict_sites.SiteKey("plants", "labels_sukun", "")
        files[key].rows[:] = [r for r in files[key].rows
                              if (r["pair_id"], r["role"]) != (PAIRS[1], role)]

    with pytest.raises(ValueError, match="plants"):
        sfx.readout(tmp_path, files_edit=lose)


def test_the_committed_plant_verdicts_must_be_the_digest_the_readout_records(tmp_path):
    with pytest.raises(ValueError, match="verdicts_sha256"):
        sfx.readout(tmp_path, tamper=(f"{sfx.PLANT_DIR}/verdicts.jsonl",))


# --- r30 §7 item 5 -----------------------------------------------------------------------------


@pytest.mark.parametrize("field,value", [("stratum", "final_wasl"), ("prescribed", "sukun")])
def test_a_take_row_that_disagrees_with_the_frozen_site_is_refused(tmp_path, field, value):
    def wrong(files):
        rows = files[verdict_sites.SiteKey("takes", "h448", "")].rows
        next(r for r in rows if r["stratum"] == "mid_word")[field] = value

    with pytest.raises(ValueError, match=field):
        sfx.readout(tmp_path, files_edit=wrong)


def test_a_take_whose_intent_the_owner_did_not_keep_is_refused(tmp_path):
    """The take log keeps one take per site and intent; a row for an intent it did not keep is
    not a take of the log (the site's drop take is un-kept here, its row stays in the file)."""
    def unkeep(inputs):
        rows = [json.loads(line) for line in inputs["deliberate_take_log"].decode().splitlines()
                if line.strip()]
        for row in rows:
            if row["site_id"].startswith("final_wasl:3:") and row["intent"] == "drop":
                row["kept"] = False
        inputs["deliberate_take_log"] = "".join(
            json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8")

    with pytest.raises(ValueError, match="intent"):
        sfx.readout(tmp_path, input_edit=unkeep)


def test_a_panel_row_whose_prescribed_mark_is_not_the_draws_is_refused(tmp_path):
    def wrong(files):
        row = files[verdict_sites.SiteKey("panel", "control", "")].rows[0]
        row["prescribed"] = "kasra" if row["prescribed"] != "kasra" else "fatha"

    with pytest.raises(ValueError, match="prescribed"):
        sfx.readout(tmp_path, files_edit=wrong)


# --- r30 §6: flag_tashkeel ---------------------------------------------------------------------


def mark_tashkeel(file_rows):
    for row in file_rows:
        if row["graded"] and row["flagged"] and row["word"] % 3 == 0:
            row["causes"] = ["tashkeel"]


def tashkeel_flags(rows):
    """Give some of every ship file's graded, flagged words the tashkeel cause."""
    for model in sfx.FLAG_TASHKEEL_MODELS:
        mark_tashkeel(rows[(fx.CONFIRM_1, model, "strict", fx.SHIP_FLAG[model], "checks")])


def universe(model):
    rows = fx.make_rows(fx.CONFIRM_1, model, "strict", fx.SHIP_FLAG[model], "checks")
    mark_tashkeel(rows)
    return [(r["key"], r["word"]) for r in rows if "tashkeel" in r["causes"]]


def fill(files):
    for model in sfx.FLAG_TASHKEEL_MODELS:
        files[verdict_sites.SiteKey("flag_tashkeel", model, "")].rows[:] = [
            {"key": key, "word": word, "tashkeel_errors": [["fatha", "damma", 0]]}
            for key, word in universe(model)]


def test_a_complete_flag_tashkeel_file_per_model_reads_out(tmp_path):
    out = sfx.readout(tmp_path, grade_edit=tashkeel_flags, files_edit=fill)
    assert out["rows"]["OP_CLASSES"]["status"] == "computed"
    assert all(len(universe(model)) > 0 for model in sfx.FLAG_TASHKEEL_MODELS)


def test_a_flagged_tashkeel_word_with_no_row_is_refused(tmp_path):
    def lose(files):
        fill(files)
        files[verdict_sites.SiteKey("flag_tashkeel", "control", "")].rows.pop()

    sfx.readout(tmp_path / "complete", grade_edit=tashkeel_flags, files_edit=fill)
    with pytest.raises(ValueError, match="flag_tashkeel"):
        sfx.readout(tmp_path, grade_edit=tashkeel_flags, files_edit=lose)


def test_a_row_for_a_word_the_grade_file_does_not_flag_for_tashkeel_is_refused(tmp_path):
    def extra(files):
        fill(files)
        rows = fx.make_rows(fx.CONFIRM_1, "h448", "strict", "off", "checks")
        other = next(r for r in rows if not r["flagged"])
        files[verdict_sites.SiteKey("flag_tashkeel", "h448", "")].rows.append(
            {"key": other["key"], "word": other["word"], "tashkeel_errors": [["fatha", "damma", 0]]})

    sfx.readout(tmp_path / "complete", grade_edit=tashkeel_flags, files_edit=fill)
    with pytest.raises(ValueError, match="flag_tashkeel"):
        sfx.readout(tmp_path, grade_edit=tashkeel_flags, files_edit=extra)


def test_a_flagged_tashkeel_word_with_no_error_is_refused(tmp_path):
    def empty(files):
        fill(files)
        files[verdict_sites.SiteKey("flag_tashkeel", "labels_sukun", "")].rows[0][
            "tashkeel_errors"] = []

    sfx.readout(tmp_path / "complete", grade_edit=tashkeel_flags, files_edit=fill)
    with pytest.raises(ValueError, match="flag_tashkeel"):
        sfx.readout(tmp_path, grade_edit=tashkeel_flags, files_edit=empty)
