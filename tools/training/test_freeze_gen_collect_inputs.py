"""The input table after round 3's rulings (#409; architect r28 §2, §3, §6, §10; principal r13 §3).

Contract this file pins (``training.freeze_inputs.INPUT_SPECS`` and the record schema)
-----------------------------------------------------------------------------------
* The take decodes are confidence-dial manifests, one directory per model, each with its own
  provenance: ``deliberate_decodes_<model>`` is
  ``tools/tadabur/deliberate_takes/decodes/<model>/manifest.json.gz`` and
  ``deliberate_decodes_provenance_<model>`` is ``.../provenance.json`` beside it (a JSONL file
  with no producer is invisible to ``freeze_scan``, r28 §2).
* ``deliberate_take_references`` is the one committed, model-free reference file beside the site
  list, ``tools/tadabur/deliberate_takes/references.jsonl`` (r13 §3; a manifest names it by digest).
* ``qdat_decode_report`` is ``tools/tadabur/nonpro_eval/report.json``: where the qdat decodes'
  fingerprints are reported (r28 §3).
* The remedies file is optional, so it is NOT a table entry: readiness never lists it.
* The table's other rules hold: unique names, no shared path but the one documented alias, and the
  schema's ``INPUT_NAMES`` stay covered (the locked ``test_freeze_gen_input_table`` checks those).

Schema (r13 §1, §2, §4): ``s3.cases`` = ``["mid_word", "wasl_final", "sakt"]`` and ``s3.engine`` =
``"site_outcomes"``; ``x1.engine`` = ``"site_outcomes"`` and ``x1.sites`` =
``"first_n_mid_word_kept_drop"``; ``g6.items`` and ``g6.reciters`` are integers. The locked
assembly tests build records from ``s3_section``/``x1_section``/``g6_section`` outputs that carry
none of these, so those tests (and ``freeze_fixtures.valid_record``) add them. The four signed
constants (``s3.cases``, ``s3.engine``, ``x1.engine``, ``x1.sites``) are REQUIRED: a record without
one is refused with a ``ValueError`` naming it, never a ``KeyError`` (orchestrator, from r13). The
collector is the one that writes them (``test_freeze_gen_collect_e2e``). ``g6.items`` and
``g6.reciters`` stay optional integers.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from training import freeze_fixtures as fixtures
from training import freeze_record
from training.freeze_inputs import INPUT_SPECS, check_inputs

BY_NAME = {spec.name: spec for spec in INPUT_SPECS}
DELIBERATE = "tools/tadabur/deliberate_takes"
MODELS = ("base", "h448")


@pytest.mark.parametrize("model", MODELS)
def test_each_take_decode_is_a_manifest_in_its_own_directory(model):
    assert BY_NAME[f"deliberate_decodes_{model}"].path == (
        f"{DELIBERATE}/decodes/{model}/manifest.json.gz")
    assert BY_NAME[f"deliberate_decodes_provenance_{model}"].path == (
        f"{DELIBERATE}/decodes/{model}/provenance.json")


def test_the_take_references_are_one_file_beside_the_site_list():
    assert BY_NAME["deliberate_take_references"].path == f"{DELIBERATE}/references.jsonl"


def test_the_qdat_decode_report_is_the_nonpro_report():
    assert BY_NAME["qdat_decode_report"].path == "tools/tadabur/nonpro_eval/report.json"


@pytest.mark.parametrize("name", [
    "deliberate_decodes_provenance_base", "deliberate_decodes_provenance_h448",
    "deliberate_take_references", "qdat_decode_report"])
def test_a_new_input_is_a_plain_unsigned_file(name):
    spec = BY_NAME[name]

    assert not spec.directory and spec.recorded_in is None and spec.sha256 is None


def test_the_remedies_file_is_not_a_required_input():
    assert not [spec for spec in INPUT_SPECS if "remed" in spec.name or "remed" in spec.path]


def test_readiness_on_an_empty_checkout_lists_the_new_inputs(tmp_path):
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True)

    missing = {problem.name for problem in check_inputs(INPUT_SPECS, repo=Path(tmp_path))}

    assert {"deliberate_decodes_provenance_base", "deliberate_decodes_provenance_h448",
            "deliberate_take_references", "qdat_decode_report"} <= missing


# --- the schema's new fields ---------------------------------------------------------------


def _record(**edits) -> dict:
    record = fixtures.valid_record()
    record["g6"].update(items=1505, reciters=161)
    for dotted, value in edits.items():
        section, key = dotted.split("__")
        record[section][key] = value
    return record


def test_a_record_carrying_the_new_fields_validates():
    assert freeze_record.validate(_record()) is None


def test_the_fixture_record_carries_the_four_signed_constants():
    record = fixtures.valid_record()

    assert record["s3"]["cases"] == ["mid_word", "wasl_final", "sakt"]
    assert (record["s3"]["engine"], record["x1"]["engine"]) == ("site_outcomes", "site_outcomes")
    assert record["x1"]["sites"] == "first_n_mid_word_kept_drop"
    assert freeze_record.validate(record) is None


@pytest.mark.parametrize("section, key", [
    ("s3", "cases"), ("s3", "engine"), ("x1", "engine"), ("x1", "sites")])
def test_a_record_without_a_signed_constant_is_refused_naming_it(section, key):
    record = _record()
    del record[section][key]

    with pytest.raises(ValueError, match=f"{section}.{key}"):
        freeze_record.validate(record)


@pytest.mark.parametrize("section, key", [
    ("s3", "cases"), ("s3", "engine"), ("x1", "engine"), ("x1", "sites")])
def test_every_one_of_them_is_in_the_signed_constant_table(section, key):
    assert f"{section}.{key}" in {dotted for dotted, _, _ in freeze_record.SIGNED_CONSTANTS}


def test_a_record_without_the_optional_g6_counts_still_validates():
    assert freeze_record.validate(fixtures.valid_record()) is None


@pytest.mark.parametrize("edit", [
    {"s3__cases": ["mid_word", "wasl_final", "sakt", "waqf_final"]},
    {"s3__cases": ["mid_word", "wasl_final"]},
    {"s3__engine": "carrier_readings"},
    {"x1__engine": "followed_by_mark"},
    {"x1__sites": "all_kept_drop"},
])
def test_a_signed_rule_written_otherwise_is_refused_naming_it(edit):
    (dotted,) = edit
    section, key = dotted.split("__")

    with pytest.raises(ValueError, match=f"{section}.{key}"):
        freeze_record.validate(_record(**edit))


@pytest.mark.parametrize("edit", [
    {"g6__items": "1505"}, {"g6__reciters": 161.5}, {"g6__items": True}])
def test_g6_item_and_reciter_counts_must_be_integers(edit):
    (dotted,) = edit
    key = dotted.split("__")[1]

    with pytest.raises(ValueError, match=f"g6.{key}"):
        freeze_record.validate(_record(**edit))
