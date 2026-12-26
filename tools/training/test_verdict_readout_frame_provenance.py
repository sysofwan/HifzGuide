"""The arms' ``confirm_1_frame`` provenance digests and the manifests' ``pins`` (#348, PR 3b-i),
written before the code. Amendment 3 C1, "What the readout checks": the list and baseline
manifests the readout reads must be byte-identical to the earlier commit's and "match the digests
in every arm's provenance".

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
**The field has one definition, in ``training.verdict_frame``** (the module #410's arm launcher
imports):

* ``PROVENANCE_KEY == "confirm_1_frame"`` and ``PROVENANCE_FIELDS == ("list_sha256",
  "base_manifest_sha256", "h448_manifest_sha256")``;
* ``provenance_slice(list_sha256=, base_manifest_sha256=, h448_manifest_sha256=)`` returns the
  ``data_slices`` entry ``{"confirm_1_frame": {the three digests}}`` the launcher hands to
  ``lineage.write_provenance`` (that writer takes no other top-level key);
* ``arm_provenance_path(manifest_path)`` is where an arm's confirm.1 decode provenance sits: beside
  its manifest, named after it: the manifest's name minus ``.json.gz`` or ``.json``, prefixed with
  ``provenance.`` (the lineage guard scans ``provenance*.json``);
* ``check_provenance(provenance, expected, what)`` takes the parsed provenance and ``expected``
  (the same three fields) and raises ``ValueError`` naming ``confirm_1_frame`` unless the
  provenance holds exactly one ``confirm_1_frame`` slice with exactly the three fields, each a
  lower-case 64-digit hex string, equal to ``expected``.

**The readout** reads each arm's provenance (control's and labels_sukun's, at
``arm_provenance_path`` of the header's ``confirm_1_manifests[arm]['path']``) as a committed,
unmodified file, and requires its digests to be the SHA-256 of the committed frame list and of
base's and h448's confirm.1 manifests. A provenance that is absent, uncommitted, malformed or
different refuses (a ``ValueError`` naming ``confirm_1_frame`` or ``provenance``). The baselines'
own provenance (written by ``confirm_decode``) is not read. The existing order and byte-identity
checks stay.

**Pins.** Each of the four confirm.1 manifests carries ``pins`` equal to ``{"muraja_commit",
"harness_binary_sha256"}`` of the freeze record's ``pins`` (what ``confirm_decode`` writes). A
manifest whose ``pins`` is absent, not that pair or different refuses (``ValueError`` naming
``pins``). ``verdict_frame.check_pins(manifest, record, what)`` is that check.
"""

from __future__ import annotations

import copy

import pytest

from training import verdict_frame
from training import verdict_readout_fixtures as fx
from training import verdict_readout_site_fixtures as sfx

A, B, C = "a" * 64, "b" * 64, "c" * 64
EXPECTED = {"list_sha256": A, "base_manifest_sha256": B, "h448_manifest_sha256": C}


def provenance(**over) -> dict:
    return {"kind": "eval", "source": "tlog", "parents": [], "label_files": [],
            "data_slices": [{"role": "fresh.confirm.1"}, {"confirm_1_frame": {**EXPECTED, **over}}]}


# --- the one definition --------------------------------------------------------------------------


def test_the_field_is_defined_once_in_verdict_frame():
    assert verdict_frame.PROVENANCE_KEY == "confirm_1_frame"
    assert tuple(verdict_frame.PROVENANCE_FIELDS) == tuple(EXPECTED)
    assert verdict_frame.provenance_slice(**EXPECTED) == {"confirm_1_frame": EXPECTED}


@pytest.mark.parametrize("manifest, path", [
    ("tools/tadabur/verdict_decodes/control.confirm_1.json.gz",
     "tools/tadabur/verdict_decodes/provenance.control.confirm_1.json"),
    ("tools/tadabur/verdict_decodes/labels_sukun.confirm_1.json",
     "tools/tadabur/verdict_decodes/provenance.labels_sukun.confirm_1.json")])
def test_an_arms_provenance_sits_beside_its_manifest(manifest, path):
    assert verdict_frame.arm_provenance_path(manifest) == path


@pytest.mark.parametrize("manifest", [
    "tools/tadabur/verdict_decodes/control.confirm_1.json.gz",
    "tools/tadabur/verdict_decodes/labels_sukun.confirm_1.json"])
def test_an_arms_provenance_is_a_file_the_lineage_guard_scans(manifest):
    from training import test_lineage_guard

    assert test_lineage_guard.is_manifest(verdict_frame.arm_provenance_path(manifest))


def test_a_matching_provenance_is_accepted():
    verdict_frame.check_provenance(provenance(), EXPECTED, "control")


def test_the_launchers_writer_produces_a_provenance_the_check_accepts(tmp_path):
    import json

    from training import lineage

    path = lineage.write_provenance(
        tmp_path, kind="eval", source="tlog",
        data_slices=[{"role": "fresh.confirm.1"}, verdict_frame.provenance_slice(**EXPECTED)],
        filename="provenance.control.confirm_1.json")
    verdict_frame.check_provenance(json.loads(path.read_text(encoding="utf-8")), EXPECTED,
                                   "control")


def frame_of(p):
    return p["data_slices"][1]["confirm_1_frame"]


DEFECTS = {
    "no_slice": lambda p: p.update(data_slices=[{"role": "fresh.confirm.1"}]),
    "two_slices": lambda p: p["data_slices"].append(copy.deepcopy(p["data_slices"][1])),
    "not_an_object": lambda p: p["data_slices"][1].update(confirm_1_frame=[A, B, C]),
    "missing_field": lambda p: frame_of(p).pop("h448_manifest_sha256"),
    "extra_field": lambda p: frame_of(p).update(extra=A),
    "not_hex": lambda p: frame_of(p).update(list_sha256="z" * 64),
    "short": lambda p: frame_of(p).update(list_sha256=frame_of(p)["list_sha256"][:63]),
    "upper_case": lambda p: frame_of(p).update(
        list_sha256=frame_of(p)["list_sha256"].upper().replace("0", "A")),
    "not_a_string": lambda p: frame_of(p).update(base_manifest_sha256=int("1" * 40)),
    "other_list": lambda p: frame_of(p).update(list_sha256="0" * 64),
    "other_base": lambda p: frame_of(p).update(base_manifest_sha256="0" * 64),
    "other_h448": lambda p: frame_of(p).update(h448_manifest_sha256="0" * 64),
    "no_data_slices": lambda p: p.pop("data_slices"),
}


@pytest.mark.parametrize("defect", DEFECTS)
def test_a_provenance_that_is_absent_malformed_or_different_is_refused(defect):
    broken = provenance()
    DEFECTS[defect](broken)
    with pytest.raises(ValueError, match="confirm_1_frame"):
        verdict_frame.check_provenance(broken, EXPECTED, "control")


# --- through the readout -------------------------------------------------------------------------


def edit_arm(arm, change):
    def edit(provenances):
        change(provenances, arm)

    return edit


def test_a_tidy_run_reads_out_with_the_arms_provenance_committed(tmp_path):
    out = sfx.readout(tmp_path)
    assert out["rows"]["S3"]["status"] == "computed"


#: Every defect on one arm; the three that name one of the three digests on the other as well.
READOUT_CASES = [("control", defect) for defect in sorted(DEFECTS)] + [
    ("labels_sukun", defect) for defect in ("no_slice", "other_list", "other_base", "other_h448")]


@pytest.mark.parametrize("arm, defect", READOUT_CASES)
def test_the_readout_refuses_an_arm_provenance_that_is_malformed_or_different(
        tmp_path, arm, defect):
    def change(provenances, name):
        DEFECTS[defect](provenances[name])

    with pytest.raises(ValueError, match="confirm_1_frame|provenance"):
        sfx.readout(tmp_path, provenance_edit=edit_arm(arm, change))


@pytest.mark.parametrize("arm", fx.ARMS)
def test_the_readout_refuses_a_missing_arm_provenance(tmp_path, arm):
    def drop(provenances, name):
        provenances[name] = None

    with pytest.raises(ValueError, match="confirm_1_frame|provenance"):
        sfx.readout(tmp_path, provenance_edit=edit_arm(arm, drop))


@pytest.mark.parametrize("arm", fx.ARMS)
def test_the_readout_refuses_an_arm_provenance_that_is_not_committed(tmp_path, arm):
    with pytest.raises(ValueError, match="confirm_1_frame|provenance|commit"):
        sfx.readout(tmp_path, untracked=(sfx.arm_provenance_path(arm),))


# --- pins ----------------------------------------------------------------------------------------

PIN_DEFECTS = {
    "absent": lambda m: m.pop("pins"),
    "empty": lambda m: m.update(pins={}),
    "not_an_object": lambda m: m.update(pins="pinned"),
    "other_muraja": lambda m: m["pins"].update(muraja_commit="f" * 40),
    "other_harness": lambda m: m["pins"].update(harness_binary_sha256="f" * 64),
    "missing_harness": lambda m: m["pins"].pop("harness_binary_sha256"),
    "extra_pin": lambda m: m["pins"].update(quran_db_sha256="f" * 64),
}


#: Every defect on one model; the two commonest on each of the others (arms included).
PIN_CASES = [("control", defect) for defect in sorted(PIN_DEFECTS)] + [
    (model, defect) for model in ("base", "h448", "labels_sukun")
    for defect in ("absent", "other_harness")]


@pytest.mark.parametrize("model, defect", PIN_CASES)
def test_a_manifest_whose_pins_are_not_the_freezes_is_refused(tmp_path, model, defect):
    def change(manifests):
        PIN_DEFECTS[defect](manifests[model])

    with pytest.raises(ValueError, match="pins"):
        sfx.readout(tmp_path, manifest_edit=change)


def manifest(pins=None) -> dict:
    record = fx.record()
    return {"pins": pins if pins is not None else {
        "muraja_commit": record["pins"]["muraja_commit"],
        "harness_binary_sha256": record["pins"]["harness_binary_sha256"]}}


def test_check_pins_accepts_the_freezes_pair_and_names_the_manifest_it_refuses():
    verdict_frame.check_pins(manifest(), fx.record(), "base")
    with pytest.raises(ValueError, match="pins"):
        verdict_frame.check_pins(copy.deepcopy(manifest({"muraja_commit": "0" * 40})),
                                 fx.record(), "base")
