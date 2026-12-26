"""The decode manifests the site files name, the confirm.1 frame, and the order the manifests were
committed in (#348, PR 3a), written before the code: architect r30 §4 and §7 item 8 as amended by
principal r16 (the order rule replaces r30's commit-id provenance), and Sol's finding R1.5.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``training.verdict_readout`` reading a run; the synthetic checkout is a
real git repository, ``verdict_readout_site_fixtures.readout``)
--------------------------------------------------------------------------------------------
* **Every manifest is opened and hashed.** Each site file's ``decode_manifest`` = ``{path, sha256}``
  (repo-relative) names a committed file whose SHA-256 the readout computes; a file that is missing,
  or whose bytes are not the digest, is a ``ValueError`` naming ``decode_manifest``. Files of one
  model and decode set (``look_words`` and ``panel``; ``flag_tashkeel`` and ``tau_s_words`` with the
  model's confirm.1 manifest) name the same manifest, else a ``ValueError`` naming ``manifest``.
* **A confirm.1 manifest is** ``{"producer": {"model", "model_ref", "identity", "fingerprints":
  {"checks", "posteriors"}}, "items": [...]}`` (R2.11, ``test_verdict_site_sol_r2_producer.py``);
  its ``identity``'s revision or digest must be the header's model identity (``ValueError`` naming
  ``identity``) and ``fingerprints.checks``, with ``model`` and ``policy`` set aside, the freeze's
  ``decode.fresh_look`` (``ValueError`` naming ``fingerprint``): labels_sukun's must carry ``tau_s`` (the record's 0.5) and
  ``reported_tau_s`` (the record's list) and base, h448 and control neither, else a ``ValueError``
  naming ``tau_s`` (stripped only to match the rest of the fingerprint, and to compare a
  ``tau_s_words`` variant file with its manifest). The header's
  ``confirm_1_manifests[model]`` is that file; its digest must be the file's.
* **The frame.** ``frame_list`` (header) is a committed JSONL file of ``{key, surah, ayah,
  start_word, words, gating}`` rows. All four models' manifests carry the identical frame (key,
  surah, ayah, start_word, margins, gating) and it is the frame list's (``ValueError`` naming
  ``frame``); a manifest that lacks an item, or holds another, is a refusal; the grade files'
  (key, word) universe is exactly the frame's margins words (``ValueError`` naming ``frame``).
* **The order rule (principal r16).** No commit id sits in any provenance. The readout finds the
  commit that ADDED each confirm.1 manifest on the current history (``git log --diff-filter=A``)
  and requires base's and h448's to be proper ancestors of both arms' (``ValueError`` naming
  ``ancestor``): the arms were decoded after the baselines were committed. A manifest in the same
  commit as an arm's is a refusal too.
"""

from __future__ import annotations

import pytest

from training import verdict_readout_site_fixtures as sfx
from training import verdict_sites

CONTROL_PLANTS = f"{sfx.MANIFEST_DIR}/control.plants.json"
CONTROL_LOOK = f"{sfx.MANIFEST_DIR}/control.fresh_look.json"
CONFIRM = sfx.confirm_1_path


def test_the_tidy_run_reads_out_with_manifests_committed_baselines_first(tmp_path):
    out = sfx.readout(tmp_path)
    assert out["rows"]["S3"]["status"] == "computed" and out["rows"]["X2"]["status"] == "computed"


@pytest.mark.parametrize("path", [CONTROL_PLANTS, CONFIRM("control"), CONFIRM("labels_sukun")])
def test_a_manifest_whose_bytes_are_not_its_digest_is_refused(tmp_path, path):
    with pytest.raises(ValueError, match="decode_manifest|sha256"):
        sfx.readout(tmp_path, tamper=(path,))


@pytest.mark.parametrize("path", [CONTROL_PLANTS, CONFIRM("control")])
def test_a_manifest_that_is_not_committed_is_refused(tmp_path, path):
    with pytest.raises(ValueError, match="decode_manifest|missing"):
        sfx.readout(tmp_path, remove=(path,))


def test_two_files_of_one_model_and_decode_set_must_name_the_same_manifest(tmp_path):
    def split(files):
        look = files[verdict_sites.SiteKey("look_words", "control", "")]
        other = files[verdict_sites.SiteKey("plants", "control", "")]
        files[verdict_sites.SiteKey("look_words", "control", "")] = look._replace(
            decode_manifest=other.decode_manifest)

    with pytest.raises(ValueError, match="manifest"):
        sfx.readout(tmp_path, files_edit=split)


def test_a_manifest_that_belongs_to_another_model_is_refused(tmp_path):
    def swapped(manifests):
        manifests["control"]["producer"]["identity"] = manifests["labels_sukun"]["producer"][
            "identity"]

    with pytest.raises(ValueError, match="identity"):
        sfx.readout(tmp_path, manifest_edit=swapped)


def test_a_manifest_decoded_by_another_engine_than_the_freezes_is_refused(tmp_path):
    def other(manifests):
        manifests["control"]["producer"]["fingerprints"]["checks"]["batch_size"] = 99

    with pytest.raises(ValueError, match="fingerprint"):
        sfx.readout(tmp_path, manifest_edit=other)


def tau_s_edit(model, change):
    def edit(manifests):
        change(manifests[model]["producer"]["fingerprints"]["checks"])

    return edit


@pytest.mark.parametrize("case", [
    "wrong_value", "missing_value", "wrong_reported_list", "missing_reported_list"])
def test_labels_sukuns_manifest_must_carry_the_records_tau_s_and_reported_list(tmp_path, case):
    change = {
        "wrong_value": lambda fp: fp.update(tau_s=0.9),
        "missing_value": lambda fp: fp.pop("tau_s"),
        "wrong_reported_list": lambda fp: fp.update(reported_tau_s=[0.1]),
        "missing_reported_list": lambda fp: fp.pop("reported_tau_s"),
    }[case]
    with pytest.raises(ValueError, match="tau_s"):
        sfx.readout(tmp_path, manifest_edit=tau_s_edit("labels_sukun", change))


@pytest.mark.parametrize(("model", "stray"), [
    ("base", {"tau_s": 0.5}), ("h448", {"tau_s": 0.5}), ("control", {"tau_s": 0.5}),
    ("control", {"reported_tau_s": [0.1, 0.9]})])
def test_a_manifest_of_a_model_without_the_dial_must_carry_no_tau_s(tmp_path, model, stray):
    with pytest.raises(ValueError, match="tau_s"):
        sfx.readout(tmp_path, manifest_edit=tau_s_edit(model, lambda fp: fp.update(stray)))


def test_a_header_digest_that_is_not_the_manifests_is_refused(tmp_path):
    with pytest.raises(ValueError, match="sha256|confirm_1_manifests"):
        sfx.readout(tmp_path, header_edit=lambda head: head["confirm_1_manifests"]["h448"].update(
            sha256="ab" * 32))


# --- the frame -------------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["control", "labels_sukun", "base"])
def test_a_manifest_that_lacks_an_item_of_the_frame_is_refused(tmp_path, model):
    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, manifest_edit=lambda manifests: manifests[model]["items"].pop(0))


@pytest.mark.parametrize("field,value", [("start_word", 2), ("surah", 99), ("ayah", 9),
                                         ("gating", False)])
def test_an_arm_that_places_an_item_differently_is_refused(tmp_path, field, value):
    def move(manifests):
        manifests["labels_sukun"]["items"][0][field] = value

    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, manifest_edit=move)


def test_an_arm_with_other_margin_words_than_the_frame_is_refused(tmp_path):
    def trim(manifests):
        manifests["control"]["items"][0]["margins"].pop("10")

    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, manifest_edit=trim)


def test_an_arm_that_holds_an_item_the_frame_does_not_is_refused(tmp_path):
    def extra(manifests):
        manifests["control"]["items"].append(
            {**manifests["control"]["items"][0], "key": "fresh_confirm_1:9:9"})

    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, manifest_edit=extra)


def test_the_committed_frame_list_must_match_the_manifests(tmp_path):
    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, frame_edit=lambda frame: frame.pop())

    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path / "b", frame_edit=lambda frame: frame[0].update(start_word=3))


def test_a_frame_list_that_is_not_committed_is_refused(tmp_path):
    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, remove=(sfx.FRAME_LIST,))


def test_the_grade_universe_must_be_the_frames_margin_words(tmp_path):
    """A frame item the grade files do not hold (and the reverse) is a refusal: r30 §7 item 8d."""
    def drop(manifests):
        for manifest in manifests.values():
            manifest["items"].pop()

    def drop_listed(frame):
        frame.pop()

    with pytest.raises(ValueError, match="frame|universe"):
        sfx.readout(tmp_path, manifest_edit=drop, frame_edit=drop_listed)


# --- the order rule ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ["arms_first", "same_commit"])
def test_the_baselines_must_be_committed_before_the_arms(tmp_path, order):
    with pytest.raises(ValueError, match="ancestor"):
        sfx.readout(tmp_path, order=order)


def test_a_baseline_committed_after_an_arm_is_refused_even_when_the_other_is_first(tmp_path):
    """base's manifest is committed first, h448's only with the arms: still a refusal."""
    with pytest.raises(ValueError, match="ancestor"):
        sfx.readout(tmp_path, order="h448_late")
