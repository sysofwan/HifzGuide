"""The label set: shards, manifest, provenance and the per-rule statistics (#342).

``tlog_labels.write_label_set(out_dir, shards, *, parents, parameters, inputs, code_commit,
source="tlog") -> Path`` writes a directory of label shards (``shards`` maps each shard's path
relative to ``out_dir`` to an iterable of records, written one shard at a time in sorted path
order, each iterable consumed once), then ``labels.manifest.json`` and ``provenance.json``
(:func:`training.lineage.write_provenance`, ``kind="label"``, data slice ``tlog.training.v2``,
the shards as label files), and returns the manifest's path. ``read_label_set(manifest_path)``
streams every record of the shards the manifest names, refusing a shard whose digest differs.

The manifest holds ``format``, ``lattice`` (``sample_rate`` 16000, ``samples_per_frame`` 640),
``ignore_index``, ``vocabulary`` (the student vocabulary), ``terms``, ``arm_terms``,
``parameters`` (given; ``unsure_margin``, ``max_sukun_frames`` and ``flip_recipe`` are required),
``inputs`` and ``code_commit`` (both as given), ``parents``, ``shards`` (``path``, ``sha256``,
``records``, ``labelled``, ``skipped``) and ``statistics`` (:func:`tlog_labels.rule_counts` of
the whole set).

``rule_counts(records)`` is what the real run reports: ``words`` (words per rule), ``frames``
(frames per term), ``sites`` (sukun sites per case, then outcome) and ``skipped`` (items per
reason), each listing only what occurs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tadabur.phoneme_vocab import STUDENT_ID_TO_CHAR, SUKUN_ID, PHONEME_CHAR_TO_ID
from training import lineage
from training import tlog_labels as tl

FATHA = PHONEME_CHAR_TO_ID["َ"]
HUB_REVISION = "01a1ef9fbe40d144ef845101e89ff924aed3fef5"
BASE = lineage.base_parent(HUB_REVISION)
H448 = {"name": "h448", "path": "tools/runs/h448_stream/checkpoint.pt",
        "sha256": "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a"}
C95 = {"name": "warm start", "sha256": "8490b63d0664827d5a2e2e3121eb4af7b22069273db39268c7638cc7d8839cd6"}
PARAMETERS = {"unsure_margin": 1.0, "max_sukun_frames": 2,
              "flip_recipe": "overlap-window-2.5s+augmentation-seeds-0-1"}
INPUTS = {"row_set": "tlog.training.v2", "rows_sha256": "12" * 32}
COMMIT = "a" * 40
CLEAN_SHARD = "labels/clean/clean-00001-of-00411.jsonl.gz"
NOISY_SHARD = "labels/clean/clean-00002-of-00411.jsonl.gz"


def _word(rule, *, sites=(), flipped=False):
    return {"rule": rule, "margin": 0.0, "flipped": flipped, "ops": [],
            "sites": [list(site) for site in sites]}


def _record(row, words=(), *, sub=(), sukun=(), blank=(), shard_file="clean-00001-of-00411"):
    body = {"status": "labelled", "skip_reason": None, "frames": 300, "words": list(words),
            "terms": {"sub": [list(r) for r in sub], "sukun": [list(r) for r in sukun],
                      "blank": [list(r) for r in blank]}}
    return tl.make_record({"split": "clean", "shard_file": shard_file, "row": row}, "ab" * 32, body,
                          reference="بَنُ", offsets=[0, 2, 4], pauses=[],
                          span={"surah": 112, "from": "1:1", "to": "1:2"})


def _skipped(row, reason, shard_file="clean-00001-of-00411"):
    return tl.skipped_record({"split": "clean", "shard_file": shard_file, "row": row},
                             "cd" * 32, frames=40, reason=reason)


def _first_shard():
    return [
        _record(0, [_word("agree", sites=[(2, "wasl_final", "labelled")]), _word("agree")],
                sukun=[(5, 2, SUKUN_ID)], blank=[(2, 1, 0), (7, 1, 0)]),
        _record(1, [_word("unsure", flipped=True), _word("confident"), _word("omitted")],
                sub=[(10, 1, FATHA)]),
        _skipped(2, "too_few_frames"),
    ]


def _second_shard():
    return [
        _record(0, [_word("agree", sites=[(2, "waqf_final", "no_blank_frame"),
                                          (6, "wasl_final", "flipped")]), _word("ineligible")],
                shard_file="clean-00002-of-00411"),
        _skipped(1, "not_identified", shard_file="clean-00002-of-00411"),
        _skipped(2, "too_few_frames", shard_file="clean-00002-of-00411"),
    ]


def _write(out_dir, **overrides):
    arguments = {
        "shards": {CLEAN_SHARD: _first_shard(), NOISY_SHARD: _second_shard()},
        "parents": [BASE], "parameters": PARAMETERS, "inputs": INPUTS, "code_commit": COMMIT,
    }
    arguments.update(overrides)
    return tl.write_label_set(out_dir, **arguments)


def _manifest(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --- the statistics ----------------------------------------------------------------------------------


def test_the_statistics_count_words_frames_sites_and_skips():
    records = _first_shard() + _second_shard()

    assert tl.rule_counts(records) == {
        "words": {"agree": 3, "unsure": 1, "confident": 1, "omitted": 1, "ineligible": 1},
        "frames": {"sub": 1, "sukun": 2, "blank": 2},
        "sites": {
            "wasl_final": {"labelled": 1, "flipped": 1},
            "waqf_final": {"no_blank_frame": 1},
        },
        "skipped": {"too_few_frames": 2, "not_identified": 1},
    }


def test_the_statistics_of_nothing_are_empty_counts():
    assert tl.rule_counts([]) == {"words": {}, "frames": {}, "sites": {}, "skipped": {}}


def test_the_statistics_are_the_same_in_any_order():
    records = _first_shard() + _second_shard()

    assert tl.rule_counts(reversed(records)) == tl.rule_counts(records)


# --- the written set ---------------------------------------------------------------------------------


def test_a_label_set_is_shards_a_manifest_and_a_provenance_record(tmp_path):
    manifest_path = _write(tmp_path / "labels")

    root = tmp_path / "labels"
    assert manifest_path == root / "labels.manifest.json"
    assert (root / CLEAN_SHARD).is_file() and (root / NOISY_SHARD).is_file()
    assert (root / lineage.FILENAME).is_file()


def test_the_manifest_records_the_format_the_parameters_and_the_inputs(tmp_path):
    manifest = _manifest(_write(tmp_path))

    assert manifest["format"] == tl.FORMAT == "tlog-labels/1"
    assert manifest["lattice"] == {"sample_rate": 16000, "samples_per_frame": 640}
    assert manifest["ignore_index"] == -100
    assert manifest["vocabulary"] == list(STUDENT_ID_TO_CHAR)
    assert manifest["terms"] == list(tl.TERMS)
    assert manifest["arm_terms"] == {arm: list(terms) for arm, terms in tl.ARM_TERMS.items()}
    assert manifest["parameters"]["unsure_margin"] == 1.0
    assert manifest["parameters"]["max_sukun_frames"] == 2
    assert manifest["parameters"]["flip_recipe"] == PARAMETERS["flip_recipe"]
    assert manifest["inputs"] == INPUTS
    assert manifest["code_commit"] == COMMIT
    assert manifest["parents"] == [BASE]


def test_the_manifest_lists_every_shard_with_its_digest_and_counts(tmp_path):
    root = tmp_path / "set"
    manifest = _manifest(_write(root))

    assert manifest["shards"] == [
        {"path": CLEAN_SHARD, "sha256": hashlib.sha256((root / CLEAN_SHARD).read_bytes()).hexdigest(),
         "records": 3, "labelled": 2, "skipped": 1},
        {"path": NOISY_SHARD, "sha256": hashlib.sha256((root / NOISY_SHARD).read_bytes()).hexdigest(),
         "records": 3, "labelled": 1, "skipped": 2},
    ]


def test_the_manifest_carries_the_statistics_of_the_whole_set(tmp_path):
    manifest = _manifest(_write(tmp_path))

    assert manifest["statistics"] == tl.rule_counts(_first_shard() + _second_shard())


def test_the_provenance_names_the_base_teacher_and_hashes_the_shards(tmp_path):
    root = tmp_path / "set"
    manifest = _manifest(_write(root))

    provenance = json.loads((root / lineage.FILENAME).read_text(encoding="utf-8"))

    assert provenance["kind"] == "label" and provenance["source"] == "tlog"
    assert provenance["parents"] == [BASE]
    assert provenance["data_slices"] == ["tlog.training.v2"]
    assert {entry["sha256"] for entry in provenance["label_files"]} == {
        shard["sha256"] for shard in manifest["shards"]}


def test_the_shards_are_written_one_at_a_time_so_the_set_streams(tmp_path):
    root = tmp_path / "set"

    def second_shard():
        # by the time the second shard is first pulled, the first is complete on disk
        assert (root / CLEAN_SHARD).is_file()
        yield from _second_shard()

    _write(root, shards={CLEAN_SHARD: iter(_first_shard()), NOISY_SHARD: second_shard()})

    assert len(list(tl.read_label_set(root / "labels.manifest.json"))) == 6


def test_a_rerun_in_another_directory_writes_identical_bytes(tmp_path):
    _write(tmp_path / "one")
    _write(tmp_path / "two")

    for name in ("labels.manifest.json", lineage.FILENAME, CLEAN_SHARD, NOISY_SHARD):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()


def test_the_set_reads_back_every_record_in_shard_then_row_order(tmp_path):
    manifest_path = _write(tmp_path)

    assert list(tl.read_label_set(manifest_path)) == _first_shard() + _second_shard()


def test_a_shard_that_no_longer_matches_its_digest_is_refused(tmp_path):
    manifest_path = _write(tmp_path)
    shard = tmp_path / CLEAN_SHARD
    shard.write_bytes(shard.read_bytes() + b"x")

    with pytest.raises(ValueError):
        list(tl.read_label_set(manifest_path))


# --- what a label set refuses ------------------------------------------------------------------------


def _writes_nothing(root):
    return not (root / "labels.manifest.json").exists() and not (root / lineage.FILENAME).exists()


def test_a_warm_start_is_not_a_labeller(tmp_path):
    with pytest.raises(ValueError):
        _write(tmp_path, parents=[H448])

    assert _writes_nothing(tmp_path)


def test_the_base_teacher_beside_a_second_parent_is_refused_too(tmp_path):
    with pytest.raises(ValueError):
        _write(tmp_path, parents=[BASE, H448])

    assert _writes_nothing(tmp_path)


def test_a_set_with_no_parent_is_refused(tmp_path):
    with pytest.raises(ValueError):
        _write(tmp_path, parents=[])

    assert _writes_nothing(tmp_path)


def test_an_excluded_lineage_is_refused(tmp_path):
    with pytest.raises((ValueError, SystemExit)):
        _write(tmp_path, parents=[C95])

    assert _writes_nothing(tmp_path)


@pytest.mark.parametrize("source", ["device", "mining"])
def test_only_tlog_audio_is_labelled(tmp_path, source):
    with pytest.raises((ValueError, SystemExit)):
        _write(tmp_path, source=source)

    assert _writes_nothing(tmp_path)


@pytest.mark.parametrize("missing", ["unsure_margin", "max_sukun_frames", "flip_recipe"])
def test_every_run_parameter_must_be_recorded(tmp_path, missing):
    parameters = {name: value for name, value in PARAMETERS.items() if name != missing}

    with pytest.raises(ValueError):
        _write(tmp_path, parameters=parameters)

    assert _writes_nothing(tmp_path)


def test_a_flip_signal_cannot_be_recorded_under_the_recipe_none(tmp_path):
    # _first_shard holds a flipped word: a run that perturbed nothing cannot have flips
    with pytest.raises(ValueError):
        _write(tmp_path, parameters={**PARAMETERS, "flip_recipe": "none"})

    assert _writes_nothing(tmp_path)


def test_a_recipe_that_flips_nothing_in_the_whole_set_is_refused(tmp_path):
    unflipped = [_record(0, [_word("agree")]), _record(1, [_word("confident")])]

    with pytest.raises(ValueError):
        _write(tmp_path, shards={CLEAN_SHARD: unflipped})

    assert _writes_nothing(tmp_path)


def test_all_false_flips_are_allowed_under_the_recipe_none(tmp_path):
    unflipped = [_record(0, [_word("agree")]), _record(1, [_word("confident")])]

    manifest = _manifest(_write(tmp_path, shards={CLEAN_SHARD: unflipped},
                                parameters={**PARAMETERS, "flip_recipe": "none"}))

    assert manifest["parameters"]["flip_recipe"] == "none"


# --- regressions: parent identity, reader version and failed-run cleanup (selfcheck r1) -----


def test_a_base_teacher_parent_may_carry_its_weights_digest(tmp_path):
    pinned = {**BASE, "sha256": "11" * 32}

    manifest = _manifest(_write(tmp_path, parents=[pinned]))

    assert manifest["parents"] == [pinned]
    provenance = json.loads((tmp_path / lineage.FILENAME).read_text(encoding="utf-8"))
    assert provenance["parents"] == [pinned]


def test_a_manifest_of_another_format_is_refused(tmp_path):
    manifest_path = _write(tmp_path)
    manifest = _manifest(manifest_path)
    manifest["format"] = "tlog-labels/2"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError):
        list(tl.read_label_set(manifest_path))


def test_a_manifest_whose_terms_were_edited_is_refused(tmp_path):
    manifest_path = _write(tmp_path)
    manifest = _manifest(manifest_path)
    manifest["terms"] = ["sub", "omit"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError):
        list(tl.read_label_set(manifest_path))


def test_a_refused_flip_rule_leaves_no_shards_behind(tmp_path):
    unflipped = [_record(0, [_word("agree")]), _record(1, [_word("confident")])]

    with pytest.raises(ValueError):
        _write(tmp_path, shards={CLEAN_SHARD: unflipped})

    assert not (tmp_path / CLEAN_SHARD).exists()
    assert _writes_nothing(tmp_path)


# --- regressions: declared inputs and destructive reruns (reviewer r1 R1.2, R1.3) -----------


def test_excluded_input_metadata_is_refused_before_anything_is_written(tmp_path):
    inputs = {"row_set": "tlog.mined.c95", "rows_sha256": "12" * 32}

    with pytest.raises((ValueError, SystemExit)):
        _write(tmp_path, inputs=inputs)

    assert _writes_nothing(tmp_path)
    assert not (tmp_path / CLEAN_SHARD).exists()


def test_a_row_set_outside_the_training_slice_is_refused(tmp_path):
    with pytest.raises(ValueError):
        _write(tmp_path, inputs={"row_set": "tlog.look", "rows_sha256": "12" * 32})

    assert _writes_nothing(tmp_path)
    assert not (tmp_path / CLEAN_SHARD).exists()


def test_a_failed_rerun_leaves_the_published_set_byte_identical(tmp_path):
    manifest_path = _write(tmp_path)
    published = {
        name: (tmp_path / name).read_bytes()
        for name in ("labels.manifest.json", lineage.FILENAME, CLEAN_SHARD, NOISY_SHARD)
    }

    with pytest.raises(ValueError):
        _write(tmp_path, parameters={**PARAMETERS, "flip_recipe": "none"})

    for name, data in published.items():
        assert (tmp_path / name).read_bytes() == data
    assert list(tl.read_label_set(manifest_path)) == _first_shard() + _second_shard()
