"""The site-file format: one module writes, reads and validates it (#348, PR 3a), written before
the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``training.verdict_sites``; #410 will build its writer from this module)
-----------------------------------------------------------------------------------------------
Site rows are the per-site facts the grade files (``verdict_grades``, whose set and key lists
stay as PR 2 locked them) do not hold. A run directory holds ``run.json`` (grades) and, optionally,
``sites.json`` with one gzipped JSONL file per site file under ``site_files/``.

* ``SCHEMA = "clean-tlog-verdict-sites/1"``; ``KINDS`` (the seven per-model kinds, then
  ``tau_s_words``) and ``FIELDS[kind]`` (the exact row fields, in
  ``verdict_readout_site_fixtures.FIELDS``); ``SiteKey(kind, model, variant)`` and
  ``SiteFile(rows, decode_manifest_sha256, fingerprint)`` namedtuples; ``SITES_FILE = "sites.json"``.
* Expected files: every per-model kind x every model (base, h448, control, labels_sukun) with
  variant ``""``, plus labels_sukun's ``takes``, ``panel``, ``sukun_slots`` and ``tau_s_words`` at
  the variants ``tau_s=0.1`` and ``tau_s=0.9`` (the registered reported decodes). ``tau_s_words``
  is the per-word strict, flag-on confirm.1 gating grade at the reported tau_s (what H1 needs;
  the PR 2 grade format stays locked) and exists only as those two variant files. Nothing else.
* ``write_sites(run_dir, *, header, files)`` writes ``sites.json`` (the header, then every file's
  kind, model, variant, path, ``sha256``, ``decode_manifest_sha256`` and ``fingerprint``) and the
  files: deterministic bytes (rows sorted by identity, sorted keys, no gzip timestamp), strict
  JSON. ``read_sites(run_dir, record, record_sha256)`` returns a ``Sites`` with
  ``rows(SiteKey)`` (sorted like the writer) and ``decode_manifest_sha256(SiteKey)``.
* The row identity (what must not repeat, and the sort key): ``look_words`` (key, word), ``takes``
  (site_id, intent), ``panel`` site_id, ``sukun_slots`` (key, word), ``x2`` (key, word),
  ``ship_a`` site_id, ``plants`` (pair_id, role), ``tau_s_words`` (key, word).
* ``ValueError`` on every binding failure, naming what failed: the header's schema, its
  ``freeze_record_sha256``, a model ``identity`` that is not the freeze's (base revision, h448
  sha, the arms' EMA keepers), a file's ``sha256``, a missing file, a file the run does not hold
  (``not a site file``), row ``fields`` that are not exactly ``FIELDS``, a ``duplicate`` row, a
  non-finite ``margin``, a ``decode_manifest_sha256`` of a base or h448 file that is not the frozen
  decode manifest's SHA-256 (``takes``: ``deliberate_decodes_base`` / ``_h448``; ``look_words``:
  ``dial_manifest_base_look`` / ``dial_manifest_h448_look``), and a ``fingerprint`` that is not the
  freeze's for the kind's decode (``takes`` -> ``decode.deliberate_takes``; ``look_words``,
  ``panel``, ``sukun_slots``, ``x2``, ``tau_s_words`` -> ``decode.fresh_look``) plus, for labels_sukun, ``tau_s`` (the
  record's value, or the variant's) and ``reported_tau_s`` (the record's list). ``ship_a`` and
  ``plants`` fingerprints must be objects; the readout does not bind them to the record.
"""

from __future__ import annotations

import json

import pytest

from training import verdict_readout_site_fixtures as sfx
from training import verdict_sites


def test_the_format_names_its_schema_kinds_and_fields():
    assert verdict_sites.SCHEMA == "clean-tlog-verdict-sites/1"
    assert tuple(verdict_sites.KINDS) == sfx.ALL_KINDS
    assert {kind: tuple(fields) for kind, fields in verdict_sites.FIELDS.items()} == sfx.FIELDS
    assert verdict_sites.SITES_FILE == "sites.json"


def test_a_written_run_reads_back_row_for_row_in_the_writers_order(tmp_path):
    run_dir, rec, sha, data = sfx.written(tmp_path)
    sites = verdict_sites.read_sites(run_dir, rec, sha)
    sort_key = {"look_words": ("key", "word"), "takes": ("site_id", "intent"),
                "panel": ("site_id",), "sukun_slots": ("key", "word"), "x2": ("key", "word"),
                "ship_a": ("site_id",), "plants": ("pair_id", "role"),
                "tau_s_words": ("key", "word")}
    for (kind, model, variant), entry in data.files.items():
        key = verdict_sites.SiteKey(kind, model, variant)
        expected = sorted(entry["rows"], key=lambda row: tuple(row[f] for f in sort_key[kind]))
        assert sites.rows(key) == expected
        assert len(sites.rows(key)) == len(entry["rows"])


def test_the_files_written_are_exactly_the_registered_ones(tmp_path):
    run_dir, rec, sha, data = sfx.written(tmp_path)
    manifest = json.loads((run_dir / "sites.json").read_text(encoding="utf-8"))
    listed = {(f["kind"], f["model"], f["variant"]) for f in manifest["files"]}
    expected = {(kind, model, "") for kind in sfx.KINDS for model in sfx.MODELS}
    expected |= {(kind, "labels_sukun", variant)
                 for kind in sfx.VARIANT_KINDS for variant in sfx.VARIANTS}
    assert listed == expected == set(data.files)
    assert manifest["freeze_record_sha256"] == sha


def test_writing_is_deterministic_and_independent_of_row_order(tmp_path):
    def shuffle(files):
        for entry in files.values():
            entry.rows.reverse()

    first, *_ = sfx.written(tmp_path / "a")
    second, *_ = sfx.written(tmp_path / "b", files_edit=shuffle)
    names = sorted(path.relative_to(first).as_posix() for path in first.rglob("*") if path.is_file())
    assert names == sorted(path.relative_to(second).as_posix()
                           for path in second.rglob("*") if path.is_file())
    assert len(names) == 1 + len(sfx.KINDS) * len(sfx.MODELS) + len(sfx.VARIANT_KINDS) * 2
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def refuse(tmp_path, match, *, files_edit=None, header_edit=None):
    """Writing then reading refuses with ``match`` (the writer may refuse early)."""
    with pytest.raises(ValueError, match=match):
        run_dir, rec, sha, _ = sfx.written(tmp_path, files_edit=files_edit,
                                           header_edit=header_edit)
        verdict_sites.read_sites(run_dir, rec, sha)


def test_a_header_that_is_not_this_schema_is_refused(tmp_path):
    refuse(tmp_path, "schema", header_edit=lambda head: head.update(schema="other/1"))


def test_a_header_bound_to_another_freeze_is_refused(tmp_path):
    refuse(tmp_path, "freeze_record_sha256",
           header_edit=lambda head: head.update(freeze_record_sha256="00" * 32))


@pytest.mark.parametrize("model", ["base", "h448", "control", "labels_sukun"])
def test_a_model_identity_that_is_not_the_freezes_is_refused(tmp_path, model):
    def wrong(head):
        head["models"][model]["identity"] = {"sha256": "11" * 32, "revision": "x",
                                              "weights": "live", "arm": model}

    refuse(tmp_path, "identity", header_edit=wrong)


def test_a_tampered_file_is_refused_by_its_digest(tmp_path):
    run_dir, rec, sha, _ = sfx.written(tmp_path)
    target = next((run_dir / "site_files").iterdir())
    target.write_bytes(target.read_bytes() + b"x")
    with pytest.raises(ValueError, match="sha256"):
        verdict_sites.read_sites(run_dir, rec, sha)


def test_a_missing_file_is_refused(tmp_path):
    refuse(tmp_path, "missing",
           files_edit=lambda files: files.pop(verdict_sites.SiteKey("x2", "control", "")))


@pytest.mark.parametrize("key", [("takes", "base", "tau_s=0.1"), ("x2", "base", "tau_s=0.9"),
                                 ("panel", "control", "tau_s=0.1"), ("tau_s_words", "base", ""),
                                 ("tau_s_words", "labels_sukun", ""),
                                 ("tau_s_words", "control", "tau_s=0.1")])
def test_a_file_the_run_does_not_hold_is_refused(tmp_path, key):
    def extra(files):
        donor = ("tau_s=0.1" if key[0] == "tau_s_words" else "")
        files[verdict_sites.SiteKey(*key)] = files[verdict_sites.SiteKey(key[0], "labels_sukun", donor)]

    refuse(tmp_path, "not a site file", files_edit=extra)


def test_rows_must_have_exactly_the_fields(tmp_path):
    key = verdict_sites.SiteKey("panel", "h448", "")
    refuse(tmp_path, "fields", files_edit=lambda files: files[key].rows[0].update(extra=1))
    refuse(tmp_path / "b", "fields", files_edit=lambda files: files[key].rows[0].pop("committed"))


@pytest.mark.parametrize("kind,identity", [
    ("takes", ("site_id", "intent")), ("panel", ("site_id",)), ("x2", ("key", "word")),
    ("plants", ("pair_id", "role")), ("ship_a", ("site_id",)),
    ("look_words", ("key", "word")), ("sukun_slots", ("key", "word"))])
def test_a_repeated_row_identity_is_refused(tmp_path, kind, identity):
    key = verdict_sites.SiteKey(kind, "control", "")

    def repeat(files):
        files[key].rows.append(dict(files[key].rows[0]))

    refuse(tmp_path, "duplicate", files_edit=repeat)


@pytest.mark.parametrize("variant", sfx.VARIANTS)
def test_a_repeated_tau_s_word_is_refused(tmp_path, variant):
    key = verdict_sites.SiteKey("tau_s_words", "labels_sukun", variant)

    def repeat(files):
        files[key].rows.append(dict(files[key].rows[0]))

    refuse(tmp_path, "duplicate", files_edit=repeat)


def test_a_non_finite_margin_is_refused_when_writing_and_nothing_is_written_as_nan(tmp_path):
    key = verdict_sites.SiteKey("look_words", "h448", "")

    def nan(files):
        files[key].rows[0]["margin"] = float("nan")

    with pytest.raises(ValueError, match="margin"):
        sfx.written(tmp_path, files_edit=nan)


@pytest.mark.parametrize("kind,model", [("takes", "h448"), ("takes", "base"),
                                        ("look_words", "h448"), ("look_words", "base")])
def test_a_baseline_decode_manifest_that_is_not_the_frozen_one_is_refused(tmp_path, kind, model):
    key = verdict_sites.SiteKey(kind, model, "")

    def wrong(files):
        files[key] = files[key]._replace(decode_manifest_sha256="ee" * 32)

    refuse(tmp_path, "decode_manifest_sha256", files_edit=wrong)


@pytest.mark.parametrize("kind", ["takes", "look_words", "panel", "sukun_slots", "x2"])
def test_a_fingerprint_that_is_not_the_freezes_decode_is_refused(tmp_path, kind):
    key = verdict_sites.SiteKey(kind, "control", "")

    def wrong(files):
        files[key] = files[key]._replace(fingerprint={**files[key].fingerprint, "batch_size": 99})

    refuse(tmp_path, "fingerprint", files_edit=wrong)


def test_labels_sukun_files_carry_the_tau_s_of_their_variant(tmp_path):
    key = verdict_sites.SiteKey("takes", "labels_sukun", "tau_s=0.1")

    def wrong(files):
        files[key] = files[key]._replace(fingerprint={**files[key].fingerprint, "tau_s": 0.5})

    refuse(tmp_path, "tau_s", files_edit=wrong)
    key = verdict_sites.SiteKey("panel", "labels_sukun", "")

    def stray(files):
        files[key] = files[key]._replace(fingerprint={**files[key].fingerprint, "tau_s": 0.1})

    refuse(tmp_path / "b", "tau_s", files_edit=stray)
    key = verdict_sites.SiteKey("tau_s_words", "labels_sukun", "tau_s=0.9")

    def other_variant(files):
        files[key] = files[key]._replace(fingerprint={**files[key].fingerprint, "tau_s": 0.1})

    refuse(tmp_path / "c", "tau_s", files_edit=other_variant)


def test_only_labels_sukun_may_carry_tau_s(tmp_path):
    key = verdict_sites.SiteKey("takes", "control", "")

    def stray(files):
        files[key] = files[key]._replace(fingerprint={**files[key].fingerprint, "tau_s": 0.5})

    refuse(tmp_path, "tau_s", files_edit=stray)


def test_decode_manifest_digests_are_reported_back_per_file(tmp_path):
    run_dir, rec, sha, data = sfx.written(tmp_path)
    sites = verdict_sites.read_sites(run_dir, rec, sha)
    key = verdict_sites.SiteKey("x2", "labels_sukun", "")
    assert sites.decode_manifest_sha256(key) == data.files[("x2", "labels_sukun", "")][
        "decode_manifest_sha256"]
    h448 = verdict_sites.SiteKey("takes", "h448", "")
    assert sites.decode_manifest_sha256(h448) == rec["inputs"]["deliberate_decodes_h448"]["sha256"]
