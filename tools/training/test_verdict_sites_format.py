"""The site-file format: one module writes, reads and validates it (#348, PR 3a), written before
the code. Re-locked 2026-12-26 for architect r30 as amended by principal r16 and Sol's findings
R1.5 and R1.6 (``.orch/tasks/verdict-readout-3/reviewer-r1-findings.md``).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``training.verdict_sites``; #410 will build its writer from this module)
-----------------------------------------------------------------------------------------------
Site rows are the per-site facts the grade files (``verdict_grades``, whose set and key lists
stay as PR 2 locked them) do not hold. A run directory holds ``run.json`` (grades) and, optionally,
``sites.json`` with one gzipped JSONL file per site file under ``site_files/``.

* ``SCHEMA = "clean-tlog-verdict-sites/1"``; ``KINDS`` = look_words, takes, panel, ship_a, plants,
  flag_tashkeel, tau_s_words (``sukun_slots`` and ``x2`` are REMOVED: the readout computes both from
  the committed confirm.1 decode manifests) and ``FIELDS[kind]`` (exact row fields, in
  ``verdict_readout_site_fixtures.FIELDS``); ``SiteKey(kind, model, variant)`` and
  ``SiteFile(rows, decode_manifest, fingerprint)`` namedtuples; ``SITES_FILE = "sites.json"``.
* Expected files: ``look_words``, ``takes``, ``panel``, ``ship_a``, ``plants`` for every model (base,
  h448, control, labels_sukun) with variant ``""``; ``flag_tashkeel`` for h448, control and
  labels_sukun only (no variant); labels_sukun's ``takes``, ``panel`` and ``tau_s_words`` at the
  variants ``tau_s=0.1`` and ``tau_s=0.9``. ``tau_s_words`` exists only as those two variant files.
  Nothing else.
* The header also names the four models' confirm.1 decode manifests (``confirm_1_manifests`` =
  ``{model: {path, sha256}}``) and the committed frame list (``frame_list`` = ``{path, sha256}``);
  ``training.verdict_readout`` hashes those files (``test_verdict_site_manifests.py``).
* ``write_sites(run_dir, *, header, files)`` writes ``sites.json`` (the header, then every file's
  kind, model, variant, path, ``sha256``, ``decode_manifest`` = ``{path, sha256}`` and
  ``fingerprint``) and the files: deterministic bytes, strict JSON. ``read_sites(run_dir, record,
  record_sha256)`` returns a ``Sites`` with ``rows(SiteKey)`` and ``decode_manifest(SiteKey)`` (the
  ``{path, sha256}`` dict). It checks the shape only; the readout opens and hashes the manifest.
* The row identity (what must not repeat, and the sort key): ``look_words`` (key, word), ``takes``
  (site_id, intent), ``panel`` site_id, ``ship_a`` site_id, ``plants`` (pair_id, role),
  ``flag_tashkeel`` (key, word), ``tau_s_words`` (key, word).
* ``ValueError`` on every binding failure, naming what failed: the header's schema and
  ``freeze_record_sha256``, a model ``identity`` that is not the freeze's, a file's ``sha256``, a
  missing or extra file, row ``fields`` that are not exactly ``FIELDS``, a ``duplicate`` row, a
  non-finite ``margin``, and (R1.5) EVERY file's ``decode_manifest`` that is not ``{path,
  sha256}`` with a repo-relative path and 64 lowercase hex digits, a base or h448 manifest of
  ``look_words``, ``panel`` or ``takes`` that is not the frozen input's, and a ``fingerprint``
  that is not the freeze's for the kind's decode (``takes`` and ``plants`` ->
  ``decode.deliberate_takes``; ``look_words``, ``panel``, ``flag_tashkeel``, ``tau_s_words`` ->
  ``decode.fresh_look``; an empty ``{}`` is a mismatch, never a pass) plus, for labels_sukun,
  ``tau_s`` and ``reported_tau_s``. ``ship_a`` must carry Ship A's own engine,
  ``SHIP_A_ENGINE`` (``verdict_readout_site_fixtures.SHIP_A_ENGINE``), whatever the freeze's
  decodes say.
* R1.6, types: row fields are checked by type in the writer AND the reader (``FIELD_TYPES``): real
  booleans (``"false"`` is not one), integers that are not booleans, strings, lists and the marks
  from their fixed vocabularies, so no value is coerced by ``bool(...)``.
"""

from __future__ import annotations

import gzip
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
                "panel": ("site_id",), "ship_a": ("site_id",), "plants": ("pair_id", "role"),
                "flag_tashkeel": ("key", "word"), "tau_s_words": ("key", "word")}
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
    expected |= {("flag_tashkeel", model, "") for model in sfx.FLAG_TASHKEEL_MODELS}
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
    assert len(names) == (1 + len(sfx.KINDS) * len(sfx.MODELS) + len(sfx.FLAG_TASHKEEL_MODELS)
                          + len(sfx.VARIANT_KINDS) * 2)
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
           files_edit=lambda files: files.pop(verdict_sites.SiteKey("plants", "control", "")))


@pytest.mark.parametrize("key", [("takes", "base", "tau_s=0.1"), ("plants", "base", "tau_s=0.9"),
                                 ("panel", "control", "tau_s=0.1"), ("tau_s_words", "base", ""),
                                 ("flag_tashkeel", "base", ""),
                                 ("flag_tashkeel", "labels_sukun", "tau_s=0.1"),
                                 ("tau_s_words", "labels_sukun", ""),
                                 ("tau_s_words", "control", "tau_s=0.1")])
def test_a_file_the_run_does_not_hold_is_refused(tmp_path, key):
    def extra(files):
        donor = ("tau_s=0.1" if key[0] == "tau_s_words" else "")
        model = "h448" if key[0] == "flag_tashkeel" else "labels_sukun"
        files[verdict_sites.SiteKey(*key)] = files[verdict_sites.SiteKey(key[0], model, donor)]

    refuse(tmp_path, "not a site file", files_edit=extra)


@pytest.mark.parametrize("kind", ["sukun_slots", "x2"])
def test_the_removed_kinds_are_not_site_files_any_more(tmp_path, kind):
    """The readout computes the slots and X2 itself, from the confirm.1 decode manifests."""
    def stray(files):
        files[verdict_sites.SiteKey(kind, "base", "")] = files[
            verdict_sites.SiteKey("plants", "base", "")]

    refuse(tmp_path, "unknown kind|not a site file", files_edit=stray)
    assert kind not in verdict_sites.KINDS and kind not in verdict_sites.FIELDS


def test_rows_must_have_exactly_the_fields(tmp_path):
    key = verdict_sites.SiteKey("panel", "h448", "")
    refuse(tmp_path, "fields", files_edit=lambda files: files[key].rows[0].update(extra=1))
    refuse(tmp_path / "b", "fields", files_edit=lambda files: files[key].rows[0].pop("committed"))


@pytest.mark.parametrize("kind,identity", [
    ("takes", ("site_id", "intent")), ("panel", ("site_id",)),
    ("plants", ("pair_id", "role")), ("ship_a", ("site_id",)),
    ("look_words", ("key", "word"))])
def test_a_repeated_row_identity_is_refused(tmp_path, kind, identity):
    key = verdict_sites.SiteKey(kind, "control", "")

    def repeat(files):
        files[key].rows.append(dict(files[key].rows[0]))

    refuse(tmp_path, "duplicate", files_edit=repeat)


def test_a_repeated_flag_tashkeel_word_is_refused(tmp_path):
    key = verdict_sites.SiteKey("flag_tashkeel", "control", "")

    def repeat(files):
        row = {"key": "k", "word": 1, "tashkeel_errors": [["fatha", "damma", 0]]}
        files[key].rows.extend([row, dict(row)])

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


@pytest.mark.parametrize("kind,model", [(kind, model) for kind in ("takes", "look_words", "panel")
                                        for model in ("base", "h448")])
def test_a_baseline_decode_manifest_that_is_not_the_frozen_one_is_refused(tmp_path, kind, model):
    key = verdict_sites.SiteKey(kind, model, "")

    def wrong(files):
        entry = files[key]
        files[key] = entry._replace(decode_manifest={**entry.decode_manifest, "sha256": "ee" * 32})

    refuse(tmp_path, "decode_manifest", files_edit=wrong)


@pytest.mark.parametrize("bad", [None, {}, "ab" * 32, {"path": "tools/x.json"},
                                 {"sha256": "ab" * 32}, {"path": "tools/x.json", "sha256": None},
                                 {"path": "tools/x.json", "sha256": "AB" * 32},
                                 {"path": "tools/x.json", "sha256": "ab" * 31},
                                 {"path": "/tmp/x.json", "sha256": "ab" * 32},
                                 {"path": "../x.json", "sha256": "ab" * 32},
                                 {"path": "", "sha256": "ab" * 32},
                                 {"path": "tools/x.json", "sha256": "ab" * 32, "extra": 1}])
@pytest.mark.parametrize("kind,model,variant", [
    ("plants", "control", ""), ("ship_a", "control", ""), ("flag_tashkeel", "control", ""),
    ("tau_s_words", "labels_sukun", "tau_s=0.1"), ("panel", "labels_sukun", "tau_s=0.9")])
def test_every_file_must_name_its_decode_manifest_as_path_and_digest(
        tmp_path, kind, model, variant, bad):
    """R1.5: the old reader took ``entry.get(...)``, so a null digest passed on most files."""
    key = verdict_sites.SiteKey(kind, model, variant)

    def wrong(files):
        files[key] = files[key]._replace(decode_manifest=bad)

    refuse(tmp_path, "decode_manifest", files_edit=wrong)


@pytest.mark.parametrize("kind", ["takes", "look_words", "panel", "plants", "flag_tashkeel",
                                  "ship_a"])
def test_an_empty_fingerprint_is_a_mismatch_for_every_kind(tmp_path, kind):
    key = verdict_sites.SiteKey(kind, "control", "")

    def empty(files):
        files[key] = files[key]._replace(fingerprint={})

    refuse(tmp_path, "fingerprint", files_edit=empty)


@pytest.mark.parametrize("kind", ["takes", "look_words", "panel", "plants", "flag_tashkeel"])
def test_a_fingerprint_that_is_not_the_freezes_decode_is_refused(tmp_path, kind):
    key = verdict_sites.SiteKey(kind, "control", "")

    def wrong(files):
        files[key] = files[key]._replace(fingerprint={**files[key].fingerprint, "batch_size": 99})

    refuse(tmp_path, "fingerprint", files_edit=wrong)


@pytest.mark.parametrize("model", sfx.MODELS)
def test_ship_a_must_carry_its_own_engine_not_the_apps_checks_decode(tmp_path, model):
    """R1.5: Ship A is decoded by ``confirmed-stream-v2-flush`` at batch 16, not by the freeze's
    app-checks fingerprint; an ordinary fingerprint on a Ship A file is a mismatch."""
    key = verdict_sites.SiteKey("ship_a", model, "")
    run_dir, rec, sha, data = sfx.written(tmp_path / "ok")
    assert verdict_sites.read_sites(run_dir, rec, sha)  # its own engine passes

    def ordinary(files):
        files[key] = files[key]._replace(fingerprint=dict(sfx.fingerprint(rec, "takes", model, "")))

    refuse(tmp_path / "bad", "fingerprint", files_edit=ordinary)

    def other(files):
        files[key] = files[key]._replace(
            fingerprint={**sfx.SHIP_A_ENGINE, "mode": "muraja-app-checks-v2"})

    refuse(tmp_path / "other", "fingerprint", files_edit=other)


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


def test_decode_manifests_are_reported_back_per_file(tmp_path):
    run_dir, rec, sha, data = sfx.written(tmp_path)
    sites = verdict_sites.read_sites(run_dir, rec, sha)
    key = verdict_sites.SiteKey("plants", "labels_sukun", "")
    assert sites.decode_manifest(key)["path"] == sfx.manifest_path(rec, "plants", "labels_sukun")
    h448 = verdict_sites.SiteKey("takes", "h448", "")
    assert sites.decode_manifest(h448) == {
        "path": rec["inputs"]["deliberate_decodes_h448"]["path"],
        "sha256": rec["inputs"]["deliberate_decodes_h448"]["sha256"]}


# --- R1.6: field types, in the writer and in the reader ---------------------------------------

BAD_VALUES = [
    ("look_words", "control", "graded", "false"), ("look_words", "control", "graded", 1),
    ("look_words", "control", "flagged", None), ("look_words", "control", "gating", "true"),
    ("look_words", "control", "word", True), ("look_words", "control", "word", 1.5),
    ("look_words", "control", "word", "3"), ("look_words", "control", "surah", True),
    ("look_words", "control", "causes", "tashkeel"), ("look_words", "control", "causes", [3]),
    ("look_words", "control", "key", 7), ("look_words", "control", "margin", "1.0"),
    ("takes", "control", "graded", "false"), ("takes", "control", "intent", "maybe"),
    ("takes", "control", "stratum", "everywhere"), ("takes", "control", "committed", "kasraa"),
    ("takes", "control", "prescribed", "ط"), ("takes", "control", "followed_text", "yes"),
    ("takes", "control", "carrier_aligned", 0), ("takes", "control", "harness_blind", "no"),
    ("panel", "control", "committed", 3), ("panel", "control", "prescribed", "dhamma"),
    ("panel", "control", "harness_dropped", "false"), ("panel", "control", "site_id", None),
    ("ship_a", "control", "committed", "kasraa"), ("ship_a", "control", "carrier_aligned", "yes"),
    ("ship_a", "control", "clip_sha256", None),
    ("plants", "control", "role", "plantt"), ("plants", "control", "graded", "true"),
    ("plants", "control", "pair_id", 4), ("tau_s_words", "labels_sukun", "flagged", "false"),
    ("tau_s_words", "labels_sukun", "word", False)]


def bad_run(tmp_path, kind, model, field, value):
    variant = "tau_s=0.1" if kind == "tau_s_words" else ""
    key = verdict_sites.SiteKey(kind, model, variant)
    return key, lambda files: files[key].rows[0].__setitem__(field, value)


@pytest.mark.parametrize("kind,model,field,value", BAD_VALUES)
def test_the_writer_refuses_a_value_of_the_wrong_type_instead_of_coercing_it(
        tmp_path, kind, model, field, value):
    _, edit = bad_run(tmp_path, kind, model, field, value)
    with pytest.raises(ValueError, match=field):
        sfx.written(tmp_path, files_edit=edit)


def forge(run_dir, key, edit):
    """Rewrite one committed site file with an edited first row and re-seal its digest."""
    import hashlib

    manifest = json.loads((run_dir / "sites.json").read_text(encoding="utf-8"))
    entry = next(f for f in manifest["files"]
                 if (f["kind"], f["model"], f["variant"]) == tuple(key))
    target = run_dir / entry["path"]
    rows = [json.loads(line) for line in gzip.decompress(target.read_bytes()).decode().splitlines()]
    edit(rows[0])
    payload = gzip.compress("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                                    for r in rows).encode("utf-8"), mtime=0)
    target.write_bytes(payload)
    entry["sha256"] = hashlib.sha256(payload).hexdigest()
    (run_dir / "sites.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")


@pytest.mark.parametrize("kind,model,field,value", BAD_VALUES)
def test_the_reader_refuses_a_value_of_the_wrong_type_in_a_sealed_file(
        tmp_path, kind, model, field, value):
    run_dir, rec, sha, _ = sfx.written(tmp_path)
    key, _ = bad_run(tmp_path, kind, model, field, value)
    forge(run_dir, key, lambda row: row.__setitem__(field, value))
    with pytest.raises(ValueError, match=field):
        verdict_sites.read_sites(run_dir, rec, sha)


# --- flag_tashkeel rows (r30 §6) --------------------------------------------------------------

GOOD_ERRORS = [[["fatha", "damma", 0]], [["fatha", None, 2], ["sukun", "kasra", 3]],
               [[None, "sukun", 1]], [["ً", "ٌ", 4]]]


@pytest.mark.parametrize("errors", GOOD_ERRORS)
def test_a_flag_tashkeel_row_reads_back_with_its_error_triples(tmp_path, errors):
    key = verdict_sites.SiteKey("flag_tashkeel", "labels_sukun", "")

    def add(files):
        files[key].rows.append({"key": "fresh_confirm_1:1:0", "word": 2,
                                "tashkeel_errors": errors})

    run_dir, rec, sha, _ = sfx.written(tmp_path, files_edit=add)
    assert verdict_sites.read_sites(run_dir, rec, sha).rows(key) == [
        {"key": "fresh_confirm_1:1:0", "word": 2, "tashkeel_errors": errors}]


@pytest.mark.parametrize("errors", [
    "fatha", [["fatha", "damma"]], [["fatha", "damma", 0, 1]], [["fatha", "damma", True]],
    [["fatha", "damma", "0"]], [["fatha", "damma", 1.0]], [[3, "damma", 0]],
    [["fatha", ["damma"], 0]], [("fatha", "damma", 0), 5], None])
def test_a_flag_tashkeel_error_that_is_not_expected_heard_group_is_refused(tmp_path, errors):
    key = verdict_sites.SiteKey("flag_tashkeel", "control", "")

    def add(files):
        files[key].rows.append({"key": "fresh_confirm_1:1:0", "word": 2,
                                "tashkeel_errors": errors})

    with pytest.raises(ValueError, match="tashkeel_errors"):
        sfx.written(tmp_path, files_edit=add)


HEADER_EDITS = {
    "a_missing_manifest": ("confirm_1_manifests", lambda head: head["confirm_1_manifests"].pop(
        "control")),
    "no_frame_list": ("frame_list", lambda head: head.pop("frame_list")),
    "a_bad_digest": ("confirm_1_manifests", lambda head: head["confirm_1_manifests"]["base"].update(
        sha256="zz")),
    "an_absolute_path": ("frame_list", lambda head: head["frame_list"].update(
        path="/etc/frame.jsonl")),
}


@pytest.mark.parametrize("case", sorted(HEADER_EDITS))
def test_the_header_names_the_four_confirm_1_manifests_and_the_frame_list(tmp_path, case):
    name, edit = HEADER_EDITS[case]
    refuse(tmp_path, name, header_edit=edit)
