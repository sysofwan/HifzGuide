"""The seen-ayat derivation for S3 (#409, round 3).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (brief Decisions; prereg §5.3 row S3; architect r26 §1; principal r12 §2)

``training.seen_ayat`` (new module) derives the committed ``seen_ayat.json`` from the #342 label
shards:

* ``seen_ayat.derive(label_dir, *, expected_manifest_sha256) -> dict`` returns
  ``{"label_set_manifest_sha256": <the manifest's digest>, "ayat": ["<surah>:<ayah>", ...]}``,
  the shape ``freeze_calc.read_seen_ayat`` reads. ``label_dir`` holds ``labels.manifest.json`` and
  the shards it names (``tlog_labels.read_label_set`` layout). The ayat are sorted numerically by
  (surah, ayah), so the same set always gives the same list.
* An ayah is **seen** when a *labelled* record (``span.assigned_label == "<surah>:<ayah>"``) has at
  least one site whose case is ``mid_word``, ``waqf_final`` or ``wasl_final`` and whose outcome is
  ``labelled`` (principal r12 §2: 143,534 such sites in the real set). ``geminate`` and ``sub``
  sites, other outcomes, and skipped records never make an ayah seen.
* It raises ``ValueError`` (never returns a list) when the manifest's SHA-256 is not
  ``expected_manifest_sha256``; when any shard no longer matches the manifest's digest, before that
  shard's records are used; and when its own count of labelled sukun sites differs from the
  manifest's ``statistics.sites`` (``freeze_calc.labelled_sukun_sites``).
* ``seen_ayat.main(argv)``: ``--label-dir DIR --out FILE [--expected-manifest-sha256 HEX]``. The
  digest defaults to the signed ``inputs.label_set_manifest.sha256``; ``--out`` is written only
  after a successful derivation, as UTF-8 JSON with a trailing newline, byte-identical on a rerun.
  A refusal raises ``ValueError`` or ``SystemExit`` and leaves ``--out`` unwritten.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from training import freeze_calc, freeze_record, seen_ayat
from training import tlog_labels as tl
from training.test_tlog_label_set import BASE, COMMIT, INPUTS, PARAMETERS

SHARD_ONE = "labels/clean/clean-00001-of-00411.jsonl.gz"
SHARD_TWO = "labels/unclean/unclean-00002-of-00411.jsonl.gz"


def _record(row, assigned, words, *, shard="clean-00001-of-00411", split="clean"):
    body = {"status": "labelled", "skip_reason": None, "frames": 300, "words": words,
            "terms": {"sub": [], "sukun": [], "blank": []}}
    span = {"assigned_label": assigned, "word_from": 1, "word_to": len(words)}
    return tl.make_record({"split": split, "shard_file": shard, "row": row}, "ab" * 32, body,
                          reference="بَنُ", offsets=[0, 2, 4], pauses=[], span=span,
                          samples=300 * 640)


def _word(*sites, rule="agree", flipped=False):
    return {"rule": rule, "margin": 0.0, "flipped": flipped, "ops": [],
            "sites": [list(site) for site in sites]}


def _skipped(row, shard="clean-00001-of-00411", split="clean"):
    return tl.skipped_record({"split": split, "shard_file": shard, "row": row}, "cd" * 32,
                             frames=40, samples=40 * 640, reason="too_few_frames")


def _shard_one():
    return [
        _record(0, "10:1", [_word((2, "mid_word", "labelled"))]),
        _record(1, "2:10", [_word((2, "wasl_final", "labelled")), _word()]),
        _record(2, "2:9", [_word((3, "waqf_final", "labelled"), (5, "geminate", "geminate"))]),
        _record(3, "2:9", [_word((2, "mid_word", "labelled"))]),          # a second site
        _record(4, "3:1", [_word((2, "geminate", "geminate"), (4, "sub", "labelled"))]),
        _record(5, "3:2", [_word((2, "mid_word", "flipped"), (3, "waqf_final", "word_not_agree"),
                                 (4, "wasl_final", "no_blank_frame"))]),
        _record(6, "3:3", [_word(rule="unsure", flipped=True)]),            # no sites at all
        _skipped(7),
    ]


def _shard_two():
    return [
        _record(0, "1:1", [_word((2, "wasl_final", "labelled"))],
                shard="unclean-00002-of-00411", split="unclean"),
        _record(1, "2:10", [_word((2, "mid_word", "labelled"))],
                shard="unclean-00002-of-00411", split="unclean"),
        _skipped(2, shard="unclean-00002-of-00411", split="unclean"),
    ]


#: Seen: 10:1, 2:10, 2:9 and 1:1. Not seen: 3:1 (geminate, sub), 3:2 (outcomes), 3:3 (no sites).
SEEN = ["1:1", "2:9", "2:10", "10:1"]
#: mid_word (10:1, 2:9, 2:10) + waqf_final (2:9) + wasl_final (2:10, 1:1).
LABELLED_SUKUN_SITES = 6


@pytest.fixture
def label_dir(tmp_path) -> Path:
    root = tmp_path / "labels"
    tl.write_label_set(root, {SHARD_ONE: _shard_one(), SHARD_TWO: _shard_two()},
                       parents=[BASE], parameters=PARAMETERS, inputs=INPUTS, code_commit=COMMIT)
    return root


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def manifest_digest(label_dir) -> str:
    return _digest(label_dir / tl.MANIFEST_NAME)


def _signed_manifest_digest() -> str:
    return next(value for path, value, _ in freeze_record.SIGNED_CONSTANTS
                if path == "inputs.label_set_manifest.sha256")


# --- what makes an ayah seen -------------------------------------------------------------------------


def test_an_ayah_is_seen_when_it_has_a_labelled_mid_word_waqf_final_or_wasl_final_site(
        label_dir, manifest_digest):
    payload = seen_ayat.derive(label_dir, expected_manifest_sha256=manifest_digest)

    assert payload["ayat"] == SEEN


def test_the_list_is_bound_to_the_manifest_digest(
        label_dir, manifest_digest):
    payload = seen_ayat.derive(label_dir, expected_manifest_sha256=manifest_digest)

    assert payload["label_set_manifest_sha256"] == manifest_digest


def test_the_fixture_has_the_site_count_the_expected_ayat_assume(label_dir):
    statistics = json.loads((label_dir / tl.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert freeze_calc.labelled_sukun_sites(statistics["statistics"]) == LABELLED_SUKUN_SITES


def test_the_ayat_are_ordered_by_surah_then_ayah_as_numbers(label_dir, manifest_digest):
    ayat = seen_ayat.derive(label_dir, expected_manifest_sha256=manifest_digest)["ayat"]

    # as text "10:1" < "2:10" < "2:9"; as numbers it is (1,1) (2,9) (2,10) (10,1)
    assert ayat == sorted(ayat, key=lambda item: tuple(map(int, item.split(":"))))
    assert ayat[-1] == "10:1"


def test_a_skipped_record_never_makes_an_ayah_seen(label_dir, manifest_digest):
    ayat = seen_ayat.derive(label_dir, expected_manifest_sha256=manifest_digest)["ayat"]

    assert {"3:1", "3:2", "3:3"}.isdisjoint(ayat)


# --- the refusals ------------------------------------------------------------------------------------


def test_a_manifest_that_is_not_the_expected_one_is_refused(label_dir):
    with pytest.raises(ValueError):
        seen_ayat.derive(label_dir, expected_manifest_sha256="0" * 64)


def test_a_shard_whose_bytes_changed_is_refused_even_when_it_still_parses(
        label_dir, manifest_digest):
    shard = label_dir / SHARD_TWO
    tl.write_label_shard(
        [_record(0, "50:1", [_word((2, "mid_word", "labelled"))],
                 shard="unclean-00002-of-00411", split="unclean")], shard)
    assert tl.sha256_file(shard) != next(
        entry["sha256"] for entry in
        json.loads((label_dir / tl.MANIFEST_NAME).read_text(encoding="utf-8"))["shards"]
        if entry["path"] == SHARD_TWO)

    with pytest.raises(ValueError):
        seen_ayat.derive(label_dir, expected_manifest_sha256=manifest_digest)


def test_a_shard_with_trailing_bytes_is_refused(label_dir, manifest_digest):
    shard = label_dir / SHARD_ONE
    shard.write_bytes(shard.read_bytes() + b"x")

    with pytest.raises(ValueError):
        seen_ayat.derive(label_dir, expected_manifest_sha256=manifest_digest)


def test_a_count_of_labelled_sukun_sites_that_the_manifest_does_not_state_is_refused(
        label_dir):
    manifest = label_dir / tl.MANIFEST_NAME
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record["statistics"]["sites"]["mid_word"]["labelled"] += 1
    manifest.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        seen_ayat.derive(label_dir, expected_manifest_sha256=_digest(manifest))


# --- the command -------------------------------------------------------------------------------------


def _run(label_dir, out, digest=None):
    argv = ["--label-dir", str(label_dir), "--out", str(out)]
    if digest is not None:
        argv += ["--expected-manifest-sha256", digest]
    return seen_ayat.main(argv)


def test_the_command_writes_a_list_that_the_freeze_reader_loads(
        label_dir, manifest_digest, tmp_path):
    out = tmp_path / "seen_ayat.json"

    _run(label_dir, out, manifest_digest)

    seen = freeze_calc.read_seen_ayat(out, label_set_manifest_sha256=manifest_digest)
    assert seen == frozenset({(1, 1), (2, 9), (2, 10), (10, 1)})
    assert out.read_bytes().endswith(b"\n")


def test_a_rerun_writes_identical_bytes(label_dir, manifest_digest, tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.json"

    _run(label_dir, first, manifest_digest)
    _run(label_dir, second, manifest_digest)

    assert first.read_bytes() == second.read_bytes()


def test_without_an_override_the_command_demands_the_signed_manifest(label_dir, tmp_path):
    out = tmp_path / "seen_ayat.json"
    assert _digest(label_dir / tl.MANIFEST_NAME) != _signed_manifest_digest()

    with pytest.raises((ValueError, SystemExit)):
        _run(label_dir, out)

    assert not out.exists()


def test_a_refused_derivation_writes_nothing(label_dir, manifest_digest, tmp_path):
    shard = label_dir / SHARD_ONE
    shard.write_bytes(shard.read_bytes() + b"x")
    out = tmp_path / "seen_ayat.json"

    with pytest.raises((ValueError, SystemExit)):
        _run(label_dir, out, manifest_digest)

    assert not out.exists()
