"""Selfcheck r3's findings S3.1 to S3.3 (#348, PR 3a), written before the code: ``brief.md``
"Selfcheck r3" and ``selfcheck-r3-findings.md``. Also the guard that keeps the synthetic world's
word offsets the freeze's.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* **S3.1: every frame row is bound to the frozen ``fresh_confirm_1_manifest``.** The frame the
  readout builds from ``frame_list`` and the four manifests must, for each item, name a key of
  the frozen manifest, with its ``(surah, ayah)`` (``assigned_label``), its gating (``stratum ==
  "gating"``) and ``start_word`` = the smallest word of its ``margins``. A mismatch is a
  ``ValueError`` naming ``frame``, even when the frame list and all four manifests agree with
  each other. The rule holds on the committed base fresh.look decode against the look slice's own
  frozen metadata (``fresh_look_manifest``): it does on all 4,779 items.
* **S3.2:** the frozen ``quran_db`` is digest-checked (``load_input``) before the database-backed
  rows read it: a ``ValueError`` naming ``quran_db`` for bytes that are not the record's.
* **S3.3:** a frozen base/h448 decode manifest a site file names is opened and hashed like every
  other one (r30 §4 rule 1): a tampered h448 look manifest is a ``ValueError`` naming
  ``decode_manifest`` or ``sha256``.
* **The world's word offsets are the freeze's.** ``verdict_readout_world.World.slots`` are
  ``freeze_calc.s3_slot_records`` on the references with ``freeze_calc.word_offsets`` (the
  phonetizer's own offsets, which the window reference carries, differ for the 15 items that
  have a wasl merge): slot ids and base-heard marks agree.
"""

from __future__ import annotations

import gzip
import json

import pytest

from training import clean_tlog_freeze
from training import confirm_decode
from training import decoding
from training import freeze_calc
from training import verdict_readout
from training import verdict_readout_real_inputs as real
from training import verdict_readout_site_fixtures as sfx
from training import verdict_readout_world as world_module

# --- the world follows the freeze's word offsets ----------------------------------------------


class NoWaqfSign:
    def printed(self, *_):
        return ""


def test_the_worlds_slots_are_the_freeze_loops_on_the_freeze_word_offsets():
    world = world_module.World()
    graded = world_module.graded_words()
    merged = {i["key"] for i in world.items
              if world_module.reference_of(i["key"])[1] != freeze_calc.word_offsets(
                  world_module.reference_of(i["key"])[0])}
    expected = []
    for item in world.items:
        if not item["gating"]:
            continue
        key = item["key"]
        reference, _ = world_module.reference_of(key)
        words = graded.get(key, set())
        expected += [(key, r["ref_index"], r["heard"]) for r in freeze_calc.s3_slot_records(
            {"key": key, "surah": item["cluster"], "ayah": item["ayah"], "gating": True},
            decoding.committed_text(world_module.checks_of(world.decode(key, "base"))),
            reference, graded_words=words,
            waqf_words=clean_tlog_freeze._waqf_words(NoWaqfSign(), 0, 0, words),
            offsets=freeze_calc.word_offsets(reference))]
    got = [(s["key"], s["index"], s["base_heard"]) for s in world.slots]
    assert sorted(got, key=lambda row: row[:2]) == sorted(expected, key=lambda row: row[:2])
    assert merged and {key for key, *_ in got} & merged, (
        "the check must cover items whose phonetizer offsets are not the space split")


# --- S3.1 -------------------------------------------------------------------------------------


def frame_rows():
    return world_module.frame_list()


def consistent_change(key, **change):
    """The same change to the committed frame list and to all four confirm.1 manifests (and, for
    a surah, to the tau_s_words files' own ``surah`` column), so no other check can catch it."""
    def frame_edit(frame):
        for row in frame:
            if row["key"] == key:
                row.update(change)

    def manifest_edit(manifests):
        for manifest in manifests.values():
            for item in manifest["items"]:
                if item["key"] == key:
                    item.update(change)

    def files_edit(files):
        for file_key, file in files.items():
            if file_key.kind == "tau_s_words":
                for row in file.rows:
                    if row["key"] == key and "surah" in change:
                        row["surah"] = change["surah"]

    return {"frame_edit": frame_edit, "manifest_edit": manifest_edit, "files_edit": files_edit}


def frame_cases():
    rows = frame_rows()
    gating = next(r for r in rows if r["gating"])
    reported = next(r for r in rows if not r["gating"])
    same_surah = next(r for r in rows if r["surah"] == gating["surah"] and r["ayah"] != gating["ayah"])
    other_surah = next(r for r in rows if r["surah"] != gating["surah"])
    return {
        "gating_flipped_off": (gating["key"], {"gating": False}),
        "gating_flipped_on": (reported["key"], {"gating": True}),
        "ayah_moved": (gating["key"], {"ayah": same_surah["ayah"]}),
        "surah_and_ayah_moved": (gating["key"], {"surah": other_surah["surah"],
                                                 "ayah": other_surah["ayah"]}),
        "start_word_shifted": (gating["key"], {"start_word": gating["start_word"] + 1}),
    }


@pytest.mark.parametrize("case", list(frame_cases()))
def test_a_frame_row_that_is_not_the_frozen_manifests_is_refused_even_when_consistent(
        tmp_path, case):
    key, change = frame_cases()[case]
    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, **consistent_change(key, **change))


def test_the_frame_rule_holds_on_the_committed_base_look_manifest():
    """The same rule, on the real committed base fresh.look decode against its own frozen slice
    metadata: key, (surah, ayah), gating and start_word = the smallest margins word."""
    look = verdict_readout._jsonl_rows(real.load_input("fresh_look_manifest"), compressed=False)
    frozen = {f"{r['split']}:{r['shard_file']}:{r['row']}": (
        confirm_decode._parse_ayah(r.get("assigned_label")), r.get("stratum") == "gating")
        for r in look}
    items = json.loads(gzip.decompress(real.load_input("dial_manifest_base_look")))["items"]
    assert len(items) == 4779
    wrong = [item["key"] for item in items
             if item["key"] not in frozen
             or frozen[item["key"]] != ((int(item["surah"]), int(item["ayah"])),
                                        bool(item["gating"]))
             or not item["margins"]
             or int(item["start_word"]) != min(int(word) for word in item["margins"])]
    assert wrong == []


# --- S3.2 and S3.3 ----------------------------------------------------------------------------


def test_a_quran_db_that_is_not_the_freezes_is_refused(tmp_path):
    with pytest.raises(ValueError, match="quran_db"):
        sfx.readout(tmp_path, tamper=("data/quran.db",))


def test_a_frozen_h448_decode_manifest_is_hashed_too(tmp_path):
    path = "data/dial_manifest_h448_look.json"
    with pytest.raises(ValueError, match="decode_manifest|sha256"):
        sfx.readout(tmp_path, tamper=(path,))
