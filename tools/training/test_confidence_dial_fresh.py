"""Acceptance tests for #338 phase 1: the fresh.look frame, its manifest and its provenance.

Committed before the implementation and **locked**: later turns may add tests but never weaken or
rewrite these. They pin the contract of the new module ``training.confidence_dial_fresh`` (the
carve ``confidence_dial_produce``'s docstring says does not exist yet), under architect r7
rulings 3, 4, 5 and 7. Nothing here loads a model, reads audio or needs the Muraja harness; a
fake decoder and fake audio stand in, as in ``test_confidence_dial_producer.py``.

Contract this file pins (``training.confidence_dial_fresh``)
------------------------------------------------------------
* ``carve_frame(look_rows, *, decodes, reference_of, muraja_placement) -> Frame``. The rows are
  ``fresh/look.jsonl`` manifest rows; ``decodes`` is the panel's row-key -> teacher-text mapping
  (a row missing from it is ``not_decoded``, i.e. above D_max); ``reference_of(row)`` is the
  panel's own provider (``truth_panel._look_inputs``'s ``reference_of``: ``(reference, offsets,
  tanween)`` or ``UnphraseableRow``); ``muraja_placement(surah, ayah, reference)`` returns
  ``(start_word, muraja_word_count)`` for the realized reference on Muraja's phonemes.
  ``Frame.rows`` are ``FrameRow``s in row-key order (``row``, ``surah``, ``ayah``,
  ``start_word``, ``reference``, ``offsets``, ``gating``); ``Frame.skipped`` counts each reason
  of ``SKIP_REASONS`` that occurred; ``Frame.look_rows`` is how many look rows went in.
  Skip reasons and their precedence are the panel's (``straddles``, ``no_ayah``,
  ``not_confirmed``, ``not_decoded``, ``unphraseable``), plus ``word_parity`` (the realized
  reference's word count differs from Muraja's) and ``frames_short`` (the reference has no CTC
  alignment in the frames its decode has). More than ``MAX_PARITY_SHARE`` (2%) of the *frame* (rows the panel
  can phrase, refused or not) refused on parity raises ``ParityStop`` (a ``ValueError``).
  ``gating`` is the manifest's frozen ``stratum == "gating"``.
* ``Frame.summary()`` is ``{"look_rows", "items", "gating_items", "skipped"}``.
* ``audio_items(frame, *, audio_of)`` -> ``AudioItem``s; the item key is
  ``item_key(row)`` = ``"<split>:<shard_file>:<row>"``, so a phase-2 verdict joins by row key
  and word index. ``AudioItem`` and the produced manifest item gain ``gating``.
* ``manifest_of(frame, *, model, decoder, audio_of)`` = ``produce`` over those items plus
  ``"frame": frame.summary()``.
* ``write_manifest(manifest, path)`` / ``read_manifest(path)``: ``.json.gz``, gzip ``mtime=0``,
  no file name in the header, sorted keys, so equal manifests are equal bytes anywhere.
* ``read_look_rows(path)`` opens only a file named ``look.jsonl``; a ``fresh.confirm.*``
  manifest is refused before it is read (its content never reaches the message).
* ``write_run_provenance(out_dir, *, model, producer, look_path, manifest_path, repo)`` writes
  ``out_dir/provenance.json``: kind ``eval``, source ``tlog``, parents ``base_parent`` at the
  amendment's base revision for ``base`` and ``identity_parents`` of the producer for ``h448``,
  ``data_slices`` holding the look row count and the ``look.jsonl`` SHA-256, ``label_files`` the
  manifest.
"""

from __future__ import annotations

import gzip
import inspect
import json
import math
import random

import numpy as np
import pytest

from tadabur import tlog_ident, tlog_pool, truth_panel
from tadabur import truth_panel_fixtures as fx
from tadabur.tlog_index import sha256_file
from training import confidence_dial_fresh
from training import lineage, truth_baseline
from training.confidence_dial_fresh import (
    MAX_PARITY_SHARE,
    SKIP_REASONS,
    ParityStop,
    audio_items,
    carve_frame,
    item_key,
    manifest_of,
    read_look_rows,
    read_manifest,
    write_manifest,
    write_run_provenance,
)
from training.confidence_dial_produce import require_producer
from training.confidence_dial_sweep import manifest_items
from training.decoding import DecodeFingerprint

from muraja_harness.make_parity_fixtures import recited, words
from tadabur.phoneme_vocab import (
    NUM_PHONEME_CLASSES,
    PHONEME_CHAR_TO_ID,
)

REFERENCE = "بَنَ"
OFFSETS = [0, 2, 4]
BASE_REF = truth_baseline.DEFAULT_MODELS["base"]
H448_REF = truth_baseline.DEFAULT_MODELS["h448"]
CONFIDENT = 0.97


def reference_of(row):
    return REFERENCE, list(OFFSETS), [False, False]


def placement(surah, ayah, reference):
    """Muraja reads the two realized words as two words, starting on word 3."""
    return 3, 2


def _rows(count: int) -> list[dict]:
    """``count`` look rows with distinct keys, every one gating and phraseable."""
    template = fx.look_rows()[0]
    return [{**template, "row": n, "audio_path": f"1_1_{n:09d}.flac", "group_key": f"g{n}",
             "u": n} for n in range(count)]


def _decodes(rows) -> dict:
    return {tlog_pool.row_key(row): REFERENCE for row in rows}


def _carve(rows, **over):
    arguments = {"decodes": _decodes(rows), "reference_of": reference_of,
                 "muraja_placement": placement, **over}
    return carve_frame(rows, **arguments)


# --- the frame: the panel's population, its skip reasons, refusal on parity --------------------
def test_every_phraseable_row_is_in_the_frame_in_row_key_order():
    rows = _rows(10)
    frame = _carve(random.Random(1).sample(rows, len(rows)))
    assert [tlog_pool.row_key(item.row) for item in frame.rows] == [
        tlog_pool.row_key(row) for row in rows]
    assert frame.skipped == {}
    assert frame.look_rows == 10
    first = frame.rows[0]
    assert (first.surah, first.ayah) == (1, 1)  # the row's assigned_label, "1:1"
    assert (first.start_word, first.reference, tuple(first.offsets)) == (3, REFERENCE, (0, 2, 4))


def test_skip_reasons_are_the_panels_plus_the_carves_and_producers_refusals():
    assert SKIP_REASONS == ("straddles", "no_ayah", "not_confirmed", "not_decoded",
                            "unphraseable", "word_parity", "frames_short")


def test_skips_are_counted_per_reason_with_the_panels_precedence():
    rows = _rows(8)
    rows[0] = {**rows[0], "straddles": True}
    rows[1] = {**rows[1], "assigned_label": None}
    rows[2] = {**rows[2], "straddles": True}  # also undecoded: counted once, as straddles
    decodes = _decodes(rows)
    del decodes[tlog_pool.row_key(rows[2])]
    del decodes[tlog_pool.row_key(rows[3])]  # above D_max: no decode

    def provider(row):
        if row["row"] == 4:
            raise truth_panel.UnphraseableRow("the phonetizer refuses it")
        return reference_of(row)

    frame = carve_frame(rows, decodes=decodes, reference_of=provider, muraja_placement=placement)
    assert frame.skipped == {"straddles": 2, "no_ayah": 1, "not_decoded": 1, "unphraseable": 1}
    assert len(frame.rows) == 3
    assert len(frame.rows) + sum(frame.skipped.values()) == frame.look_rows == 8


def test_the_skip_counts_agree_with_the_panels_own_frame():
    rows = _rows(8)
    rows[0] = {**rows[0], "straddles": True}
    rows[1] = {**rows[1], "assigned_label": None}
    decodes = _decodes(rows)
    del decodes[tlog_pool.row_key(rows[2])]
    _, panel_skips = truth_panel._phrase(rows, decodes, reference_of)
    frame = _carve(rows, decodes=decodes)
    assert frame.skipped == panel_skips


def test_the_carve_reuses_the_panels_recipe_and_does_not_copy_it():
    source = inspect.getsource(confidence_dial_fresh)
    assert "truth_panel" in source
    assert "hafs_segment_reference" not in source
    assert "uthmani_words" not in source


def _with_refused(rows, refused):
    """``rows`` with the first ``refused`` ones on ayah 5, which Muraja reads as three words."""
    return [{**row, "assigned_label": "1:5"} if row["row"] < refused else row for row in rows]


def two_words_except_ayah_5(surah, ayah, reference):
    return (3, 3) if ayah == 5 else placement(surah, ayah, reference)


def test_an_item_whose_word_count_differs_from_murajas_is_refused_and_counted():
    rows = _with_refused(_rows(100), 2)  # 2% of a 100-row frame: counted, not stopped
    frame = _carve(rows, muraja_placement=two_words_except_ayah_5)
    assert frame.skipped == {"word_parity": 2}
    assert len(frame.rows) == 98
    assert {item.row["row"] for item in frame.rows} == set(range(2, 100))


def test_more_than_two_percent_parity_refusals_stop_the_run():
    assert MAX_PARITY_SHARE == 0.02
    with pytest.raises(ParityStop, match=r"3.*100"):  # the count and the frame it exceeds
        _carve(_with_refused(_rows(100), 3), muraja_placement=two_words_except_ayah_5)


def test_the_parity_share_is_of_the_frame_not_of_the_look_rows():
    # 50 rows are skipped by the panel's own reasons; 100 stay in the frame; 3 of them refuse
    rows = _with_refused(_rows(150), 3)
    rows = [{**row, "straddles": True} if row["row"] >= 100 else row for row in rows]
    with pytest.raises(ParityStop):
        _carve(rows, muraja_placement=two_words_except_ayah_5)


def test_the_gating_subset_is_the_manifests_frozen_gating_stratum():
    rows = _rows(4)
    rows[1] = {**rows[1], "stratum": "reported:below_bar"}
    rows[2] = {**rows[2], "stratum": "reported:unclean"}
    frame = _carve(rows)
    assert [item.gating for item in frame.rows] == [True, False, False, True]
    assert frame.summary() == {"look_rows": 4, "items": 4, "gating_items": 2, "skipped": {}}


def test_the_summary_carries_the_skips():
    rows = _rows(5)
    rows[0] = {**rows[0], "straddles": True}
    frame = _carve(rows)
    assert frame.summary() == {"look_rows": 5, "items": 4, "gating_items": 4,
                               "skipped": {"straddles": 1}}


# --- the audio items and the produced manifest ------------------------------------------------
def test_the_item_key_is_the_row_key_a_verdict_joins_on():
    row = _rows(1)[0]
    assert item_key(row) == f"{row['split']}:{row['shard_file']}:{row['row']}"


def test_audio_items_carry_the_frames_reference_placement_and_audio():
    rows = _rows(3)
    rows[1] = {**rows[1], "stratum": "reported:below_bar"}
    audio = {item_key(row): np.full(1600, n, dtype=np.float32) for n, row in enumerate(rows)}
    items = audio_items(_carve(rows), audio_of=lambda row: audio[item_key(row)])
    assert [item.key for item in items] == [item_key(row) for row in rows]
    assert [item.gating for item in items] == [True, False, True]
    first = items[0]
    assert (first.surah, first.ayah, first.start_word) == (1, 1, 3)
    assert (first.reference, tuple(first.offsets)) == (REFERENCE, (0, 2, 4))
    assert np.array_equal(items[2].samples, audio[item_key(rows[2])])


def _posteriors(chars: str) -> np.ndarray:
    rows = np.full((len(chars), NUM_PHONEME_CLASSES), (1 - CONFIDENT) / (NUM_PHONEME_CLASSES - 1))
    for frame, char in enumerate(chars):
        rows[frame, 0 if char == "_" else PHONEME_CHAR_TO_ID[char]] = CONFIDENT
    return np.log(rows)


class _Config:
    _commit_hash = "0123456789abcdef0123456789abcdef01234567"


class _Model:
    config = _Config()


class FakeDecoder:
    model_ref = BASE_REF
    model = _Model()

    def app_checks(self, samples):
        return recited(words(1, 7))

    def span_log_posteriors(self, spans):
        return [_posteriors("بَ_نَ") for _ in spans]

    def fingerprint(self, mode):
        return DecodeFingerprint(BASE_REF, mode, "bf16", 1, "cuda", True)


def _manifest(rows=None) -> dict:
    rows = _rows(3) if rows is None else rows
    rows[1] = {**rows[1], "stratum": "reported:below_bar"}
    return manifest_of(_carve(rows), model="base", decoder=FakeDecoder(),
                       audio_of=lambda row: np.zeros(16000, dtype=np.float32))


def test_the_manifest_is_the_produced_one_with_its_gating_flags_and_frame_summary():
    manifest = _manifest()
    assert [item["gating"] for item in manifest["items"]] == [True, False, True]
    assert [item["key"] for item in manifest["items"]] == [
        item_key(row) for row in _rows(3)]
    assert manifest["frame"] == {"look_rows": 3, "items": 3, "gating_items": 2, "skipped": {}}
    require_producer(manifest, "base")  # a producer record the runner accepts


def test_the_sweep_reads_the_manifests_margins_for_the_started_word():
    items = manifest_items(_manifest())
    assert all(item.start_word == 3 for item in items)
    assert sorted(items[0].margins) == [3, 4]
    assert all(math.isfinite(margin) for margin in items[0].margins.values())


# --- the committed manifest: .json.gz, deterministic -------------------------------------------
def test_a_manifest_round_trips_through_its_gz(tmp_path):
    manifest = _manifest()
    path = write_manifest(manifest, tmp_path / "base.json.gz")
    assert path == tmp_path / "base.json.gz"
    assert read_manifest(path) == json.loads(json.dumps(manifest))


def test_equal_manifests_are_equal_bytes_whatever_the_name_or_key_order(tmp_path):
    manifest = _manifest()
    shuffled = {key: manifest[key] for key in reversed(list(manifest))}
    first = write_manifest(manifest, tmp_path / "one" / "alpha.json.gz")
    second = write_manifest(shuffled, tmp_path / "two" / "beta.json.gz")
    assert first.read_bytes() == second.read_bytes()
    header = first.read_bytes()[:10]
    assert header[4:8] == b"\0\0\0\0"  # mtime 0
    assert header[3] == 0  # no FNAME: the path is not in the header
    payload = gzip.decompress(first.read_bytes()).decode("utf-8")
    assert payload.index('"frame"') < payload.index('"items"') < payload.index('"producer"')


def test_the_gz_keeps_arabic_as_utf8(tmp_path):
    manifest = _manifest()
    arabic = next(check["overlap"] for check in manifest["items"][0]["checks"]
                  if check["overlap"])
    path = write_manifest(manifest, tmp_path / "m.json.gz")
    assert arabic in gzip.decompress(path.read_bytes()).decode("utf-8")  # ensure_ascii=False


# --- only look.jsonl is opened -----------------------------------------------------------------
def test_look_rows_are_read_from_look_jsonl(tmp_path):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    rows = read_look_rows(fresh / "look.jsonl")
    assert rows == fx.look_rows()


@pytest.mark.parametrize("name", ["confirm.1.jsonl", "confirm.2.jsonl", "meta.json"])
def test_a_confirm_manifest_or_anything_but_look_is_refused_unread(tmp_path, name):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    with pytest.raises(ValueError) as refused:
        read_look_rows(fresh / name)
    assert fx.CONFIRM_SENTINEL not in str(refused.value)


def test_a_look_named_file_in_a_confirm_directory_is_refused(tmp_path):
    sealed = tmp_path / "fresh.confirm.1"
    sealed.mkdir()
    (sealed / "look.jsonl").write_text(fx.CONFIRM_SENTINEL + "\n", encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        read_look_rows(sealed / "look.jsonl")
    assert fx.CONFIRM_SENTINEL not in str(refused.value)


# --- provenance.json beside each model's report ------------------------------------------------
def _provenance(tmp_path, *, model="base", producer=None, look_name="look.jsonl"):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    manifest_path = write_manifest(_manifest(), tmp_path / "out" / model / "manifest.json.gz")
    if producer is None:
        producer = {"model": "base", "model_ref": BASE_REF,
                    "identity": {"model_ref": BASE_REF, "hub_revision": tlog_ident.BASE_REVISION}}
    path = write_run_provenance(
        manifest_path.parent, model=model, producer=producer,
        look_path=fresh / look_name, manifest_path=manifest_path, repo=tmp_path)
    return path, fresh, manifest_path


def test_the_base_provenance_is_an_eval_of_the_pinned_teacher_over_look(tmp_path):
    path, fresh, manifest_path = _provenance(tmp_path)
    assert path.name == "provenance.json" and path.parent == manifest_path.parent
    record = json.loads(path.read_text(encoding="utf-8"))
    assert (record["kind"], record["source"]) == ("eval", "tlog")
    assert record["parents"] == [lineage.base_parent(tlog_ident.BASE_REVISION)]
    assert {"role": "fresh.look", "rows": 40} in [
        {key: entry[key] for key in ("role", "rows") if key in entry}
        for entry in record["data_slices"]]
    assert sha256_file(fresh / "look.jsonl") in json.dumps(record["data_slices"])
    assert record["label_files"] == [
        {"path": "out/base/manifest.json.gz", "sha256": sha256_file(manifest_path)}]
    lineage.require_clean(record)


def test_the_h448_provenance_names_the_checkpoint_the_producer_decoded(tmp_path):
    identity = {"model_ref": H448_REF, "checkpoint_sha256": "ab" * 32}
    producer = {"model": "h448", "model_ref": H448_REF, "identity": identity}
    path, _, _ = _provenance(tmp_path, model="h448", producer=producer)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["parents"] == lineage.identity_parents({"h448": {"identity": identity}})
    assert record["parents"][0]["sha256"] == "ab" * 32
    lineage.require_clean(record)


def test_a_base_producer_at_another_revision_is_refused(tmp_path):
    producer = {"model": "base", "model_ref": BASE_REF,
                "identity": {"model_ref": BASE_REF, "hub_revision": "f" * 40}}
    with pytest.raises(ValueError, match="revision"):
        _provenance(tmp_path, producer=producer)


def test_a_provenance_over_a_confirm_manifest_is_refused_and_writes_nothing(tmp_path):
    with pytest.raises(ValueError):
        _provenance(tmp_path, look_name="confirm.1.jsonl")
    assert not (tmp_path / "out" / "base" / "provenance.json").exists()
