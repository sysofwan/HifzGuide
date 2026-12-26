"""Acceptance tests for the fresh.confirm.1 baseline producer (#410, first PR), locked.

``training.confirm_decode`` decodes base and h448 on fresh.confirm.1 and writes, for ONE commit on
``main`` (amendment 3 C1), the frame list and the two baseline decode manifests. These tests run
it on synthetic rows and fake decoders: no model loads, no audio is read, and **no real
fresh.confirm.* file is opened** (the confirm seal; ``fresh/meta.json`` and the freeze record are
the only committed files read, for their counts and pins).

Contract this file pins (``training.confirm_decode``)
-----------------------------------------------------
* ``read_confirm_rows(path, *, sha256)``: opens only a file named ``confirm.1.jsonl`` whose
  SHA-256 is ``sha256`` (the freeze's ``inputs.fresh_confirm_1_manifest``). Any other name
  (``confirm.2.jsonl``, ``look.jsonl``) and any other digest is a ``ValueError`` raised before
  a row is parsed; the message never carries row content.
* ``gating_rows(rows, meta)``: the gating count of ``fresh/meta.json``
  (``roles["fresh.confirm.1"]``), ``ValueError`` when ``meta`` disagrees with the rows' count or
  gating count.
* ``named_ayat(rule)``: the ``(surah, ayah)`` pairs of the freeze's ``ungradable.rule``
  (``"55:17"``, ``"90:8-10"``; ``"no_ayah"`` names no pair).
* ``check_gating_budget(frame, *, gating_rows, rule)``: ``GatingBudgetStop`` (a ``ValueError``)
  when MORE than 2% of ``gating_rows`` are gating rows in ``frame.left_out`` (any reason) whose
  ``assigned_label`` names an ayah that is not one of ``named_ayat(rule)``. Rows with no ayah and
  rows of the named ayat never count, whatever reason the code gave them. Returns the count.
* ``load_baselines(models)``: ``Decoder.load(..., evaluation_set="fresh.confirm.1")`` for each of
  ``base`` (revision-pinned to ``tlog_ident.BASE_REVISION``) and ``h448``; any other model is a
  ``ValueError`` before any load.
* ``carve_confirm_1(rows, *, record, decodes, reference_of, muraja_placement) -> Frame``: the
  carve-only command. It is ``confidence_dial_fresh.carve_frame`` (same reasons), checks the
  gating budget against ``record["ungradable"]["rule"]``, prints the list's own counts and
  writes nothing.
* ``produce_confirm_1(rows, *, record, decodes, reference_of, muraja_placement, decoders,
  muraja_commit, harness_sha256, cache_dir, groups_dir, out_dir, repo, stream=None)``: carve,
  decode every decoder over one shard pass (``confidence_dial_fresh.produce_manifests``), then
  write, under ``out_dir`` and nothing else, ``confirm_1_frame.jsonl``,
  ``<model>.confirm_1.json.gz`` and ``provenance.json``. ``record`` is the freeze record
  (``docs/clean-tlog-freeze.json``); ``muraja_commit`` and ``harness_sha256`` are what this run
  observed. Every refusal (a decoder set other than exactly base and h448, since
  ``frames_short`` needs both; a Muraja commit, harness checksum, weights identity or decode
  fingerprint that is not the freeze's; more than 2% of the gating rows out; an output file
  that already exists in ``out_dir``, so the list is fixed once) is a ``ValueError`` naming
  the file (a ``FileExistsError`` is accepted for the existing file) and leaves ``out_dir`` as it was: empty,
  or with the existing file's bytes untouched and no other file added. The decoder-set, pin and
  existing-file checks run before any audio is streamed.
* The frame list is JSONL, one line per ``rows`` row, in ``tlog_pool.row_key`` order, each line
  ``json.dumps(row, sort_keys=True, ensure_ascii=False)``: a placement ``{key, surah, ayah,
  start_word, words, gating}`` or exactly ``{key, reason}`` with the reason from
  ``SKIP_REASONS``. ``frames_short`` found by either model's decode lists the row for both.
* Every manifest keeps the real producer record (``producer_record``: weights identity and the
  ``fingerprints{checks, posteriors}`` shape) and adds ``pins`` = ``{muraja_commit,
  harness_binary_sha256}``. ``provenance.json`` binds the frame list and both manifests in
  ``label_files`` and names the same two pins in a ``data_slices`` entry.
* Output: only the list's own counts (rows out by reason and stratum). No flag rate, accuracy,
  gap or margin statistic is printed or logged.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tadabur import tlog_ident, tlog_pool, truth_panel
from tadabur.nonpro_sources import audio_sha256
from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES
from training import confirm_decode, freeze_guard, lineage, truth_baseline
from training import decoding as decoding_module
from training.confidence_dial_fresh import (
    FRAMES_SHORT,
    SKIP_REASONS,
    Frame,
    LeftOut,
    carve_frame,
    item_key,
    read_manifest,
)
from training.confidence_dial_produce import producer_record, require_producer
from training.decoding import APP_CHECKS, DecodeFingerprint

REPO = Path(__file__).resolve().parents[2]
META = REPO / "tools" / "tadabur" / "tlog" / "fresh" / "meta.json"
REFERENCE = "بَنَ"
OFFSETS = (0, 2, 4)
FITS, SHORT = 8, 1
SHARD = "s1"
RESOURCE = f"data/{SHARD}.parquet"
OUT = "tools/tadabur/verdict_decodes"
FILES = {"confirm_1_frame.jsonl", "base.confirm_1.json.gz", "h448.confirm_1.json.gz",
         "provenance.json"}

# Row layout of the synthetic slice: 60 phraseable rows (the first 30 gating), then the rows
# the carve and the decode leave out, with a different count in every (stratum, reason) cell.
NORMAL = 60
STRADDLES, NO_AYAH = (60, 61), (62,)
NOT_CONFIRMED, NOT_DECODED = (63, 64, 65, 66), (67, 68, 69, 70, 71)
UNPHRASEABLE, WORD_PARITY, SHORT_FRAMES = (72, 73, 74), (75,), (76,)
TOTAL = 77
LEFT_OUT = {
    **{n: ("straddles", "reported:straddles") for n in STRADDLES},
    **{n: ("no_ayah", "reported:unclean") for n in NO_AYAH},
    **{n: ("not_confirmed", "reported:identified") for n in NOT_CONFIRMED},
    **{n: ("not_decoded", "reported:below_bar") for n in NOT_DECODED},
    **{n: ("unphraseable", "reported:unclean") for n in UNPHRASEABLE},
    **{n: ("word_parity", "reported:unclean") for n in WORD_PARITY},
    **{n: (FRAMES_SHORT, "reported:unclean") for n in SHORT_FRAMES},
}


def _clips(count: int) -> list[bytes]:
    """Clips whose first sample is their row index, so a decoder can refuse one by row."""
    return [np.full(8, index, dtype=np.float32).tobytes() for index in range(count)]


def _row(index: int, clip: bytes, *, stratum: str, label="1:1", **over) -> dict:
    return {"split": "clean", "shard_file": SHARD, "row": index,
            "audio_sha256": audio_sha256(clip), "assigned_label": label, "stratum": stratum,
            "straddles": False, "label_source": "both", **over}


def _rows() -> list[dict]:
    clips = _clips(TOTAL)
    rows = []
    for index, clip in enumerate(clips):
        reason, stratum = LEFT_OUT.get(index, (None, "gating" if index < 30 else "reported:unclean"))
        over = {}
        if reason == "straddles":
            over["straddles"] = True
        elif reason == "no_ayah":
            over["assigned_label"] = None
        elif reason == "not_confirmed":
            over["label_source"] = tlog_ident.FILENAME
        elif reason == "word_parity":
            over["assigned_label"] = "1:99"
        rows.append(_row(index, clip, stratum=stratum, **over))
    return rows


def _placement(surah, ayah, reference):
    """Muraja reads two words starting at word 3; ayah 99 is the word-parity refusal."""
    return (3, 3) if ayah == 99 else (3, 2)


def _stream(calls: list[str], total: int):
    def stream(resource, cache_dir):
        calls.append(resource)
        return iter([{"audio": {"bytes": data}} for data in _clips(total)])

    return stream


class FakeDecoder:
    """A baseline decoding to ``FITS`` uniform rows, ``SHORT`` where its row is refused."""

    def __init__(self, model_ref: str, revision: str | None = None, dtype: str = "bf16"):
        self.model_ref = model_ref
        self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash=revision))
        self.dtype = dtype
        self.short: set[float] = set()

    def refuse(self, row: int) -> None:
        self.short.add(float(row))

    def app_checks(self, samples):
        return []

    def span_log_posteriors(self, spans):
        return [np.log(np.full((SHORT if float(samples[0]) in self.short else FITS,
                                NUM_PHONEME_CLASSES), 1 / NUM_PHONEME_CLASSES))
                for samples in spans]

    def fingerprint(self, mode):
        return DecodeFingerprint(self.model_ref, mode, self.dtype, 1, "cuda", True)


@pytest.fixture(autouse=True)
def fake_audio(monkeypatch):
    """The clip bytes are already float32 samples; no pinned audio decoder is involved."""
    monkeypatch.setattr(tlog_pool, "default_audio",
                        lambda data: np.frombuffer(data, dtype=np.float32))


class Run:
    """One synthetic confirm.1 run: rows, the freeze record, two fake baselines, the paths."""

    def __init__(self, tmp_path: Path, monkeypatch, name: str = "run"):
        checkpoint = tmp_path / "h448-weights.pt"
        checkpoint.write_bytes(b"synthetic h448 weights")
        monkeypatch.setitem(truth_baseline.DEFAULT_MODELS, "h448", str(checkpoint))
        self.record = json.loads(Path(freeze_guard.FREEZE_RECORD).read_text(encoding="utf-8"))
        self.record["pins"]["h448_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        self.rows = _rows()
        self.unphraseable, self.undecoded = set(UNPHRASEABLE), set(NOT_DECODED)
        self.decoders = {
            "base": FakeDecoder(truth_baseline.DEFAULT_MODELS["base"], tlog_ident.BASE_REVISION),
            "h448": FakeDecoder(str(checkpoint))}
        self.scratch = tmp_path / name
        self.repo = self.scratch / "repo"
        self.out = self.repo / OUT
        self.calls: list[str] = []
        self.commit = self.record["pins"]["muraja_commit"]
        self.harness = self.record["pins"]["harness_binary_sha256"]

    def gating_world(self, *, unphraseable=(), undecoded=()) -> None:
        """150 phraseable rows, the first 50 gating (a budget of one row)."""
        self.rows = [_row(n, clip, stratum="gating" if n < 50 else "reported:unclean")
                     for n, clip in enumerate(_clips(150))]
        self.unphraseable, self.undecoded = set(unphraseable), set(undecoded)

    def _reference_of(self, row):
        if row["row"] in self.unphraseable:
            raise truth_panel.UnphraseableRow("the phonetizer refuses this window")
        return REFERENCE, list(OFFSETS), [False, False]

    def carve_arguments(self) -> dict:
        return {"record": self.record, "reference_of": self._reference_of,
                "muraja_placement": _placement,
                "decodes": {tlog_pool.row_key(row): REFERENCE for row in self.rows
                            if row["row"] not in self.undecoded}}

    def produce(self, **over):
        arguments = {
            **self.carve_arguments(), "decoders": self.decoders,
            "muraja_commit": self.commit, "harness_sha256": self.harness,
            "cache_dir": self.scratch / "cache", "groups_dir": self.scratch / "groups",
            "out_dir": self.out, "repo": self.repo,
            "stream": _stream(self.calls, len(self.rows)), **over}
        return confirm_decode.produce_confirm_1(self.rows, **arguments)

    def written(self) -> set[str]:
        return {path.name for path in self.out.iterdir()} if self.out.exists() else set()

    def frame_list(self) -> list[dict]:
        text = (self.out / "confirm_1_frame.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]

    def manifest(self, model: str) -> dict:
        return read_manifest(self.out / f"{model}.confirm_1.json.gz")


@pytest.fixture
def run(tmp_path, monkeypatch) -> Run:
    return Run(tmp_path, monkeypatch)


# --- the frozen manifest is read only as confirm.1, at its digest ---------------------------------
def _write_rows(path: Path, rows) -> str:
    data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_the_confirm_manifest_is_read_at_its_frozen_digest(tmp_path):
    rows = _rows()
    digest = _write_rows(tmp_path / "confirm.1.jsonl", rows)
    assert confirm_decode.read_confirm_rows(tmp_path / "confirm.1.jsonl", sha256=digest) == rows


@pytest.mark.parametrize("name", ["confirm.2.jsonl", "look.jsonl", "confirm.1.json", "rows.jsonl"])
def test_any_other_manifest_is_refused_before_it_is_opened(tmp_path, name):
    with pytest.raises(ValueError, match=re.escape(name)):  # not FileNotFoundError: never opened
        confirm_decode.read_confirm_rows(tmp_path / name, sha256="0" * 64)


def test_a_confirm_manifest_with_another_digest_is_refused_without_its_rows(tmp_path):
    rows = [{**_rows()[0], "assigned_label": "SEALEDROWTEXT"}]
    _write_rows(tmp_path / "confirm.1.jsonl", rows)
    with pytest.raises(ValueError, match="sha256") as refusal:
        confirm_decode.read_confirm_rows(tmp_path / "confirm.1.jsonl", sha256="0" * 64)
    assert "SEALEDROWTEXT" not in str(refusal.value)


def test_the_counts_come_from_meta_and_must_agree_with_the_rows():
    rows = _rows()
    gating = sum(1 for row in rows if row["stratum"] == "gating")
    meta = {"roles": {"fresh.confirm.1": {"rows": len(rows), "gating": gating}}}
    assert confirm_decode.gating_rows(rows, meta) == gating
    for bad in ({"rows": len(rows) - 1, "gating": gating}, {"rows": len(rows), "gating": gating + 1}):
        with pytest.raises(ValueError, match="meta"):
            confirm_decode.gating_rows(rows, {"roles": {"fresh.confirm.1": bad}})


# --- amendment 3 C1: at most 2% of the gating rows may be left out ---------------------------------
RULE = ["no_ayah", "55:17", "90:8-10", "106:1-4"]


def _out(count: int, *, label="1:1", reason="unphraseable", stratum="gating", start=0) -> list:
    return [LeftOut(row={"split": "clean", "shard_file": SHARD, "row": start + n,
                         "stratum": stratum, "assigned_label": label}, reason=reason)
            for n in range(count)]


def _budget(left_out, gating_rows=5428):
    frame = Frame(rows=(), skipped={}, look_rows=len(left_out), left_out=tuple(left_out))
    return confirm_decode.check_gating_budget(frame, gating_rows=gating_rows, rule=RULE)


def test_the_rule_names_the_parents_ayat():
    assert confirm_decode.named_ayat(RULE) == frozenset(
        {(55, 17), (90, 8), (90, 9), (90, 10), (106, 1), (106, 2), (106, 3), (106, 4)})


def test_the_frozen_gating_count_is_5428_and_108_rows_out_pass_but_109_refuse():
    gating = json.loads(META.read_text(encoding="utf-8"))["roles"]["fresh.confirm.1"]["gating"]
    assert gating == 5428
    assert _budget(_out(108), gating) == 108
    with pytest.raises(confirm_decode.GatingBudgetStop, match="109"):
        _budget(_out(109), gating)


def test_the_stop_is_a_value_error():
    assert issubclass(confirm_decode.GatingBudgetStop, ValueError)


@pytest.mark.parametrize("reason", [r for r in SKIP_REASONS if r != "no_ayah"])
def test_every_one_of_the_six_reasons_counts(reason):
    with pytest.raises(confirm_decode.GatingBudgetStop):
        _budget(_out(3, reason=reason), gating_rows=100)


def test_rows_with_no_ayah_or_a_named_ayah_do_not_count_whatever_reason_they_got():
    named = [label for label in ("55:17", "90:8", "90:10", "106:1", "106:4")]
    left_out = [*_out(50, label=None, reason="straddles"), *_out(50, label=None, reason="no_ayah",
                                                                  start=50)]
    for position, label in enumerate(named):
        left_out += _out(20, label=label, reason="word_parity", start=100 + 20 * position)
    assert _budget(left_out, gating_rows=100) == 0


def test_a_named_surahs_other_ayat_still_count():
    with pytest.raises(confirm_decode.GatingBudgetStop):
        _budget(_out(2, label="55:18") + _out(1, label="106:5", start=2), gating_rows=100)


def test_only_gating_rows_count():
    assert _budget(_out(50, stratum="reported:unclean"), gating_rows=100) == 0


# --- one entry point, two baselines, nothing else -------------------------------------------------
def test_only_base_and_h448_are_loaded_and_at_the_confirm_set(monkeypatch):
    calls = []
    monkeypatch.setattr(decoding_module.Decoder, "load",
                        classmethod(lambda cls, *args, **kwargs: calls.append((args, kwargs))
                                    or object()))
    loaded = confirm_decode.load_baselines(["base", "h448"])
    assert set(loaded) == {"base", "h448"}
    assert [args[0] for args, _ in calls] == [truth_baseline.DEFAULT_MODELS["base"],
                                              truth_baseline.DEFAULT_MODELS["h448"]]
    assert {kwargs["evaluation_set"] for _, kwargs in calls} == {"fresh.confirm.1"}
    assert calls[0][1]["revision"] == tlog_ident.BASE_REVISION


@pytest.mark.parametrize("model", ["control", "labels_sukun", "other"])
def test_any_other_model_is_refused_before_a_weight_loads(monkeypatch, model):
    calls = []
    monkeypatch.setattr(decoding_module.Decoder, "load",
                        classmethod(lambda cls, *args, **kwargs: calls.append(args)))
    with pytest.raises(ValueError, match=model):
        confirm_decode.load_baselines(["base", model])
    assert calls == []


def test_a_run_over_any_other_decoder_set_is_refused_unwritten(run):
    run.decoders["control"] = FakeDecoder("control-checkpoint.pt")
    with pytest.raises(ValueError, match="control"):
        run.produce()
    assert run.calls == [] and run.written() == set()


@pytest.mark.parametrize("kept, missing", [("base", "h448"), ("h448", "base")])
def test_a_run_with_only_one_baseline_is_refused_before_any_audio(run, kept, missing):
    """``frames_short`` is the union of both decodes, so one model alone cannot fix the list."""
    with pytest.raises(ValueError, match=missing):
        run.produce(decoders={kept: run.decoders[kept]})
    assert run.calls == [] and run.written() == set()


@pytest.mark.parametrize("name", sorted(FILES))
def test_an_existing_output_is_never_replaced_and_the_run_is_refused_before_any_audio(run, name):
    """The list and the baselines are fixed once: a second run cannot silently replace them."""
    run.out.mkdir(parents=True)
    (run.out / name).write_bytes(b"committed bytes")
    with pytest.raises((ValueError, FileExistsError), match=re.escape(name)):
        run.produce()
    assert run.calls == []
    assert (run.out / name).read_bytes() == b"committed bytes"
    assert run.written() == {name}


def test_the_run_writes_the_list_two_manifests_and_a_provenance_and_nothing_else(run):
    run.produce()
    assert run.written() == FILES


# --- the frame list -------------------------------------------------------------------------------
def test_the_list_holds_every_manifest_row_once_in_row_key_order(run):
    run.produce()
    rows = run.frame_list()
    assert [row["key"] for row in rows] == [
        item_key(row) for row in sorted(run.rows, key=tlog_pool.row_key)]


def test_each_row_is_a_placement_or_exactly_a_key_and_a_reason(run):
    run.decoders["base"].refuse(SHORT_FRAMES[0])
    run.produce()
    by_key = {row["key"]: row for row in run.frame_list()}
    for index, row in enumerate(run.rows):
        entry = by_key[item_key(row)]
        if index in LEFT_OUT:
            assert entry == {"key": item_key(row), "reason": LEFT_OUT[index][0]}
        else:
            assert entry == {"key": item_key(row), "surah": 1, "ayah": 1, "start_word": 3,
                             "words": 2, "gating": index < 30}


def test_the_reasons_are_the_carves_own_and_frames_short_is_the_decodes(run):
    run.decoders["h448"].refuse(SHORT_FRAMES[0])  # only h448 cannot align it
    run.produce()
    arguments = run.carve_arguments()
    carved = carve_frame(run.rows, decodes=arguments["decodes"],
                         reference_of=arguments["reference_of"], muraja_placement=_placement)
    reasons = {row["key"]: row["reason"] for row in run.frame_list() if "reason" in row}
    assert {key: reason for key, reason in reasons.items() if reason != FRAMES_SHORT} == {
        item_key(left.row): left.reason for left in carved.left_out}
    assert set(reasons.values()) <= set(SKIP_REASONS)
    assert [key for key, reason in reasons.items() if reason == FRAMES_SHORT] == [
        item_key(run.rows[SHORT_FRAMES[0]])]


@pytest.mark.parametrize("model", ["base", "h448"])
def test_frames_short_found_by_either_model_drops_the_row_for_both(run, model):
    run.decoders[model].refuse(SHORT_FRAMES[0])
    run.produce()
    key = item_key(run.rows[SHORT_FRAMES[0]])
    assert {"key": key, "reason": FRAMES_SHORT} in run.frame_list()
    for name in ("base", "h448"):
        assert key not in {item["key"] for item in run.manifest(name)["items"]}


def test_both_manifests_hold_exactly_the_lists_placements(run):
    run.produce()
    placements = {row["key"]: row for row in run.frame_list() if "reason" not in row}
    for model in ("base", "h448"):
        items = run.manifest(model)["items"]
        assert [item["key"] for item in items] == list(placements)
        for item in items:
            row = placements[item["key"]]
            assert (item["surah"], item["ayah"], item["start_word"], item["gating"]) == (
                row["surah"], row["ayah"], row["start_word"], row["gating"])
            assert len(item["margins"]) == row["words"]


def test_the_list_bytes_are_one_sorted_json_object_per_line(run):
    run.produce()
    text = (run.out / "confirm_1_frame.jsonl").read_text(encoding="utf-8")
    assert text.endswith("\n")
    lines = text.splitlines()
    assert lines == [json.dumps(json.loads(line), sort_keys=True, ensure_ascii=False)
                     for line in lines]


def test_a_rerun_writes_identical_bytes(tmp_path, monkeypatch):
    first, second = Run(tmp_path, monkeypatch, "first"), Run(tmp_path, monkeypatch, "second")
    first.produce()
    second.produce()
    for name in FILES:
        assert (first.out / name).read_bytes() == (second.out / name).read_bytes(), name


# --- what every output names ---------------------------------------------------------------------
def test_each_manifest_names_its_weights_fingerprints_and_the_two_pins(run):
    run.produce()
    for model, decoder in run.decoders.items():
        manifest = run.manifest(model)
        assert manifest["producer"] == json.loads(json.dumps(producer_record(model, decoder)))
        assert manifest["pins"] == {"muraja_commit": run.commit,
                                    "harness_binary_sha256": run.harness}
        assert manifest["producer"]["fingerprints"]["checks"]["mode"] == APP_CHECKS
        require_producer(manifest, model)
    assert run.manifest("base")["producer"]["identity"]["hub_revision"] == tlog_ident.BASE_REVISION
    assert run.manifest("h448")["producer"]["identity"]["checkpoint_sha256"] == (
        run.record["pins"]["h448_sha256"])


def test_the_provenance_binds_the_list_and_both_manifests_and_names_the_pins(run):
    run.produce()
    provenance = json.loads((run.out / "provenance.json").read_text(encoding="utf-8"))
    bound = {entry["path"]: entry["sha256"] for entry in provenance["label_files"]}
    assert bound == {f"{OUT}/{name}": hashlib.sha256((run.out / name).read_bytes()).hexdigest()
                     for name in sorted(FILES - {"provenance.json"})}
    assert provenance["kind"] == "eval"
    assert any(isinstance(entry, dict) and entry.get("muraja_commit") == run.commit
               and entry.get("harness_binary_sha256") == run.harness
               for entry in provenance["data_slices"])
    parents = {frozenset(parent.items()) for parent in provenance["parents"]}
    assert frozenset(lineage.base_parent(tlog_ident.BASE_REVISION).items()) in parents
    h448 = lineage.identity_parents(
        {"h448": {"identity": run.manifest("h448")["producer"]["identity"]}})
    assert all(frozenset(parent.items()) in parents for parent in h448)


# --- a mismatch with the freeze refuses the run, before any audio is streamed -----------------------
def _other_commit(run):
    run.commit = "0" * 40


def _other_harness(run):
    run.harness = "0" * 64


def _other_base_revision(run):
    run.decoders["base"] = FakeDecoder(truth_baseline.DEFAULT_MODELS["base"], "f" * 40)


def _other_h448_weights(run):
    run.record["pins"]["h448_sha256"] = "0" * 64


def _other_fingerprint(run):
    run.decoders["h448"].dtype = "fp32"


@pytest.mark.parametrize("mutate, match", [
    (_other_commit, "muraja_commit"),
    (_other_harness, "harness_binary_sha256"),
    (_other_base_revision, "revision"),
    (_other_h448_weights, "h448_sha256"),
    (_other_fingerprint, "weights_dtype"),
])
def test_a_mismatch_with_the_freeze_refuses_the_run_before_any_audio(run, mutate, match):
    mutate(run)
    with pytest.raises(ValueError, match=match):
        run.produce()
    assert run.calls == [] and run.written() == set()


def test_the_synthetic_run_is_the_freezes_own_pins(run):
    assert run.record["pins"]["base_model"]["revision"] == tlog_ident.BASE_REVISION
    assert run.record["decode"]["fresh_look"]["mode"] == APP_CHECKS


# --- the 2% rule inside a run ---------------------------------------------------------------------
def test_one_gating_row_out_of_fifty_is_within_the_budget(run):
    run.gating_world(unphraseable={0})
    run.produce()
    assert run.written() == FILES


def test_two_gating_rows_out_of_fifty_stop_the_carve_before_any_decode(run):
    run.gating_world(unphraseable={0, 1})
    with pytest.raises(confirm_decode.GatingBudgetStop):
        run.produce()
    assert run.calls == [] and run.written() == set()


def test_gating_rows_lost_to_the_decode_count_too_and_nothing_is_written(run):
    run.gating_world()
    for row in (0, 1):
        run.decoders["h448"].refuse(row)  # two gating rows, within 2% of all 150 rows
    with pytest.raises(confirm_decode.GatingBudgetStop):
        run.produce()
    assert run.written() == set()


# --- what is printed: the list's own counts, nothing a model measured -----------------------------
FORBIDDEN = ("margin", "flag", "accuracy", "gap", "checks")


def _assert_only_counts(text: str, caplog):
    lowered = text.lower() + "\n".join(record.getMessage().lower() for record in caplog.records)
    assert not [word for word in FORBIDDEN if word in lowered]


def _assert_cells_are_printed(text: str, *, known=tuple(SKIP_REASONS)):
    cells = {}
    for reason, stratum in LEFT_OUT.values():
        if reason not in known:
            continue
        cells[(stratum, reason)] = cells.get((stratum, reason), 0) + 1
    for (stratum, reason), count in cells.items():
        assert any(stratum in line and reason in line and re.search(rf"\b{count}\b", line)
                   for line in text.splitlines()), (stratum, reason, count)


def test_a_run_prints_rows_out_by_reason_and_stratum_and_no_statistic(run, capsys, caplog):
    caplog.set_level(logging.DEBUG)
    run.decoders["base"].refuse(SHORT_FRAMES[0])
    run.produce()
    captured = capsys.readouterr()
    _assert_cells_are_printed(captured.out + captured.err)
    _assert_only_counts(captured.out + captured.err, caplog)


def test_the_carve_only_command_prints_the_counts_and_writes_nothing(run, capsys, caplog,
                                                                     monkeypatch):
    caplog.set_level(logging.DEBUG)
    run.scratch.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(run.scratch)
    before = sorted(run.scratch.rglob("*"))
    frame = confirm_decode.carve_confirm_1(run.rows, **run.carve_arguments())
    captured = capsys.readouterr()
    assert sorted(run.scratch.rglob("*")) == before
    assert {left.reason for left in frame.left_out} == set(SKIP_REASONS) - {FRAMES_SHORT}
    assert len(frame.rows) == NORMAL + len(SHORT_FRAMES)  # frames_short is not yet known
    _assert_cells_are_printed(captured.out + captured.err,
                              known=set(SKIP_REASONS) - {FRAMES_SHORT})
    _assert_only_counts(captured.out + captured.err, caplog)


def test_the_carve_only_command_applies_the_budget(run):
    run.gating_world(undecoded={0, 1})
    with pytest.raises(confirm_decode.GatingBudgetStop):
        confirm_decode.carve_confirm_1(run.rows, **run.carve_arguments())


def test_the_synthetic_record_is_not_edited_in_place(run):
    before = copy.deepcopy(run.record)
    run.produce()
    assert run.record == before
