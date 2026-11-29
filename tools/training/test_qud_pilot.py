"""Tests for training.qud_pilot: #144's rule, the sites, the worklist and the estimate.

Torch-free and model-free: the item, its reference and every decode are synthetic.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tadabur.audio import TARGET_SAMPLE_RATE
from tadabur.qud_source import QudRow, audio_filename
from tadabur.qud_text import ItemReference
from tadabur.truth_sites import PENDING, parse_site
from training import external_corpus as ec
from training import qud_pilot as qp
from training.carrier_windowing import (
    Clip,
    carrier_sites,
    clip_commits,
    geminate_positions,
    pair_positions,
)
from training.truth_scorer import SiteRow

SLUG = qp.PILOT[0]
# Two words: ``قَالَ``, then ``سَططَ`` (a ``س`` carrier and an in-word ``طط`` geminate).
REFERENCE = "قَالَ سَططَ"
OFFSETS = (0, 6, 11)


def _item() -> qp.PilotItem:
    return qp.PilotItem(f"{audio_filename(SLUG, 1, 1)}#0", SLUG, 1, 1, (1, 2, 0, 2000),
                        ((1, 100, 900), (2, 900, 1900)), 0, 32000, "e" * 64,
                        ItemReference(("a", "b"), (0, 1), REFERENCE, OFFSETS))


def _rows(decodes: dict[str, str]) -> list[SiteRow]:
    """The item's carriers with every arm's outcome, read as ``training.carrier_windowing``
    reads them (in process: no pool)."""
    item = _item()
    by_span = {**{a: REFERENCE for m in qp.MODELS
                  for a in (f"{m}/spans", f"{m}/stream_b0", f"{m}/checks")}, **decodes}
    positions = tuple(sorted(pair_positions(0, REFERENCE)
                             + geminate_positions(0, REFERENCE, OFFSETS)))
    clip = Clip(item.audio_filename, "1:1", 1, 1.0, (REFERENCE,), (0,), positions, {}, by_span)
    commits = clip_commits(clip)
    return [SiteRow(site, 1.0, 1, {a: o[k] for a, o in commits.items()}, {})
            for k, position in enumerate(clip.positions)
            for site in carrier_sites(clip, position)]


def _by_carrier(rows, letter):
    return [r for r in rows if r.site.reference[r.site.reference_index] == letter]


def test_both_rule_arms_on_the_mushaf_is_agreed_either_off_is_a_disagreement():
    rows = _rows({"h448/stream_b0": "قَالَ شَططَ"})  # h448 hears the س as ش
    assert {qp.classify(r) for r in _by_carrier(rows, "س")} == {ec.DISAGREED}
    assert {qp.classify(r) for r in _by_carrier(rows, "ق")} == {ec.AGREED}
    # Another arm off the mushaf does not matter: the rule reads two arms only.
    assert {qp.classify(r) for r in _rows({"base/checks": "قَالَ شَططَ"})} == {ec.AGREED}


def test_nothing_committed_with_no_disagreement_is_abstained():
    rows = _rows({"base/spans": "قَالَ"})  # the decode never reaches سَططَ
    assert {qp.classify(r) for r in _by_carrier(rows, "س")} == {ec.ABSTAINED}


def test_sites_are_valid_qud_truth_sites_and_leave_abstained_carriers_out():
    rows = _rows({"h448/stream_b0": "قَشَطَ", "base/spans": "شَططَ"})  # ق's word left out
    item = _item()
    sites = qp.truth_sites(rows, {(item.audio_filename, 0): item})
    for site in sites:
        parse_site(site.__dict__, site.site_id)
    marks = {(s.mark, s.heard, s.assumes_competent_reciter) for s in sites}
    assert marks == {("س↔ش", PENDING, False), ("س↔ص", PENDING, False),
                     ("shaddah", PENDING, False), ("ت↔ط", "ط", True), ("ط↔ق", "ط", True)}
    assert not any(s.reference_index == 0 for s in sites)  # the abstained ق


def test_the_worklist_has_one_row_per_disagreed_carrier_with_its_excerpt():
    rows = _rows({"h448/stream_b0": "قَالَ شَطَ"})
    item = _item()
    work = qp.worklist(rows, {(item.audio_filename, 0): item})
    assert [r["stratum"] for r in work] == ["letter:س", "geminate"]
    assert len(work[0]["site_ids"]) == 2  # the س sits in two pairs
    # Its word and the one before it (no word after), padded, within the item.
    assert (work[0]["excerpt_start_sample"], work[0]["excerpt_end_sample"]) == (0, 32000)


def test_the_listening_estimate_caps_each_stratum_at_the_budget():
    rows = [{"slug": SLUG, "stratum": "geminate", "listen_seconds": 12.0}] * 30 + \
           [{"slug": SLUG, "stratum": "letter:ط", "listen_seconds": 6.0}] * 4
    estimate = qp.listening_estimate(rows)[SLUG]
    assert estimate["census_minutes"] == pytest.approx((30 * 12 + 4 * 6) / 60, abs=0.05)
    assert estimate["k20_minutes"] == pytest.approx((20 * 12 + 4 * 6) / 60, abs=0.05)


def test_every_recited_ayah_word_is_graded_once_on_its_own_muraja_word():
    item = _item()
    placed = ec.placed_words(item, lambda surah, ayah, word: word)
    assert [(w.word_index, w.reference_index, site.word) for w, site in placed] == \
        [(0, 0, 1), (1, 6, 2)]
    # Two printed words recited as one phoneme word are graded once.
    merged = ec.placed_words(item, lambda surah, ayah, word: 1)
    assert [site.word for _, site in merged] == [1]


QURAN_DB = Path(__file__).parent.parent.parent / "data" / "quran.db"


@pytest.mark.skipif(not QURAN_DB.exists(), reason="data/quran.db is not built here")
@pytest.mark.parametrize("key", [
    "qud_abdul_hamid_ghraio_2026_yt_002_061.mp3#2",  # words 31-36, which the reference alone
    "qud_anas_almiman_yt_004_171.mp3#1",              # placed from word 1 (Sol, #149)
    "qud_anas_almiman_yt_005_003.mp3#2",
])
def test_a_mid_ayah_item_starts_on_its_own_first_word(key):
    from training.muraja_policy import MurajaText

    slug = key.removeprefix("qud_").rsplit("_", 2)[0]
    line = qp.read_decodes(slug, "base")[key]
    word_from, word_to = line["segment"][:2]
    surah, ayah = map(int, line["surah_ayah"].split(":"))
    words = tuple(range(word_from - 1, word_to))
    item = qp.PilotItem(key, slug, surah, ayah, tuple(line["segment"]), (),
                        line["start_sample"], line["end_sample"], "e" * 64,
                        ItemReference(tuple("w" for _ in words), words, "x" * len(words),
                                      tuple(range(len(words) + 1))))
    text = MurajaText(QURAN_DB)
    placed = ec.placed_words(item, text.phoneme_word)
    placement = ec.placement(item, placed)
    expected = sorted({text.phoneme_word(surah, ayah, w + 1) for w in words})
    assert placement.start_word == text.phoneme_word(surah, ayah, word_from) > 1
    assert sorted(site.word for site in placement.where.values()) == expected


def test_merge_takes_each_item_once_and_refuses_a_missing_item(tmp_path, monkeypatch):
    monkeypatch.setattr(qp, "DECODES_DIR", tmp_path / "out")
    for shard, keys in ((0, ["b", "a"]), (1, ["c", "a"])):
        lines = [f'{{"key": "{k}", "spans": "{shard}"}}' for k in keys]
        (tmp_path / f"{SLUG}.{shard}.base.jsonl").write_text("\n".join(lines) + "\n")
    (tmp_path / f"{SLUG}.base.identity.json").write_text('{"model": "base"}')
    assert qp.merge_decodes(tmp_path, SLUG, "base", 3) == {"model": "base"}
    merged = qp.read_decodes(SLUG, "base")
    assert list(merged) == ["a", "b", "c"] and merged["a"]["spans"] == "0"
    with pytest.raises(ValueError, match="4 expected"):
        qp.merge_decodes(tmp_path, SLUG, "base", 4)


def test_a_re_read_word_is_timed_by_its_recital_inside_the_item():
    item = qp.PilotItem(f"{audio_filename(SLUG, 1, 1)}#1", SLUG, 1, 1, (1, 2, 2000, 4000),
                        ((1, 100, 900), (2, 900, 1900), (1, 2100, 2900), (2, 2900, 3900)),
                        0, 70000, "e" * 64,
                        ItemReference(("a", "b"), (0, 1), REFERENCE, OFFSETS))
    pad = round(0.3 * 16000)
    assert qp.excerpt(item, 6) == (2100 * 16 - pad, 3900 * 16 + pad)


def test_an_item_read_from_the_decodes_has_no_excerpt():
    item = qp.PilotItem(f"{audio_filename(SLUG, 1, 1)}#0", SLUG, 1, 1, (1, 2, 0, 2000), None,
                        0, 32000, "e" * 64,
                        ItemReference(("a", "b"), (0, 1), REFERENCE, OFFSETS))
    with pytest.raises(ValueError, match="no word timings"):
        qp.excerpt(item, 6)


def test_every_decoded_recording_is_registered_once():
    line = {"surah_ayah": "1:1", "mp3_sha256": "e" * 64}
    rows = qp.qud_exposures({SLUG: {"a#0": line, "a#1": line}, qp.PILOT[1]: {}})
    assert [(r.slug, r.surah_ayah, r.mp3_sha256) for r in rows] == [(SLUG, "1:1", "e" * 64)]
    assert rows[0].qud_revision == qp.QUD_REVISION


# --- through the pipeline (review round 2, #149) ------------------------------------------


class FakeHarness:
    """A harness that records each request and grades each requested word: the first
    correct, the second still pending (never graded), the last minor for a ن→ل mismatch."""

    def __init__(self, quran_db: Path):
        self.quran_db = quran_db
        self.requests: list[dict] = []

    def run(self, requests):
        self.requests += requests
        results = []
        for r in requests:
            words = r["report_words"]
            final = [{"word": w, "quality": "correct", "errors": []} for w in words]
            final[1]["quality"] = "pending"
            final[-1] = {"word": words[-1], "quality": "minor", "errors": [
                {"kind": {"type": "mismatch", "expected": "ن", "heard": "ل"}, "group_index": 0}]}
            results += [{"item": r["item"], "scoring": s["name"], "final": final, "letters": [], "checks": []}
                        for s in r["scorings"]]
        return {"protocol_version": 3}, results


def _real_item(key: str):
    """A committed pilot item rebuilt as the pipeline builds it: its canonical words, realized
    reference and decodes."""
    from tadabur.waqf_segments import _uthmani_words, hafs_segment_reference

    slug = key.removeprefix("qud_").rsplit("_", 2)[0]
    decodes = {m: {key: qp.read_decodes(slug, m)[key]} for m in qp.MODELS}
    line = decodes["base"][key]
    surah, ayah = map(int, line["surah_ayah"].split(":"))
    canonical = _uthmani_words(line["surah_ayah"])
    reference = qp.item_reference(line["segment"], canonical, hafs_segment_reference())
    item = qp.PilotItem(key, slug, surah, ayah, tuple(line["segment"]), None,
                        line["start_sample"], line["end_sample"], line["mp3_sha256"],
                        reference)
    return item, decodes


@pytest.mark.skipif(not QURAN_DB.exists(), reason="data/quran.db is not built here")
def test_the_app_outcome_requests_and_grades_an_items_own_canonical_words():
    item, decodes = _real_item("qud_abdul_hamid_ghraio_2026_yt_002_061.mp3#2")
    assert item.reference.word_indices == tuple(range(30, 36))  # canonical words 31-36
    harness = FakeHarness(QURAN_DB)
    out = qp.app_outcome([item], decodes, harness)
    assert {(r["start_word"], tuple(r["report_words"])) for r in harness.requests} == \
        {(31, (31, 32, 33, 34, 35, 36))}
    view = out["h448"]["shipped_default"]
    assert (view["words"], view["graded"], view["flagged"]) == (6, 5, 1)
    assert view["substitutions"] == [{"cause": "other_consonant", "substitution": "ن→ل",
                                      "words": 1}]


@pytest.mark.skipif(not QURAN_DB.exists(), reason="data/quran.db is not built here")
def test_a_per_mushaf_rate_divides_by_the_graded_words():
    item, decodes = _real_item("qud_abdul_hamid_ghraio_2026_yt_002_061.mp3#2")
    view = qp.app_outcome([item], decodes, FakeHarness(QURAN_DB))["base"]["allowances_off"]
    assert view["per_1000"] == pytest.approx(1000 / 5)  # one flag of five graded, not six words
    assert view["per_mushaf"][item.slug]["per_1000"] == pytest.approx(1000 / 5)


def test_build_registers_a_decoded_recording_that_yields_no_item(tmp_path, monkeypatch):
    from tadabur import exposure

    item = _item()
    lines = {m: {item.key: {"surah_ayah": "1:1", "mp3_sha256": "e" * 64, "spans": REFERENCE,
                            "stream_b0": REFERENCE, "checks": [{"hop": REFERENCE}]},
                 "qud_x_090_008.mp3#0": {"surah_ayah": "90:8", "mp3_sha256": "f" * 64}}
             for m in qp.MODELS}
    decodes = {m: {item.key: {k: v for k, v in lines[m][item.key].items()
                              if k in ("spans", "stream_b0", "checks")}} for m in qp.MODELS}
    pilot = qp.PilotBuild([item], decodes, {
        slug: {"unmapped_ayat": [], "phonetizer_unsupported": ["qud_x_090_008.mp3#0"],
               "repeated_words_ayat": 0} for slug in qp.PILOT})
    written = {}
    monkeypatch.setattr(qp, "load_pilot", lambda: pilot)
    monkeypatch.setattr(qp, "read_decodes",
                        lambda slug, model: lines[model] if slug == SLUG else {})
    monkeypatch.setattr(qp, "SITES_DIR", tmp_path / "sites")
    monkeypatch.setattr(qp, "WORKLIST_PATH", tmp_path / "worklist.jsonl")
    monkeypatch.setattr(exposure, "write_qud_use",
                        lambda use, rows, directory=None: written.update({use: list(rows)}))
    qp.build(workers=1)
    registered = {(r.surah_ayah, r.mp3_sha256) for r in written[exposure.QUD_CORRECT_RECITATION]}
    assert registered == {("1:1", "e" * 64), ("90:8", "f" * 64)}


def test_the_doc_compares_with_the_explained_excluded_device_rates_by_protocol():
    from training.qud_pilot_doc import render

    report = json.loads(qp.REPORT_PATH.read_text(encoding="utf-8"))
    report["device_logs"] = qp.device_log_rates()  # read from #151's report, as `app` does
    doc = render(report)
    header = next(line for line in doc.splitlines() if line.startswith("| model | scoring |"))
    assert "device, all eras" in header and "device, 1 s hop" in header
    rows = [line for line in doc.splitlines() if line.startswith("| base | ")]
    shipped = next(r for r in rows if "| shipped_default |" in r)
    off = next(r for r in rows if "| allowances_off |" in r)
    assert "| 17.1 (35 of 2042) | 10.1 (15 of 1485) |" in shipped
    assert "| 22.0 (45 of 2042) | 16.2 (24 of 1485) |" in off
    assert "110.6" not in shipped and "115.0" not in off  # every graded word: diagnostic only
    assert "Diagnostic: the device sessions with every graded word" in doc


def test_the_doc_discloses_what_the_fingerprint_can_miss():
    from training.qud_pilot_doc import render

    doc = render(json.loads(qp.REPORT_PATH.read_text(encoding="utf-8")))
    assert "no overlap detected under this screen, not proven absence" in doc
    assert "`ahmed_nuayna_qdc`" in doc and "0.4365" in doc and "not retuned" in doc


def test_the_committed_doc_is_what_the_renderer_writes():
    from training.qud_pilot_doc import render

    report = json.loads(qp.REPORT_PATH.read_text(encoding="utf-8"))
    assert qp.DOC_PATH.read_text(encoding="utf-8") == render(report)


# --- QUD's outputs regenerate byte-identically through the shared path (#156) -------------

SLICE_ROWS = Path(__file__).parent.parent / "tadabur" / "fixtures" / "qud_pilot_slice_rows.json"


def test_qud_s_exposure_use_regenerates_byte_identically(tmp_path):
    from tadabur.exposure import EXPOSURE_DIR, QUD_CORRECT_RECITATION, write_qud_use

    write_qud_use(QUD_CORRECT_RECITATION, qp.qud_exposures(
        {slug: qp.read_decodes(slug, "base") for slug in qp.PILOT}), tmp_path)
    name = f"{QUD_CORRECT_RECITATION}.qud.jsonl"
    assert (tmp_path / name).read_bytes() == (EXPOSURE_DIR / name).read_bytes()


def test_qud_s_sites_and_worklist_regenerate_byte_identically_on_a_slice():
    """Six pilot ayat (their QUD metadata in a fixture; the full build reads it from the Hub)
    rebuilt through training.external_corpus: each worklist row is the committed line, byte for
    byte, and each truth site the committed site, its census over the whole mushaf aside."""
    from dataclasses import asdict

    from tadabur.truth_sites import load_truth_sites
    from tadabur.waqf_segments import _uthmani_words, hafs_segment_reference
    from training.carrier_windowing import site_rows

    records = json.loads(SLICE_ROWS.read_text(encoding="utf-8"))
    reference_of = hafs_segment_reference()
    items, decodes = [], {m: {} for m in qp.MODELS}
    for slug in qp.PILOT:
        rows = [QudRow(**{**r, "segments": tuple(map(tuple, r["segments"])),
                          "word_timestamps": tuple(map(tuple, r["word_timestamps"]))})
                for r in records if r["slug"] == slug]
        mushaf = {m: qp.read_decodes(slug, m) for m in qp.MODELS}
        built, left_out = qp.build_items(slug, rows, mushaf["base"], _uthmani_words, reference_of)
        assert not left_out["unmapped_ayat"]
        items += built
        for m in qp.MODELS:
            decodes[m].update({i.key: mushaf[m][i.key] for i in built})
    assert len({i.surah_ayah for i in items}) == 5  # 1:7 in both mushafs
    by_place = {(i.audio_filename, i.start_sample): i for i in items}
    rows = site_rows([ec.clip_of(i, decodes) for i in items], workers=1)

    keys = {i.key for i in items}
    committed = [line for line in qp.WORKLIST_PATH.read_text(encoding="utf-8").splitlines()
                 if json.loads(line)["item"] in keys]
    work = [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in qp.worklist(rows, by_place)]
    assert work and work == committed

    def without_census(site):
        return {k: v for k, v in asdict(site).items() if k != "stratum_population"}

    for slug in qp.PILOT:
        mine = [r for r in rows if by_place[(r.site.audio_filename, r.site.start_sample)].slug == slug]
        regenerated = [without_census(s) for s in qp.truth_sites(mine, by_place)]
        places = {(s["audio_filename"], s["start_sample"]) for s in regenerated}
        expected = [without_census(s) for s in load_truth_sites(qp.SITES_DIR / f"{slug}.jsonl.gz")
                    if (s.audio_filename, s.start_sample) in places]
        assert regenerated == expected


#: The full regeneration reads QUD's metadata from the Hub and grades every item through the
#: Muraja harness (about 50 minutes), so it runs only when asked:
#: ``HIFZGUIDE_FULL_REGENERATION=1 MURAJA_HARNESS_DIR=<a protocol-3 harness> pytest -k every_qud``.
FULL_REGENERATION = os.environ.get("HIFZGUIDE_FULL_REGENERATION") == "1"


# --- the pre-claim's read: the committed decodes, no Hub ------------------------------------


def _unread_hub(monkeypatch) -> None:
    """QUD's gated metadata and its viewer raise: a readout must need neither."""
    from tadabur import qud_source

    def unread(*args, **kwargs):
        raise AssertionError("the pilot read QUD's gated metadata")

    for name in ("parquet_table", "mushaf_metadata", "iter_mushaf_rows", "viewer_row",
                 "pinned_row"):
        monkeypatch.setattr(qud_source, name, unread)
    monkeypatch.setattr(qp, "mushaf_metadata", unread)


def test_the_pilot_reads_the_committed_decodes_and_never_the_hub(monkeypatch):
    """G1's items come from the decodes, each line carrying its ayah, segment and checksum,
    so the loader works with no network and opens no QUD metadata."""
    import socket

    from tadabur.waqf_segments import _uthmani_words, hafs_segment_reference

    _unread_hub(monkeypatch)

    def no_network(*args, **kwargs):
        raise AssertionError("the pilot read the network")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)

    def read_decodes(slug, model):
        return {f"qud_{slug}_001_001.mp3#0": {
            "key": f"qud_{slug}_001_001.mp3#0", "audio_filename": f"qud_{slug}_001_001.mp3",
            "mp3_sha256": "e" * 64, "surah_ayah": "1:1", "segment_index": 0,
            "segment": [1, 1, 0, 900], "start_sample": 0, "end_sample": 14400,
            "spans": "x", "stream_b0": "x", "checks": []}}

    monkeypatch.setattr(qp, "read_decodes", read_decodes)
    pilot = qp.committed_pilot()
    assert [(i.slug, i.surah_ayah, i.segment, i.start_sample, i.end_sample)
            for i in pilot.items] == [(slug, "1:1", (1, 1, 0, 900), 0, 14400)
                                      for slug in qp.PILOT]
    (first_word,) = _uthmani_words("1:1")[:1]
    assert pilot.items[0].reference.reference == hafs_segment_reference()([first_word])[0]
    assert pilot.items[0].audio_filename == f"qud_{qp.PILOT[0]}_001_001.mp3"
    assert set(pilot.decodes) == set(qp.MODELS)
    assert all(len(lines) == len(qp.PILOT) for lines in pilot.decodes.values())


@pytest.mark.archive("qud pilot, finished (#144)")
def test_the_committed_items_are_the_ones_the_build_recorded(monkeypatch):
    """Every pilot mushaf's items read from the decodes are what the build recorded: the
    report's counts, hours and phonetizer exclusions; every truth site's and worklist row's
    whole reference; and the carrier census per mushaf and pooled. A parity pass over both
    mushafs' 20,368 items, so it is archived (it re-derives the report's class and direction
    tables)."""
    from collections import Counter

    from tadabur.truth_sites import load_truth_sites
    from training.carrier_windowing import site_rows

    _unread_hub(monkeypatch)
    pilot = qp.committed_pilot()
    report = json.loads(qp.REPORT_PATH.read_text(encoding="utf-8"))
    work = [json.loads(line) for line in
            qp.WORKLIST_PATH.read_text(encoding="utf-8").splitlines()]
    rows = site_rows([ec.clip_of(i, pilot.decodes) for i in pilot.items], workers=1)
    by_place = {(i.audio_filename, i.start_sample): i for i in pilot.items}
    carriers = {ec.carrier_key(r): r for r in rows}

    def of(slug: str) -> list:
        return [r for r in rows
                if by_place[(r.site.audio_filename, r.site.start_sample)].slug == slug]

    for slug in qp.PILOT:
        items = [i for i in pilot.items if i.slug == slug]
        entry = report["items"][slug]
        assert (len(items), len({i.surah_ayah for i in items})) == (entry["items"], entry["ayat"])
        assert round(sum(i.end_sample - i.start_sample for i in items)
                     / TARGET_SAMPLE_RATE / 3600, 2) == entry["hours"]
        # The one field the decodes cannot carry is QUD's recited text, which only decides
        # whether an ayah is unmapped. Neither pilot mushaf has one, so nothing else is out.
        assert entry["unmapped_ayat_list"] == []
        assert sorted(set(qp.read_decodes(slug, "base")) - {i.key for i in items}) == \
            sorted(entry["phonetizer_unsupported_list"])
        reference = {i.key: i.reference.reference for i in items}
        for site in load_truth_sites(qp.SITES_DIR / f"{slug}.jsonl.gz"):
            item = by_place[(site.audio_filename, site.start_sample)]
            assert reference[item.key] == site.reference
        assert all(reference[row["item"]] == row["reference"]
                   for row in work if row["slug"] == slug)
        assert dict(Counter(ec.classify(r) for key, r in carriers.items()
                            if by_place[key[:2]].slug == slug)) == report["classes"][slug]
        assert ec.direction_counts(of(slug)) == report["directions"][slug]
    assert ec.direction_counts(rows) == report["directions"]["pooled"]


@pytest.mark.skipif(not FULL_REGENERATION, reason="set HIFZGUIDE_FULL_REGENERATION=1 (slow, "
                    "needs the Hub and the Muraja harness)")
def test_every_qud_artifact_regenerates_byte_identically(tmp_path, monkeypatch):
    """QUD's build, app and doc through the shared path, every artifact compared byte for byte
    with the committed one: both mushafs' truth sites (census included), the worklist, the
    exposure use, report.json (classes, directions, rates, listening, the app aggregates and
    what they are set beside) and the doc. The report's ``models`` and ``compute`` come from the
    GPU box's merge and are carried over."""
    from tadabur import exposure
    from training.muraja_policy import require_harness
    from training.qud_pilot_doc import render

    use = f"{exposure.QUD_CORRECT_RECITATION}.qud.jsonl"
    committed = {
        **{f"{slug}.jsonl.gz": (qp.SITES_DIR / f"{slug}.jsonl.gz").read_bytes()
           for slug in qp.PILOT},
        "worklist.jsonl": qp.WORKLIST_PATH.read_bytes(),
        use: (exposure.EXPOSURE_DIR / use).read_bytes(),
    }
    report = json.loads(qp.REPORT_PATH.read_text(encoding="utf-8"))
    write = exposure.write_qud_use
    monkeypatch.setattr(qp, "SITES_DIR", tmp_path)
    monkeypatch.setattr(qp, "WORKLIST_PATH", tmp_path / "worklist.jsonl")
    monkeypatch.setattr(exposure, "write_qud_use",
                        lambda name, rows: write(name, rows, tmp_path))

    rebuilt = {k: report[k] for k in ("models", "compute")}
    rebuilt.update(qp.build(workers=os.cpu_count() or 1))
    pilot = qp.committed_pilot()
    rebuilt["app"] = ec.app_outcome(pilot.items, pilot.decodes, require_harness())
    rebuilt["tadabur_word_sample"] = ec.tadabur_word_sample()
    rebuilt["device_logs"] = ec.device_log_rates()

    for name, data in committed.items():
        assert (tmp_path / name).read_bytes() == data, name
    text = json.dumps(rebuilt, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    assert text == qp.REPORT_PATH.read_text(encoding="utf-8")
    # The doc is rendered from report.json as `doc` reads it (keys sorted), not the dict.
    assert render(json.loads(text)) == qp.DOC_PATH.read_text(encoding="utf-8")
