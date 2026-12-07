"""Tests for the eval sitting's admission of the planted pairs (#343).

Ruling 5 (owner-confirmed 2026-12-05): a plant is admitted when the owner heard ``sukun``
and natural is not ``unnatural``; a decoy when it heard the prescribed haraka and natural is
not ``unnatural``; ``unclear`` admits neither; a pair only when both items are. A rejected
item is counted, never relabelled. The committed verdicts and the committed ``admission.json``
are checked to agree.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

import pytest

from tadabur.listening_session import Verdict, read_verdicts
from tadabur.planted_edits import EVAL, PLANTED_EDITS_DIR, TRAIN, WORKLIST_PATH
from tadabur.planted_edits_admission import (
    ADMISSION_PATH,
    REASONS,
    VERDICTS_PATH,
    admission,
    judged_items,
    main,
    read_admission,
)
from tadabur.planted_fixtures import hexdigest
from tadabur.synthetic_edit_plan import DECOY, EDIT
from tadabur.truth_sites import (
    HARAKA_CHARS,
    PENDING,
    SUKUN,
    UNCLEAR,
    TruthSite,
    load_truth_sites,
)

#: A reference whose sites prescribe all three harakat: C1 at 2 (damma), 4 (kasra), 6 (fatha).
REFERENCE = "لِمُنِكَتَبَرَدَ"
FATHA, KASRA, DAMMA = 6, 4, 2
SHA256SUMS_PATH = PLANTED_EDITS_DIR / "SHA256SUMS"


def _mark(reference: str, index: int) -> str:
    char = reference[index + 1]
    return next(name for name, value in HARAKA_CHARS.items() if value == char)


def _item(pair_id: str, role: str, name: str, index: int = FATHA,
          reference: str = REFERENCE, split: str = EVAL) -> dict:
    return {"pair_id": pair_id, "role": role, "split": split, "reference": reference,
            "reference_index": index,
            "output": {"audio_filename": name, "audio_sha256": hexdigest(name)}}


def _site(number: int, item: dict) -> TruthSite:
    mark = _mark(item["reference"], item["reference_index"])
    return TruthSite(
        site_id=f"synthetic_edit:{number:020x}", source="synthetic_edit",
        assumes_competent_reciter=False, audio_filename=item["output"]["audio_filename"],
        shard=5, start_sample=0, end_sample=16000,
        audio_sha256=item["output"]["audio_sha256"], surah_ayah="2:2",
        reference=item["reference"], reference_index=item["reference_index"], mark=mark,
        prescribed=mark, heard=PENDING, stratum="synthetic_edit:blind_check",
        stratum_population=2)


def _pair(number: int, index: int = FATHA, reference: str = REFERENCE,
          split: str = EVAL) -> tuple[list[dict], list[TruthSite]]:
    items = [_item(f"pair-{number}", role, f"pe_{number}{role}.take.wav", index,
                   reference, split) for role in (EDIT, DECOY)]
    return items, [_site(number * 2 + offset, item) for offset, item in enumerate(items)]


def _verdict(site: TruthSite, heard: str, natural: str = "natural") -> Verdict:
    return Verdict(site.site_id, heard, "", natural)


def _one_pair(plant_heard: str, plant_natural: str, decoy_heard: str,
              decoy_natural: str) -> dict:
    items, sites = _pair(1)
    verdicts = {sites[0].site_id: _verdict(sites[0], plant_heard, plant_natural),
                sites[1].site_id: _verdict(sites[1], decoy_heard, decoy_natural)}
    return admission(items, sites, verdicts)


# --- the item rules --------------------------------------------------------------------


@pytest.mark.parametrize(("heard", "natural", "admitted"), [
    (SUKUN, "natural", True),
    (SUKUN, "unclear", True),  # natural is not "unnatural"
    (SUKUN, "unnatural", False),
    ("fatha", "natural", False),
    (UNCLEAR, "natural", False),
])
def test_a_plant_is_admitted_when_sukun_is_heard_and_it_is_not_unnatural(
        heard, natural, admitted):
    record = _one_pair(heard, natural, "fatha", "natural")
    assert record["plants"]["admitted"] == admitted
    assert record["pairs"]["admitted"] == admitted


@pytest.mark.parametrize(("heard", "natural", "admitted"), [
    ("fatha", "natural", True),
    ("fatha", "unclear", True),
    ("fatha", "unnatural", False),
    ("kasra", "natural", False),
    ("damma", "natural", False),
    (SUKUN, "natural", False),
    (UNCLEAR, "natural", False),
])
def test_a_decoy_is_admitted_when_its_prescribed_haraka_is_heard_and_it_is_not_unnatural(
        heard, natural, admitted):
    record = _one_pair(SUKUN, "natural", heard, natural)
    assert record["decoys"]["admitted"] == admitted
    assert record["pairs"]["admitted"] == admitted


def test_unclear_admits_neither_item():
    record = _one_pair(UNCLEAR, "unclear", UNCLEAR, "unclear")
    assert (record["plants"]["admitted"], record["decoys"]["admitted"]) == (0, 0)
    assert record["pairs"]["admitted"] == 0
    assert record["plants"]["rejected"]["unclear"] == 1
    assert record["decoys"]["rejected"]["unclear"] == 1


def test_a_pair_is_admitted_only_when_both_items_are():
    assert _one_pair(SUKUN, "natural", "fatha", "natural")["pairs"]["admitted"] == 1
    assert _one_pair(SUKUN, "natural", "kasra", "natural")["pairs"]["admitted"] == 0
    assert _one_pair("fatha", "natural", "fatha", "natural")["pairs"]["admitted"] == 0


def test_rejection_reasons_are_counted_per_role():
    record = _one_pair("kasra", "natural", "fatha", "unnatural")
    assert record["plants"]["rejected"] == {"unclear": 0, "wrong_mark": 1, "unnatural": 0}
    assert record["decoys"]["rejected"] == {"unclear": 0, "wrong_mark": 0, "unnatural": 1}
    assert record["plants"]["admitted"] == 0 and record["decoys"]["admitted"] == 0


def test_a_pending_item_leaves_the_denominators():
    items, sites = _pair(1)
    verdicts = {sites[1].site_id: _verdict(sites[1], "fatha")}
    judged = judged_items(items, sites, verdicts)
    assert [item.answered for item in judged] == [False, True]
    assert judged[0].rejection() == PENDING
    record = admission(items, sites, verdicts)
    assert record["plants"] == {
        "heard": 0, "admitted": 0, "admission_rate": None, "pending": 1,
        "rejected": {reason: 0 for reason in REASONS}}
    assert record["pairs"]["heard"] == 0 and record["pairs"]["admission_rate"] is None


def test_a_stored_pending_verdict_is_unanswered_even_without_naturalness():
    items, sites = _pair(1)
    verdicts = {sites[0].site_id: Verdict(sites[0].site_id, PENDING)}
    record = admission(items, sites, verdicts)
    assert record["plants"]["pending"] == 1


# --- the per-haraka split --------------------------------------------------------------


def test_the_split_counts_each_harakas_pairs_and_items():
    items, sites = [], []
    verdicts = {}
    for number, (index, plant_heard, decoy_heard) in enumerate(
            [(FATHA, SUKUN, "fatha"), (KASRA, "fatha", "kasra"), (DAMMA, SUKUN, SUKUN)], 1):
        pair_items, pair_sites = _pair(number, index)
        items += pair_items
        sites += pair_sites
        verdicts[pair_sites[0].site_id] = _verdict(pair_sites[0], plant_heard)
        verdicts[pair_sites[1].site_id] = _verdict(pair_sites[1], decoy_heard)
    record = admission(items, sites, verdicts)
    by_haraka = record["by_haraka"]
    assert set(by_haraka) == {"fatha", "kasra", "damma"}
    assert (by_haraka["fatha"]["pairs"]["admitted"],
            by_haraka["kasra"]["pairs"]["admitted"],
            by_haraka["damma"]["pairs"]["admitted"]) == (1, 0, 0)
    assert by_haraka["damma"]["plants"]["admitted"] == 1
    assert by_haraka["damma"]["decoys"]["rejected"]["wrong_mark"] == 1
    assert by_haraka["kasra"]["plants"]["rejected"]["wrong_mark"] == 1


# --- the join --------------------------------------------------------------------------


def test_only_the_eval_half_is_read():
    eval_items, eval_sites = _pair(1)
    train_items, _ = _pair(2, split=TRAIN)
    record = admission(eval_items + train_items, eval_sites, {})
    assert record["pairs"]["pairs"] == 1


def test_a_site_without_its_eval_item_or_with_another_checksum_is_refused():
    items, sites = _pair(1)
    with pytest.raises(ValueError, match="no eval item renders"):
        admission(items[1:], sites, {})  # the plant item is gone
    with pytest.raises(ValueError, match="no eval item renders"):
        admission([{**items[0], "output": {**items[0]["output"], "audio_sha256": "b" * 64}},
                   items[1]], sites, {})


def test_a_verdict_for_an_unnamed_site_or_one_that_does_not_answer_both_questions_is_refused():
    items, sites = _pair(1)
    with pytest.raises(ValueError, match="does not name"):
        admission(items, sites, {"synthetic_edit:unknown": _verdict(sites[0], SUKUN)})
    with pytest.raises(ValueError, match="both questions"):
        admission(items, sites, {sites[0].site_id: Verdict(sites[0].site_id, SUKUN)})
    with pytest.raises(ValueError, match="both questions"):
        admission(items, sites, {sites[0].site_id: _verdict(sites[0], "held")})


def test_a_site_whose_reference_or_mark_is_not_its_manifest_is_refused():
    items, sites = _pair(1)
    with pytest.raises(ValueError, match="disagree"):
        admission(items, [dataclasses.replace(sites[0], reference="س" + REFERENCE[1:]),
                           sites[1]], {})
    with pytest.raises(ValueError, match="disagree"):
        admission(items, [dataclasses.replace(sites[0], reference_index=4), sites[1]], {})
    with pytest.raises(ValueError, match="not the reference's"):
        admission(items, [dataclasses.replace(sites[0], mark="kasra", prescribed="kasra"),
                           sites[1]], {})
    with pytest.raises(ValueError, match="prescribes"):
        admission(items, [dataclasses.replace(sites[0], prescribed="kasra"), sites[1]], {})


# --- the committed sitting -------------------------------------------------------------


def test_the_committed_verdicts_answer_every_committed_blind_check_site():
    verdicts = read_verdicts(VERDICTS_PATH)
    sites = load_truth_sites(WORKLIST_PATH)
    assert len(verdicts) == len(sites) == 232
    assert set(verdicts) == {site.site_id for site in sites}
    assert all(verdict.heard != PENDING for verdict in verdicts.values())


def test_the_committed_admission_is_reproduced_and_the_plant_rate_is_below_the_bar():
    record = read_admission()
    assert ADMISSION_PATH.read_text(encoding="utf-8") == json.dumps(
        record, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    assert record["verdicts_sha256"] == hashlib.sha256(VERDICTS_PATH.read_bytes()).hexdigest()
    assert record["pairs"] == {"pairs": 116, "heard": 116, "admitted": 0,
                               "admission_rate": 0.0}
    assert record["plants"]["admitted"] == 3
    assert record["decoys"]["admitted"] == 111
    assert record["plants"]["admission_rate"] < 0.9  # v1 is not training material


def test_main_rewrites_the_committed_record_byte_for_byte(tmp_path, monkeypatch):
    out = tmp_path / "admission.json"
    monkeypatch.setattr("sys.argv", ["planted_edits_admission", "--out", str(out)])
    main()
    assert out.read_bytes() == ADMISSION_PATH.read_bytes()


def test_the_committed_sha256sums_lists_every_judged_file_and_no_other():
    sums = dict(line.rstrip("\n").split("  ", 1)[::-1]
                for line in SHA256SUMS_PATH.read_text(encoding="utf-8").splitlines())
    sites = load_truth_sites(WORKLIST_PATH)
    assert sums == {site.audio_filename: site.audio_sha256 for site in sites}
