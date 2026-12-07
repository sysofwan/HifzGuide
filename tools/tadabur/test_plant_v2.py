"""Tests for the whole-vowel plant pilot (#379): v1's plants cropped the teacher's one 40 ms
CTC step and left most of the vowel in (0/116 pairs admitted); v2 crops the whole voiced run.

The interface these tests pin (``tadabur.plant_v2``):

* ``SALT`` (``"issue-379-plant-v2-v1"``), ``HOP`` (80 samples, 5 ms), the acoustic C2 sets
  ``VOICELESS_C2`` (tier 1) and ``BREATHY_C2`` (tier 2) and ``PLANT_SITTING_NOT_HAFS``;
* ``site_tier(reference, c1)``: 1, 2 or ``None`` for the plant site whose C1 is at ``c1``;
* ``find_voicing_run(x, lo, hi)``: the ``(start, end)`` samples of the voiced run inside
  ``[lo, hi)`` (periodicity and energy on a ``HOP`` grid), or ``None``;
* ``residual_voiced_samples(x, lo, hi)``: how many samples of ``[lo, hi)`` are voiced;
* ``excluded_reciters(item_ids, reciter_of)``: the reciters a set of ``not_hafs`` verdict
  ids excludes, plus ``PLANT_SITTING_NOT_HAFS``, and the ids that name no reciter;
* ``walk_pairs(clips, offsets, audio, excluded, count)``: the rank-ordered walk. It returns
  an object with ``pairs`` (v1's ``PlantPair``, ids ``vowel_run:...``, spans from the
  finder), ``renders`` (pair id -> role -> v1's ``PlantRender``), ``refused`` (a Counter by
  reason), ``walked_clips`` (file names, in walk order) and ``tier2_used``;
* ``gate_passes(plants_admitted, pairs_admitted, unnatural)``;
* ``read_items(path)`` (the v1 manifest checks) and ``main()`` with a ``generate`` command
  (``--timed --audio-dir --out-dir --words --verdicts --count``) writing ``plants.jsonl``,
  ``blind_check.jsonl``, ``words.json``, ``summary.json`` and ``audio/`` into ``--out-dir``.

Where the finder is checked against a known voicing onset or offset it is allowed two hops
(10 ms) of error. The recitations come from :mod:`tadabur.plant_v2_fixtures`, whose vowels
sound for 240 ms though the teacher emitted one 40 ms step of each.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tadabur import exclusions, plant_v2, planted_edits
from tadabur.listening_session import Verdict, read_verdicts, write_verdicts
from tadabur.owner_notes import HAFS, says
from tadabur.plant_sites import PlantPair
from tadabur.plant_v2_fixtures import (
    FATHA, ONE_SITE, THREE_SITES, VowelClip, hexdigest, reference_of, vowel_recitation,
)
from tadabur.planted_fixtures import TRAINED_SHARD
from tadabur.staged_audio import StagedClip
from tadabur.synthetic_edit_plan import DECOY, EDIT, rank
from tadabur.synthetic_edits import evaluation_reciters
from tadabur.truth_sites import audio_sha256, load_truth_sites
from tadabur.waveform_edits import FADE, PERIODIC

TOLERANCE = 2 * plant_v2.HOP
VOWEL = 3  # the reference index of the fatha after C1 in ONE_SITE (C1 is index 2)
C1 = 2


def _recitations(count: int, reference: str = ONE_SITE, first_reciter: int = 1,
                 prefix: str = "clip", **args) -> list[VowelClip]:
    """``count`` distinct recordings of ``reference`` by distinct reciters, at four pitches."""
    return [vowel_recitation(f"{prefix}{i}.wav", reference, first_reciter + i,
                             hz=(80, 100, 125, 160)[i % 4], seed=i + 1, **args)
            for i in range(count)]


def _walk(recitations: list[VowelClip], excluded=frozenset(), count: int = 20):
    offsets = {r.clip.audio_filename: (0, len(r.clip.reference)) for r in recitations}
    samples = {r.clip.audio_filename: r.samples for r in recitations}
    return plant_v2.walk_pairs([r.clip for r in recitations], offsets, samples.__getitem__,
                               excluded, count)


# --- the finder -------------------------------------------------------------------------------


def test_the_hop_is_five_milliseconds():
    assert plant_v2.HOP == 80


def test_the_finder_places_a_known_voicing_onset_and_offset():
    v = vowel_recitation("a.wav")
    onset, offset = v.vowels[VOWEL]
    start, end = plant_v2.find_voicing_run(v.samples, v.c1_end(C1), v.c2_end(C1))
    assert abs(start - onset) <= TOLERANCE
    assert abs(end - offset) <= TOLERANCE


@pytest.mark.parametrize("hz", [80, 100, 125, 160])
def test_the_finder_does_not_depend_on_the_pitch(hz):
    v = vowel_recitation("a.wav", hz=hz)
    onset, offset = v.vowels[VOWEL]
    start, end = plant_v2.find_voicing_run(v.samples, v.c1_end(C1), v.c2_end(C1))
    assert abs(start - onset) <= TOLERANCE and abs(end - offset) <= TOLERANCE


def test_loud_noise_is_not_voicing_so_periodicity_not_energy_decides():
    """The consonant noise is louder than the vowel: it is the periodicity that tells them
    apart."""
    v = vowel_recitation("a.wav")
    onset = v.vowels[VOWEL][0]
    assert plant_v2.find_voicing_run(v.samples, v.c1_end(C1), onset - plant_v2.HOP) is None
    unvoiced = vowel_recitation("b.wav", voiced=False)
    assert plant_v2.find_voicing_run(unvoiced.samples, unvoiced.c1_end(C1),
                                     unvoiced.c2_end(C1)) is None


def test_silence_is_not_voicing():
    assert plant_v2.find_voicing_run(np.zeros(16000, dtype=np.float32), 0, 16000) is None


def test_a_faint_periodic_tail_is_not_voicing_so_energy_counts_too():
    """800 samples of the vowel's own tone at -43 dB follow it: a periodicity test alone
    would extend the run over them."""
    v = vowel_recitation("a.wav", tail=800)
    offset = v.vowels[VOWEL][1]
    start, end = plant_v2.find_voicing_run(v.samples, v.c1_end(C1), v.c2_end(C1))
    assert abs(end - offset) <= TOLERANCE


def test_the_run_stays_inside_the_window_it_is_asked_about():
    v = vowel_recitation("a.wav")
    onset, offset = v.vowels[VOWEL]
    lo, hi = onset + 800, offset - 800
    start, end = plant_v2.find_voicing_run(v.samples, lo, hi)
    assert lo <= start < end <= hi
    assert end - start >= (hi - lo) - 2 * plant_v2.HOP


# --- the residual-voicing metric --------------------------------------------------------------


def test_the_residual_is_the_voiced_duration_of_a_known_vowel():
    v = vowel_recitation("a.wav")
    onset, offset = v.vowels[VOWEL]
    residual = plant_v2.residual_voiced_samples(v.samples, v.c1_end(C1), v.c2_end(C1))
    assert abs(residual - (offset - onset)) <= TOLERANCE


def test_the_residual_is_zero_where_nothing_is_voiced():
    v = vowel_recitation("a.wav", tail=800)
    assert plant_v2.residual_voiced_samples(
        v.samples, v.c1_end(C1), v.vowels[VOWEL][0] - plant_v2.HOP) == 0
    assert plant_v2.residual_voiced_samples(np.zeros(8000, dtype=np.float32), 0, 8000) == 0


def test_a_plant_leaves_at_most_two_periods_voiced_and_its_decoy_keeps_half_the_vowel():
    """The plant's target is at most one period (reported, never a gate); the join's own
    crossfade is allowed two here. The decoy keeps ⌈n/2⌉ of the vowel's n periods."""
    (v,) = _recitations(1)
    walk = _walk([v])
    (pair,) = walk.pairs
    plant, decoy = walk.renders[pair.pair_id][EDIT], walk.renders[pair.pair_id][DECOY]
    p, run = plant.period, pair.end_sample - pair.start_sample

    def residual(rendered) -> int:
        shift = len(rendered.samples) - len(v.samples)
        return plant_v2.residual_voiced_samples(rendered.samples, v.c1_end(C1),
                                                v.c2_end(C1) + shift)

    assert residual(plant) <= 2 * p
    assert residual(decoy) >= 0.4 * run
    assert residual(decoy) > 3 * residual(plant)


# --- the renders ------------------------------------------------------------------------------


def test_the_plant_crops_the_whole_voiced_run_and_the_decoy_the_same_start_less():
    (v,) = _recitations(1)
    onset, offset = v.vowels[VOWEL]
    walk = _walk([v])
    (pair,) = walk.pairs
    assert abs(pair.start_sample - onset) <= TOLERANCE
    assert abs(pair.end_sample - offset) <= TOLERANCE
    plant, decoy = walk.renders[pair.pair_id][EDIT], walk.renders[pair.pair_id][DECOY]
    assert (plant.change.start_sample, plant.change.end_sample) == (
        pair.start_sample, pair.end_sample)
    assert decoy.change.start_sample == pair.start_sample
    assert pair.start_sample < decoy.change.end_sample < pair.end_sample
    assert plant.path == decoy.path == PERIODIC
    assert plant.period == decoy.period


@pytest.mark.parametrize("hz", [80, 100, 125, 160])
def test_both_crops_retime_the_same_span_at_every_pitch(hz):
    """v1's pair invariant (``_check_pair``): the plant and its decoy remove whole periods and
    retime the periods after the join by the same remainder. A run of ``n + 1/2`` periods
    rounds differently for the plant and for the decoy's shorter span, and a 5 ms hop makes
    that exact half common at 100 Hz (a 160-sample period): the pair must still hold it."""
    v = vowel_recitation("a.wav", hz=hz, seed=3)
    walk = _walk([v])
    (pair,) = walk.pairs
    retimed = {role: rendered.changed[1] - pair.start_sample + rendered.change.length_change
               for role, rendered in walk.renders[pair.pair_id].items()}
    assert len(set(retimed.values())) == 1


def test_the_pair_is_byte_equal_to_its_source_left_of_the_join():
    (v,) = _recitations(1)
    walk = _walk([v])
    (pair,) = walk.pairs
    left = pair.start_sample - FADE // 2
    for rendered in walk.renders[pair.pair_id].values():
        assert np.array_equal(rendered.samples[:left], v.samples[:left])


def test_a_pair_is_a_pair_of_the_v1_kind_with_its_own_ids_and_salt():
    (v,) = _recitations(1)
    (pair,) = _walk([v]).pairs
    assert isinstance(pair, PlantPair)
    assert pair.pair_id.startswith("vowel_run:")
    assert plant_v2.SALT == "issue-379-plant-v2-v1"
    assert plant_v2.SALT != planted_edits.SALT


# --- the site filter --------------------------------------------------------------------------


def test_the_acoustic_c2_sets_are_the_architects_and_not_the_tajweed_flag():
    assert plant_v2.VOICELESS_C2 == frozenset("تثخسشصفكطق")
    assert plant_v2.BREATHY_C2 == frozenset("حه")
    assert not plant_v2.VOICELESS_C2 & plant_v2.BREATHY_C2


def _tier(c1: str, c2: str) -> int | None:
    return plant_v2.site_tier(reference_of("ث", c1, c2), C1)


@pytest.mark.parametrize("c2", sorted("تثخسشصفكطق"))
def test_a_voiceless_c2_makes_a_tier_one_site(c2):
    assert _tier("ف" if c2 != "ف" else "س", c2) == 1


@pytest.mark.parametrize("c2", ["ح", "ه"])
def test_a_breathy_c2_makes_a_tier_two_site(c2):
    assert _tier("ف", c2) == 2


@pytest.mark.parametrize("c2", list("بجدذزضظرلمنوي") + ["ء", "ع", "غ"])
def test_a_voiced_c2_is_no_site(c2):
    assert _tier("ف", c2) is None


@pytest.mark.parametrize("c1", list("قطبجد") + list("لمنروي"))
def test_a_qalqala_or_sonorant_c1_is_no_site(c1):
    assert _tier(c1, "ت") is None


@pytest.mark.parametrize("c1", list("فكسحهءعتثخشصذزضظغ"))
def test_any_other_c1_is_a_site(c1):
    assert _tier(c1, "ت" if c1 != "ت" else "س") == 1


# --- reciter-level not_hafs exclusion ---------------------------------------------------------


def test_the_sitting_s_not_hafs_reciters_are_a_named_constant():
    assert plant_v2.PLANT_SITTING_NOT_HAFS == frozenset({32, 51, 78, 586})


PLANTED = Path(__file__).parent / "planted_edits"


@pytest.mark.skipif(not (PLANTED / "verdicts.jsonl").exists(),
                    reason="the #343 eval verdicts are committed by agent/plant-verdicts")
def test_the_constant_is_the_reciters_of_the_343_sittings_not_hafs_verdicts():
    denied = exclusions.not_hafs_ids(PLANTED / "verdicts.jsonl")
    verdicts = read_verdicts(PLANTED / "verdicts.jsonl")
    assert denied and all(says(verdicts[i].note, HAFS) is False for i in denied)
    audio = {site.site_id: site.audio_filename
             for site in load_truth_sites(PLANTED / "blind_check.jsonl")}
    reciter = {item["output"]["audio_filename"]: item["source"]["reciter_id"]
               for item in planted_edits.read_items()}
    assert {reciter[audio[i]] for i in denied} == plant_v2.PLANT_SITTING_NOT_HAFS


def test_a_not_hafs_id_names_its_reciter_by_the_registry_then_by_its_file_name():
    ids = [
        "new_audit:tadabur_spk0045_S42_A35_d5d748ae_000006.wav#1@35:shaddah",  # staged
        "new_audit:tadabur_spk9000_S1_A2_abcd1234_000001.wav#0@7:shaddah",  # not staged
    ]
    reciters, unresolved = plant_v2.excluded_reciters(
        ids, {"tadabur_spk0045_S42_A35_d5d748ae_000006.wav": 45})
    assert reciters == {45, 9000} | plant_v2.PLANT_SITTING_NOT_HAFS
    assert unresolved == []


def test_a_registry_reciter_wins_over_the_name():
    name = "tadabur_spk0100_S1_A2_abcd1234_000001.wav"
    reciters, _ = plant_v2.excluded_reciters([f"new_audit:{name}#0@7:shaddah"], {name: 101})
    assert 101 in reciters and 100 not in reciters


def test_an_id_that_names_no_reciter_is_reported_not_guessed():
    odd = "new_audit:6e872005df0ff52f3dff.take.wav#0@10:shaddah"
    reciters, unresolved = plant_v2.excluded_reciters([odd], {})
    assert reciters == plant_v2.PLANT_SITTING_NOT_HAFS
    assert unresolved == [odd]


def test_no_verdicts_still_exclude_the_sittings_reciters():
    assert plant_v2.excluded_reciters([], {}) == (plant_v2.PLANT_SITTING_NOT_HAFS, [])


# --- the rank-ordered walk --------------------------------------------------------------------


def test_the_walk_leaves_out_an_excluded_reciter_whole():
    recitations = _recitations(3, first_reciter=5)
    walk = _walk(recitations, excluded={6})
    assert {pair.reciter_id for pair in walk.pairs} == {5, 7}


def test_the_walk_takes_pairs_in_salted_rank_order():
    walk = _walk(_recitations(6))
    ranks = [rank(pair.pair_id, plant_v2.SALT) for pair in walk.pairs]
    assert len(ranks) == 6 and ranks == sorted(ranks)


def test_the_walk_is_a_nested_prefix():
    recitations = _recitations(8)
    assert _walk(recitations, count=3).pairs == _walk(recitations, count=5).pairs[:3]
    assert _walk(recitations, count=5).pairs == _walk(recitations, count=8).pairs[:5]


def test_the_walk_stops_at_the_count_and_lists_the_clips_it_walked():
    walk = _walk(_recitations(6), count=3)
    assert len(walk.pairs) == 3
    assert walk.walked_clips == [pair.audio_filename for pair in walk.pairs]


def test_one_pair_per_recording_the_rest_counted_as_cap():
    (v,) = _recitations(1, THREE_SITES)
    walk = _walk([v])
    assert len(walk.pairs) == 1
    assert walk.refused["cap"] >= 2


def test_a_copy_of_a_recording_under_another_name_is_not_a_second_pair():
    (v,) = _recitations(1)
    copy = dataclasses.replace(v.clip, audio_filename="copy.wav")
    walk = plant_v2.walk_pairs(
        [v.clip, copy], {v.clip.audio_filename: (0, len(ONE_SITE)), "copy.wav": (0, len(ONE_SITE))},
        lambda name: v.samples, frozenset(), 20)
    assert len(walk.pairs) == 1


def test_at_most_two_pairs_per_reciter_the_rest_counted_as_cap():
    recitations = [vowel_recitation(f"r{i}.wav", reciter=9, hz=100, seed=i) for i in range(3)]
    walk = _walk(recitations)
    assert len(walk.pairs) == 2
    assert walk.refused["cap"] == 1


def test_tier_two_pairs_rank_after_every_tier_one_pair_and_are_used_only_when_needed():
    tier_one = _recitations(5, prefix="a")
    tier_two = _recitations(5, reference_of("ث", "ف", "ح"), first_reciter=11, prefix="b")
    five = _walk(tier_one + tier_two, count=5)
    assert [plant_v2.site_tier(p.reference, p.reference_index) for p in five.pairs] == [1] * 5
    assert not five.tier2_used
    seven = _walk(tier_one + tier_two, count=7)
    assert [plant_v2.site_tier(p.reference, p.reference_index) for p in seven.pairs] == (
        [1] * 5 + [2] * 2)
    assert seven.pairs[:5] == five.pairs
    assert seven.tier2_used


def test_a_pair_the_finder_refuses_is_counted_and_the_walk_goes_on():
    recitations = _recitations(3) + [
        vowel_recitation("noise.wav", reciter=40, voiced=False, seed=9)]
    walk = _walk(recitations)
    assert len(walk.pairs) == 3
    assert walk.refused["no_voicing_run"] == 1
    assert set(walk.refused) <= {"no_voicing_run", "not_periodic", "too_few_periods",
                                 "does_not_fit", "cap"}


def test_a_site_whose_c2_the_teacher_did_not_anchor_is_no_pair():
    v = vowel_recitation("a.wav")
    unanchored = dataclasses.replace(
        v.clip, anchors={i: j for i, j in v.clip.anchors.items() if i != C1 + 2})
    walk = plant_v2.walk_pairs([unanchored], {"a.wav": (0, len(ONE_SITE))},
                               lambda name: v.samples, frozenset(), 20)
    assert walk.pairs == []


# --- the gate ---------------------------------------------------------------------------------


@pytest.mark.parametrize("plants, pairs, unnatural, passes", [
    (14, 12, 2, True), (20, 20, 0, True),
    (13, 12, 2, False), (14, 11, 2, False), (14, 12, 3, False), (0, 0, 0, False),
])
def test_the_gate_is_14_plants_12_pairs_and_at_most_2_unnatural(plants, pairs, unnatural,
                                                                 passes):
    assert plant_v2.gate_passes(plants, pairs, unnatural) is passes


# --- generation -------------------------------------------------------------------------------


def _free_reciter() -> int:
    return max(evaluation_reciters(), default=0) + 1


def _stage(tmp_path, monkeypatch, reciters: list[int], reference: str = ONE_SITE):
    """Stage one recording per reciter: its WAV, the registry, the timed-clip file and the
    words file the commands read."""
    audio = tmp_path / "audio"
    audio.mkdir()
    registry, timed = {}, {}
    for i, reciter in enumerate(reciters):
        name = f"tadabur_spk{reciter:04d}_S2_A2_{i:08x}_000000.wav"
        v = vowel_recitation(name, reference, reciter, hz=(80, 100, 125, 160)[i % 4], seed=i + 1)
        sf.write(audio / name, v.samples, 16000, subtype="PCM_16")
        registry[name] = StagedClip(name, TRAINED_SHARD, i + 1, reciter, "2:2",
                                    sf.info(audio / name).frames, audio_sha256(audio / name),
                                    ("synthetic_edit",))
        timed[name] = {"reference": reference, "steps": v.steps}
    timed_path = tmp_path / "timed.json"
    timed_path.write_text(json.dumps({"clips": timed}), encoding="utf-8")
    words = tmp_path / "words.json"
    words.write_text(json.dumps({"ayahs": {"2:2": {
        "reference": reference, "word_offsets": [0, len(reference)]}}}), encoding="utf-8")
    for module in (plant_v2, planted_edits):
        monkeypatch.setattr(module, "load_staged_clips", lambda: registry)
    return registry, timed_path, words, audio


def _generate(tmp_path, monkeypatch, name: str, timed, words, audio, verdicts, count: int = 3):
    out = tmp_path / name
    monkeypatch.setattr("sys.argv", [
        "plant_v2", "generate", "--timed", str(timed), "--audio-dir", str(audio),
        "--out-dir", str(out), "--words", str(words), "--verdicts", str(verdicts),
        "--count", str(count)])
    plant_v2.main()
    return out


def _empty_verdicts(tmp_path) -> Path:
    path = tmp_path / "verdicts.jsonl"
    write_verdicts({}, path)
    return path


def _read(out: Path, name: str) -> list[dict]:
    return [json.loads(line) for line in (out / name).read_text(encoding="utf-8").splitlines()]


def test_generate_writes_a_checked_manifest_worklist_words_summary_and_audio(
        tmp_path, monkeypatch):
    base = _free_reciter()
    _, timed, words, audio = _stage(tmp_path, monkeypatch, [base + i for i in range(5)])
    out = _generate(tmp_path, monkeypatch, "out", timed, words, audio,
                    _empty_verdicts(tmp_path), count=4)

    items = plant_v2.read_items(out / "plants.jsonl")
    assert len(items) == 8 and {item["split"] for item in items} == {"train"}
    assert {item["role"] for item in items} == {EDIT, DECOY}
    assert all(item["pair_id"].startswith("vowel_run:") for item in items)
    for item in items:
        path = out / "audio" / item["output"]["audio_filename"]
        assert audio_sha256(path) == item["output"]["audio_sha256"]
        assert item["output"]["audio_filename"] != planted_edits.output_filename(
            item["item_id"])
    sites = load_truth_sites(out / "blind_check.jsonl")
    assert {site.audio_filename for site in sites} == {
        item["output"]["audio_filename"] for item in items}
    assert {site.heard for site in sites} == {"pending"}
    names = {item["source"]["audio_filename"] for item in items}
    assert not any(name in site.site_id or name in site.audio_filename
                   for site in sites for name in names)
    assert json.loads((out / "words.json").read_text(encoding="utf-8"))["ayahs"] == {
        "2:2": {"reference": ONE_SITE, "word_offsets": [0, len(ONE_SITE)]}}


def test_a_plant_and_its_decoy_are_as_many_items_apart_as_there_are_pairs(
        tmp_path, monkeypatch):
    base = _free_reciter()
    _, timed, words, audio = _stage(tmp_path, monkeypatch, [base + i for i in range(5)])
    out = _generate(tmp_path, monkeypatch, "out", timed, words, audio,
                    _empty_verdicts(tmp_path), count=4)
    items = {item["output"]["audio_filename"]: item for item in _read(out, "plants.jsonl")}
    order = [site.audio_filename for site in load_truth_sites(out / "blind_check.jsonl")]
    for position, name in enumerate(order):
        partner = [other for other in order
                   if items[other]["pair_id"] == items[name]["pair_id"] and other != name]
        assert abs(order.index(partner[0]) - position) == 4


def test_the_summary_reports_the_walk_the_exclusions_and_each_renders_residual_voicing(
        tmp_path, monkeypatch):
    base = _free_reciter()
    _, timed, words, audio = _stage(tmp_path, monkeypatch, [base + i for i in range(5)])
    out = _generate(tmp_path, monkeypatch, "out", timed, words, audio,
                    _empty_verdicts(tmp_path), count=4)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    items = _read(out, "plants.jsonl")
    assert summary["salt"] == plant_v2.SALT and summary["pairs"] == 4
    assert summary["tier2_used"] is False
    assert len(summary["walked_clips"]) == 4
    assert set(summary["walked_clips"]) == {item["source"]["audio_filename"]
                                            for item in items}
    assert summary["excluded_reciters"] == sorted(plant_v2.PLANT_SITTING_NOT_HAFS)
    assert summary["unresolved_not_hafs_ids"] == []
    residual = summary["residual_voiced"]
    assert set(residual) == {item["item_id"] for item in items}
    assert all(set(entry) == {"samples", "periods"} for entry in residual.values())
    for item in items:
        if item["role"] == EDIT:
            decoy = residual[item["item_id"].replace(f":{EDIT}", f":{DECOY}")]
            assert residual[item["item_id"]]["samples"] < decoy["samples"]


def test_two_generate_runs_are_byte_identical(tmp_path, monkeypatch):
    base = _free_reciter()
    _, timed, words, audio = _stage(tmp_path, monkeypatch, [base + i for i in range(5)])
    verdicts = _empty_verdicts(tmp_path)
    first = _generate(tmp_path, monkeypatch, "one", timed, words, audio, verdicts)
    second = _generate(tmp_path, monkeypatch, "two", timed, words, audio, verdicts)
    files = sorted(path.relative_to(first) for path in first.rglob("*") if path.is_file())
    assert files == sorted(path.relative_to(second) for path in second.rglob("*")
                           if path.is_file())
    assert any(path.suffix == ".wav" for path in files) and len(files) >= 4 + 6
    for path in files:
        assert (first / path).read_bytes() == (second / path).read_bytes(), path


def test_generate_excludes_a_not_hafs_reciter_and_records_who_and_what_it_could_not_place(
        tmp_path, monkeypatch):
    base = _free_reciter()
    reciters = [base, base + 1, base + 2, base + 3, 586, base + 5]
    registry, timed, words, audio = _stage(tmp_path, monkeypatch, reciters)
    denied = next(name for name, clip in registry.items() if clip.reciter_id == base + 1)
    verdicts = tmp_path / "verdicts.jsonl"
    odd = "new_audit:6e872005df0ff52f3dff.take.wav#0@10:shaddah"
    write_verdicts({
        f"new_audit:{denied}#0@7:shaddah": Verdict(f"new_audit:{denied}#0@7:shaddah",
                                                   "held", "Not hafs"),
        odd: Verdict(odd, "held", "may not be hafs"),
        "new_audit:tadabur_spk9000_S1_A2_abcd1234_000001.wav#0@7:shaddah": Verdict(
            "new_audit:tadabur_spk9000_S1_A2_abcd1234_000001.wav#0@7:shaddah", "held",
            "Not hafs"),
        "new_audit:kept.wav#0@1:shaddah": Verdict("new_audit:kept.wav#0@1:shaddah", "held",
                                                  "fine recitation"),
    }, verdicts)
    out = _generate(tmp_path, monkeypatch, "out", timed, words, audio, verdicts, count=20)

    items = _read(out, "plants.jsonl")
    assert {item["source"]["reciter_id"] for item in items} == {base, base + 2, base + 3,
                                                                base + 5}
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["excluded_reciters"] == sorted(
        {base + 1, 9000} | plant_v2.PLANT_SITTING_NOT_HAFS)
    assert summary["unresolved_not_hafs_ids"] == [odd]


def test_read_items_refuses_a_manifest_that_breaks_a_pair_invariant(tmp_path, monkeypatch):
    base = _free_reciter()
    _, timed, words, audio = _stage(tmp_path, monkeypatch, [base + i for i in range(4)])
    out = _generate(tmp_path, monkeypatch, "out", timed, words, audio,
                    _empty_verdicts(tmp_path))
    items = _read(out, "plants.jsonl")
    plant_v2.read_items(out / "plants.jsonl")
    for item in items:
        if item["role"] == EDIT:
            item["label"] = "unchanged"
            break
    tampered = tmp_path / "tampered.jsonl"
    tampered.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
                                for item in items), encoding="utf-8")
    with pytest.raises(ValueError):
        plant_v2.read_items(tampered)
