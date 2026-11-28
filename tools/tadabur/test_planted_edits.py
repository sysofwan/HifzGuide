"""Tests for planted dropped-vowel edits, their matched decoys and their split (#343).

A **plant** crops the whole emission of a short vowel (V1 of CV.CV) from real audio, so C1
is heard sakin: labelled ``sukun``. Its **decoy** crops the same vowel at the *same start
sample*, with the same crop, fade and single join, but only the first ⌊n/2⌋ of its n pitch
periods (plus the remainder past them, so both crops retime the same periods by the same
amount): the vowel is shortened, not removed, so the join is the same and the haraka is
still heard: labelled ``unchanged``. Both are rendered with the period estimated on the whole
vowel, and the plant must be at least 4 periods long, or the pair is refused and counted.

The waveform tests run on :mod:`tadabur.planted_fixtures` recitations, in which each
character is a tone burst of its own pitch, so "is the vowel still there" is read off the
samples.

A manifest item carries (``item_record``): ``item_id`` (``pair_id:role``), ``pair_id``,
``role``, ``split`` (``train`` / ``eval``), ``source`` (the staged clip's provenance),
``reference``, ``word_offsets``, ``reference_index`` (C1), ``label`` (``sukun`` or
``unchanged``), ``labelled_reference``, ``change`` (``kind``, ``start_sample``,
``end_sample``), ``length_change``, ``render`` (``path``, ``period_samples``,
``changed_start``, ``changed_end``) and ``output`` (``audio_filename``, ``num_samples``,
``audio_sha256``, ``peak``).
"""

from __future__ import annotations

import copy
import json
from collections import Counter

import numpy as np
import pytest

from tadabur import planted_edits
from tadabur.exposure import (
    PLANTED_EDIT_EVAL,
    PLANTED_EDIT_TRAIN,
    TRAINING_BARRED_USES,
    USES,
    Exposure,
    barred_recordings,
    load_registry,
    planted_edit_exposures,
    write_empty,
    write_use,
)
from tadabur.plant_sites import labelled_reference, plan_plants
from tadabur.planted_edits import (
    check_manifest,
    check_split,
    exposure_rows,
    output_filename,
    render_plant_pair,
    render_plant_pairs,
)
from tadabur.planted_fixtures import (
    FATHA, OFFSETS, REFERENCE, SITES, TRAINED_SHARD, UNSEEN_SHARD, hexdigest, plant_items,
    plant_pair, recitation, tone_level,
)
from tadabur.synthetic_edit_plan import CROP, DECOY, EDIT
from tadabur.synthetic_edits import Unusable
from tadabur.waveform_edits import FADE, PERIODIC

SITE = 6  # C1 of the pair the render tests use; its vowel is the clip's token 7


# --- the render -------------------------------------------------------------------------------


def test_a_plant_removes_the_whole_vowel_and_its_decoy_the_first_half_of_it_at_the_same_join():
    pair, x = plant_pair()
    rendered = render_plant_pair(pair, x)
    plant, decoy = rendered[EDIT], rendered[DECOY]
    start, length = pair.start_sample, pair.end_sample - pair.start_sample
    assert plant.path == decoy.path == PERIODIC
    p = plant.period
    assert p == decoy.period
    n = round(length / p)
    assert n >= 4
    assert len(x) - len(plant.samples) == length
    assert len(x) - len(decoy.samples) == (n // 2) * p
    assert plant.changed[0] == decoy.changed[0] == start
    # The samples before the join are the source's, the same in both: one join, one place.
    half = FADE // 2
    assert np.array_equal(plant.samples[:start - half], x[:start - half])
    assert np.array_equal(decoy.samples[:start - half], x[:start - half])
    # After the changed span each is the source, shifted by what it removed.
    for item, removed in ((plant, length), (decoy, (n // 2) * p)):
        end = item.changed[1]
        assert np.array_equal(item.samples[end - removed + half:], x[end + half:])


def test_the_plant_loses_the_vowels_tone_and_the_decoy_keeps_half_of_it():
    pair, x = plant_pair()
    vowel_at = (pair.start_sample, pair.start_sample + 1700)
    before = tone_level(x, *vowel_at, FATHA)
    rendered = render_plant_pair(pair, x)
    assert tone_level(rendered[EDIT].samples, *vowel_at, FATHA) < 0.1 * before
    assert tone_level(rendered[DECOY].samples, *vowel_at, FATHA) > 0.4 * before


def test_a_vowel_that_is_not_periodic_is_refused_for_it():
    pair, x = plant_pair(noise=FATHA)
    with pytest.raises(Unusable) as refused:
        render_plant_pair(pair, x)
    assert refused.value.reason == "not_periodic"


def test_a_vowel_of_fewer_than_four_periods_is_refused_for_it():
    pair, x = plant_pair(vowel_burst=500)  # 500 samples of 100 Hz: three periods
    with pytest.raises(Unusable) as refused:
        render_plant_pair(pair, x)
    assert refused.value.reason == "too_few_periods"


def test_a_four_period_vowel_is_rendered_by_both_roles_at_the_same_period():
    pair, x = plant_pair(vowel_burst=640)  # four periods of 160 samples
    rendered = render_plant_pair(pair, x)
    plant, decoy = rendered[EDIT], rendered[DECOY]
    assert plant.period == decoy.period == 160
    assert plant.path == decoy.path == PERIODIC
    removed = len(x) - len(decoy.samples)
    assert removed == 2 * 160  # the decoy keeps the other two periods


def test_the_decoy_keeps_the_vowels_remainder_so_both_crops_retime_the_same():
    pair, x = plant_pair(vowel_burst=1700)  # ten periods of 160 and a remainder of -60
    rendered = render_plant_pair(pair, x)
    plant, decoy = rendered[EDIT], rendered[DECOY]
    start, length = pair.start_sample, pair.end_sample - pair.start_sample
    p = plant.period
    periods = round(length / p)
    remainder = length - periods * p
    assert remainder != 0
    removed = len(x) - len(decoy.samples)
    assert removed == (periods // 2) * p + remainder
    # changed[1] - start is whole periods plus the retimed span in the source; what is left
    # is the same span of the source retimed in both, by the same remainder.
    assert (plant.changed[1] - start - length) == (decoy.changed[1] - start - removed)


def test_refused_pairs_are_counted_by_reason_and_never_dropped_silently():
    good, noisy, short = (recitation(name, **args) for name, args in (
        ("good.wav", {}), ("noisy.wav", {"noise": FATHA}), ("short.wav", {"vowel_burst": 500})))
    audio = {clip.audio_filename: x for clip, x in (good, noisy, short)}
    pairs = [p for clip, _ in (good, noisy, short) for p in plan_plants(clip, OFFSETS)]
    rendered, refused = render_plant_pairs(pairs, audio.__getitem__)
    assert refused == Counter({"not_periodic": len(SITES), "too_few_periods": len(SITES)})
    assert sorted(rendered) == sorted(p.pair_id for p in pairs if p.audio_filename == "good.wav")
    assert all(set(roles) == {EDIT, DECOY} for roles in rendered.values())


# --- the manifest -----------------------------------------------------------------------------


def _by_role(items):
    return {item["role"]: item for item in items}


def test_a_plant_is_labelled_sukun_and_its_decoy_unchanged_with_the_labelled_references():
    pair, _ = plant_pair()
    roles = _by_role(plant_items())
    assert roles[EDIT]["label"] == "sukun" and roles[DECOY]["label"] == "unchanged"
    assert roles[EDIT]["labelled_reference"] == labelled_reference(pair, EDIT)
    assert roles[DECOY]["labelled_reference"] == labelled_reference(pair, DECOY) == REFERENCE
    assert roles[EDIT]["labelled_reference"] == REFERENCE[:SITE + 1] + REFERENCE[SITE + 2:]
    for item in roles.values():
        assert item["reference"] == REFERENCE and item["reference_index"] == SITE
        assert item["word_offsets"] == OFFSETS
        assert item["item_id"] == f"{item['pair_id']}:{item['role']}"


def test_an_edit_and_its_decoy_share_the_splice_point_and_the_crop_and_the_decoy_is_shorter():
    plant, decoy = (_by_role(plant_items())[role] for role in (EDIT, DECOY))
    assert plant["change"]["kind"] == decoy["change"]["kind"] == CROP
    assert plant["change"]["start_sample"] == decoy["change"]["start_sample"]
    assert plant["render"]["path"] == decoy["render"]["path"] == PERIODIC
    assert plant["render"]["changed_start"] == decoy["render"]["changed_start"]
    assert plant["length_change"] < decoy["length_change"] < 0


def test_the_provenance_of_the_source_clip_is_recorded_whole():
    item = plant_items(reciter=9, shard=137)[0]
    assert item["source"] == {
        "audio_filename": "a.wav", "shard": 137, "row_index": 1, "reciter_id": 9,
        "surah_ayah": "2:2", "num_samples": len(REFERENCE) * 3200,
        "audio_sha256": hexdigest("a.wav")}
    assert item["split"] == "train"


def test_a_well_formed_manifest_passes_its_checks():
    check_manifest(plant_items("a.wav", site=2) + plant_items("b.wav", site=4, reciter=8))


def _set(path, value):
    """A mutation: set ``item[path[0]][path[1]]...`` on the item of one role."""
    def mutate(role, items):
        item = _by_role(items)[role]
        *parents, last = path
        for key in parents:
            item = item[key]
        item[last] = value
    return mutate


BROKEN = {
    "the labels are swapped": lambda items: (
        _set(["label"], "unchanged")(EDIT, items), _set(["label"], "sukun")(DECOY, items)),
    "the decoy is labelled sukun": lambda items: _set(["label"], "sukun")(DECOY, items),
    "the plant is labelled unchanged": lambda items: _set(["label"], "unchanged")(EDIT, items),
    "the decoy's reference drops the vowel": lambda items: _set(
        ["labelled_reference"], _by_role(items)[EDIT]["labelled_reference"])(DECOY, items),
    "the plant's reference is unchanged": lambda items: _set(
        ["labelled_reference"], REFERENCE)(EDIT, items),
    "the decoy is cropped at another sample": lambda items: _set(
        ["change", "start_sample"], _by_role(items)[DECOY]["change"]["start_sample"] + 640)(
            DECOY, items),
    "the decoy is another kind of change": lambda items: _set(
        ["change", "kind"], "splice")(DECOY, items),
    "the decoy was rendered another way": lambda items: _set(
        ["render", "path"], "aperiodic")(DECOY, items),
    "neither was rendered periodic": lambda items: (
        _set(["render", "path"], "aperiodic")(EDIT, items),
        _set(["render", "path"], "aperiodic")(DECOY, items)),
    "the decoy removes as much as the plant": lambda items: _set(
        ["length_change"], _by_role(items)[EDIT]["length_change"])(DECOY, items),
    "the decoy removes nothing": lambda items: _set(["length_change"], 0)(DECOY, items),
    "the decoy retimes another span after the join": lambda items: _set(
        ["render", "changed_end"],
        _by_role(items)[DECOY]["render"]["changed_end"] + 160)(DECOY, items),
    "C1 is no site": lambda items: [_set(["reference_index"], 3)(r, items) for r in (EDIT, DECOY)],
    "the id does not name its pair and role": lambda items: _set(
        ["item_id"], "other:edit")(EDIT, items),
    "the output is named after its pair": lambda items: _set(
        ["output", "audio_filename"], f"{_by_role(items)[EDIT]['pair_id']}.wav")(EDIT, items),
    "a pair is missing its decoy": lambda items: items.remove(_by_role(items)[DECOY]),
}


@pytest.mark.parametrize("mutate", BROKEN.values(), ids=BROKEN.keys())
def test_check_manifest_refuses_a_pair_that_breaks_an_invariant(mutate):
    items = copy.deepcopy(plant_items())
    mutate(items)
    with pytest.raises(ValueError):
        check_manifest(items)


def test_output_files_are_named_opaquely_and_apart_for_each_role():
    items = plant_items()
    names = [item["output"]["audio_filename"] for item in items]
    assert len(set(names)) == 2
    for item, name in zip(items, names):
        assert name == output_filename(item["item_id"]) and name.endswith(".wav")
        assert not any(word in name for word in ("edit", "decoy", "plant", "sukun"))


# --- the split --------------------------------------------------------------------------------


def _split_items():
    return (plant_items("train.wav", "train", reciter=7, shard=TRAINED_SHARD)
            + plant_items("eval.wav", "eval", reciter=9, shard=UNSEEN_SHARD))


def test_train_and_eval_plants_are_split_by_clip_and_reciter():
    check_split(_split_items())


@pytest.mark.parametrize("what, other", [
    ("a reciter on both sides", dict(reciter=7)),
    ("one recording on both sides, under another reciter id and file name",
     dict(sha=hexdigest("train.wav"))),
], ids=["reciter", "recording"])
def test_a_reciter_or_a_recording_on_both_sides_of_the_split_is_refused(what, other):
    args = {"reciter": 9, "shard": UNSEEN_SHARD, **other}
    with pytest.raises(ValueError):
        check_split(plant_items("train.wav", "train", reciter=7, shard=TRAINED_SHARD)
                    + plant_items("eval.wav", "eval", **args))


def test_a_clip_s_plant_and_decoy_are_never_split_apart():
    items = plant_items("train.wav", "train", reciter=7)
    items[0] = {**items[0], "split": "eval"}
    with pytest.raises(ValueError):
        check_split(items)


def test_the_eval_half_is_drawn_from_shards_h448_never_trained_on_and_the_train_half_is_not():
    with pytest.raises(ValueError):  # an eval plant on audio h448 trained on
        check_split(plant_items("train.wav", "train", reciter=7, shard=TRAINED_SHARD)
                    + plant_items("eval.wav", "eval", reciter=9, shard=TRAINED_SHARD))
    with pytest.raises(ValueError):  # a train plant on a held-out shard
        check_split(plant_items("train.wav", "train", reciter=7, shard=UNSEEN_SHARD)
                    + plant_items("eval.wav", "eval", reciter=9, shard=UNSEEN_SHARD))


# --- the exposure registry --------------------------------------------------------------------


def test_the_planted_uses_are_declared_and_only_the_eval_use_is_barred_from_training():
    assert (PLANTED_EDIT_TRAIN, PLANTED_EDIT_EVAL) == ("planted_edit.train", "planted_edit.eval")
    assert {PLANTED_EDIT_TRAIN, PLANTED_EDIT_EVAL} <= USES
    assert PLANTED_EDIT_EVAL in TRAINING_BARRED_USES
    assert PLANTED_EDIT_TRAIN not in TRAINING_BARRED_USES


def test_exposure_rows_list_each_source_clip_once_under_its_halfs_use():
    rows = exposure_rows(_split_items())
    assert rows == {
        PLANTED_EDIT_TRAIN: [dict(audio_filename="train.wav", shard=TRAINED_SHARD, row_index=1,
                                  reciter_id=7, start_sample=None, end_sample=None,
                                  audio_sha256=hexdigest("train.wav"))],
        PLANTED_EDIT_EVAL: [dict(audio_filename="eval.wav", shard=UNSEEN_SHARD, row_index=1,
                                 reciter_id=9, start_sample=None, end_sample=None,
                                 audio_sha256=hexdigest("eval.wav"))],
    }
    assert all(Exposure(**row) for use_rows in rows.values() for row in use_rows)


def _write_plants(tmp_path, items):
    """A run's manifest in ``tmp_path/run``, in the shape ``generate`` writes it: the
    registry reads it from its own directory, as the committed one sits beside this module."""
    run = tmp_path / "run"
    run.mkdir()
    path = run / "plants.jsonl"
    path.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in items),
                    encoding="utf-8")
    return path


def test_the_registry_derives_both_halves_from_the_committed_plant_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(planted_edits, "PLANTS_PATH", _write_plants(tmp_path, _split_items()))
    rows = planted_edit_exposures()
    assert {use: [row.audio_filename for row in use_rows] for use, use_rows in rows.items()} == {
        PLANTED_EDIT_TRAIN: ["train.wav"], PLANTED_EDIT_EVAL: ["eval.wav"]}
    # And the eval half's recording is what every training stream is barred from.
    for use, use_rows in rows.items():
        write_use(use, use_rows, tmp_path)
    for use in load_registry(tmp_path).missing():
        write_empty(use, tmp_path)
    assert barred_recordings(TRAINING_BARRED_USES, load_registry(tmp_path)) == {
        (UNSEEN_SHARD, 1): (PLANTED_EDIT_EVAL,)}


def test_before_the_run_the_registry_derives_both_halves_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(planted_edits, "PLANTS_PATH", tmp_path / "plants.jsonl")
    assert planted_edit_exposures() == {PLANTED_EDIT_TRAIN: [], PLANTED_EDIT_EVAL: []}
