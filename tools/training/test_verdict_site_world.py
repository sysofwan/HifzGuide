"""The synthetic confirm.1 decodes the verdict readout's computed rows are tested on (#348), checked
against the real engines so the readout tests can compare with the spec (the world's own rows).

Locked: later turns may add tests but never weaken or rewrite these. These tests do not call the
readout; they pass as written and keep the fixtures honest.
"""

from __future__ import annotations

from bisect import bisect_right

from tadabur import sukun_reference
from training import decoding, minimal_pairs, site_outcomes, x2_text_prior
from training import verdict_readout_world as world
from training.freeze_calc import _sukun_truth_site

WORLD = world.World()
PRIORS = x2_text_prior.priors(x2_text_prior.read_artifact())


def outcomes(key: str, model: str, **kw):
    reference, offsets = world.reference_of(key)
    slots = [s for s in WORLD.slots if s["key"] == key]
    sites = [_sukun_truth_site(f"{key}#{s['index']}", reference, s["index"]) for s in slots]
    decode = decoding.committed_text(world.checks_of(WORLD.decode(key, model, **kw)))
    return slots, site_outcomes.item_outcomes(sites, decode) if sites else {}


def test_the_frame_is_the_grade_universe_with_exactly_the_registered_ambiguous_words():
    assert len(WORLD.words) == world.X2_WORDS
    assert {row["key"] for row in world.frame()} == {i["key"] for i in world.fx.items(world.CONFIRM_1)}
    assert all(len(row["margins"]) == 10 for row in world.frame())
    assert sum(1 for row in world.frame() if row["gating"]) == 24


def test_every_slot_is_aligned_and_each_models_commits_are_the_specs():
    for key in {s["key"] for s in WORLD.slots}:
        for model in world.fx.MODELS:
            slots, out = outcomes(key, model)
            for slot in slots:
                got = out[f"{key}#{slot['index']}"]
                assert got.carrier_aligned
                assert got.committed == WORLD.committed(slot, model), (key, slot, model)


def test_the_stripped_and_reported_tau_s_streams_commit_what_the_spec_says():
    for key in {s["key"] for s in WORLD.slots}:
        slots, out = outcomes(key, "labels_sukun", stream="checks_sukun_stripped")
        assert all(out[f"{key}#{s['index']}"].committed != "sukun" for s in slots)
        for tau in world.TAUS:
            slots, out = outcomes(key, "labels_sukun", variant=f"tau_s={tau}")
            for slot in slots:
                assert out[f"{key}#{slot['index']}"].committed == WORLD.committed(
                    slot, "labels_sukun", f"tau_s={tau}")


def test_x2_correctness_by_the_real_scorer_is_the_specs_for_every_model_and_stream():
    for model, stream in [(m, "checks") for m in world.fx.MODELS] + [
            ("labels_sukun", "checks_sukun_stripped")]:
        got = set()
        for key in sorted({k for k, _ in WORLD.words}):
            reference, offsets = world.reference_of(key)
            pairs = minimal_pairs.decoded_words(
                WORLD.decode(key, model, stream), reference, offsets)
            for (start, _, site), (_, vowels) in zip(
                    minimal_pairs.reference_sites(reference, offsets), pairs, strict=True):
                if site.skeleton in PRIORS.ambiguous_skeletons and vowels == site.reference_vowels:
                    got.add((key, bisect_right(offsets, start)))
        assert got == WORLD.correct_words(model, stream), (model, stream)


def test_the_pools_are_big_enough_to_tell_the_statistics_apart():
    s3 = WORLD.s3()
    assert min(len(s3["seen"]["slots"]), len(s3["unseen"]["slots"])) >= 15
    assert 0 < len(s3["seen"]["hits"]) < len(s3["seen"]["slots"])
    assert 0 < len(s3["unseen"]["hits"]) < len(s3["unseen"]["slots"])
    assert sum(1 for s in WORLD.slots if s["base_heard"]) >= 5
    assert {s["case"] for s in WORLD.slots} >= {sukun_reference.MID_WORD, sukun_reference.WASL_FINAL}
