"""G3 of the clean-tlog freeze, as the owner approved it on 2026-12-24 (#409, round 2).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (brief Decisions; principal r12 wins over architect r26)
---------------------------------------------------------------------------------
``training.freeze_calc.g3_section(words, *, look_gating, confirm_1_gating) -> dict``. Each word is
``{"surah": int, "base": (drops, slots) | None, "h448": (drops, slots) | None}`` on a fresh.look
gating item under strict scoring; ``None`` means that model did not grade the word. A word neither
model graded counts for nothing. Everything below is in percentage points:

* ``gap_pts = 100 x (h448 commit rate - base commit rate)``, each rate over **its own** graded
  words (``commit = 1 - drops / slots``); ``gap_basis == "own_set"``.
* ``se3_look`` is the paired base - h448 SE on the words **both** models graded: one shared
  surah-clustered bootstrap draw (B = 10,000 at the verdict seed), the statistic being the
  difference of the two models' drop rates; ``se3_basis == "both_graded"``.
* ``se3 = se3_look x sqrt(look_gating / confirm_1_gating)`` (the counts are arguments, never
  literals) and ``m3_pts = gap_pts + 3.6 x se3``.
* ``p_pass = Phi(m3_pts / se3 - 1.96)``.
* Reported, never gated: ``gap_pts_both_graded`` (the same gap on the both-graded words only) and
  ``m3_pts_both_graded = gap_pts_both_graded + 3.6 x se3``.
* One both-graded surah cannot be bootstrapped; it raises ``ValueError`` matching "surah".

``freeze_calc.g3_words_from_sizing(rows)`` maps the rows of
``tadabur/substitution_sizing/words.jsonl.gz`` (one row per model, scoring and word, with
``key``, ``word``, ``surah``, ``model``, ``scoring``, ``gating``, ``graded``, ``drops`` and
``drop_slots``) to such words: strict scoring and fresh.look gating rows only; ``drops`` is
``len(row["drops"])`` and ``slots`` is ``sum(row["drop_slots"].values())``; a word a model did not
grade (or has no row for) gets ``None``.

Hand-worked inputs. Dataset A: ten surahs both models graded, one word of 1,000 slots each. In
surahs 1-5 base drops 10 and h448 20; in surahs 6-10 both drop 10. Surahs 11 and 12 add one
word each that only base graded, with 100 drops. Then
base own = (100 + 200) / 12,000 -> commit 0.975 and h448 own = 150 / 10,000 -> 0.985, so
``gap_pts = 1.0``; both-graded base = 100 / 10,000 -> 0.99, so ``gap_pts_both_graded = -0.5``.
The paired difference of drop rates is 0.01 in five surahs and 0 in five, so a replicate's mean
has SD ``sqrt(0.25 x 0.01^2 / 10) = 0.0015811``, i.e. ``se3_look = 0.15811`` pts; the tolerance
(5%) covers the Monte-Carlo error of 10,000 replicates. Dataset B is dataset A without surahs 11
and 12, so the own set equals the both-graded set.

On the committed data (independently recomputed from the words file): own base 893 / 51,519 and
own h448 675 / 48,186 drops give ``gap_pts = 0.3325``; the 22,517 both-graded words give base
595 / 47,501 and h448 619 / 47,337, so ``gap_pts_both_graded = -0.055``.
"""

from __future__ import annotations

import gzip
import json
import math
import random
from pathlib import Path
from statistics import NormalDist

import pytest

from training import freeze_calc

NORMAL = NormalDist()
LOOK, CONFIRM = 2828, 5428
CONFIRM_1_SCALE = math.sqrt(LOOK / CONFIRM)
TOLERANCE = 0.05
WORDS = Path(__file__).resolve().parents[1] / "tadabur" / "substitution_sizing" / "words.jsonl.gz"


def _both(surah: int, base_drops: int, h448_drops: int, slots: int = 1000) -> dict:
    return {"surah": surah, "base": (base_drops, slots), "h448": (h448_drops, slots)}


def _dataset_b() -> list[dict]:
    return ([_both(surah, 10, 20) for surah in range(1, 6)]
            + [_both(surah, 10, 10) for surah in range(6, 11)])


def _dataset_a() -> list[dict]:
    base_only = [{"surah": surah, "base": (100, 1000), "h448": None} for surah in (11, 12)]
    return _dataset_b() + base_only


def _g3(words: list[dict]) -> dict:
    return freeze_calc.g3_section(words, look_gating=LOOK, confirm_1_gating=CONFIRM)


@pytest.fixture(scope="module")
def dataset_a() -> dict:
    return _g3(_dataset_a())


# --- the gap, each model over its own graded words ---------------------------------------------


def test_the_gap_is_each_models_commit_rate_over_its_own_graded_words(dataset_a):
    # base 300 / 12,000 drops, h448 150 / 10,000: commit 0.975 and 0.985.
    assert dataset_a["gap_pts"] == pytest.approx(1.0, abs=1e-9)
    assert dataset_a["gap_basis"] == "own_set"


def test_the_gap_changes_sign_with_the_models():
    # Base drops 20 in five surahs and 10 in five; h448 drops 10 everywhere: 150 against 100 of
    # 10,000 slots, so h448 commits 0.5 pt more. Swapping the models swaps the sign.
    base_worse = [_both(surah, 20 if surah <= 5 else 10, 10) for surah in range(1, 11)]
    h448_worse = [_both(surah, 10, 20 if surah <= 5 else 10) for surah in range(1, 11)]

    assert _g3(base_worse)["gap_pts"] == pytest.approx(0.5, abs=1e-9)
    assert _g3(h448_worse)["gap_pts"] == pytest.approx(-0.5, abs=1e-9)


def test_the_gap_pools_words_by_slots_not_by_averaging_word_rates():
    # Surah 10's two words (50 of 100 slots dropped, 0 of 900) pool with the rest to 50 / 10,000
    # = 0.5 pts; the mean of the eleven word rates would be 4.5 pts.
    words = [{"surah": surah, "base": (0, 1000), "h448": (0, 1000)} for surah in range(1, 10)]
    words += [{"surah": 10, "base": (50, 100), "h448": (0, 100)},
              {"surah": 10, "base": (0, 900), "h448": (0, 900)}]

    assert _g3(words)["gap_pts"] == pytest.approx(100 * (50 / 10_000 - 0), abs=1e-9)


def test_the_reported_both_graded_gap_uses_only_the_words_both_models_graded(dataset_a):
    assert dataset_a["gap_pts_both_graded"] == pytest.approx(-0.5, abs=1e-9)


def test_a_word_neither_model_graded_changes_nothing(dataset_a):
    words = _dataset_a() + [{"surah": 13, "base": None, "h448": None}]

    assert _g3(words) == dataset_a


def test_an_h448_only_word_moves_the_own_set_gap_and_not_the_paired_se():
    # h448 now has 550 drops in 11,000 slots (commit 0.95) against base's 100 in 10,000 (0.99).
    words = _dataset_b() + [{"surah": 11, "base": None, "h448": (400, 1000)}]

    g3 = _g3(words)

    assert g3["gap_pts"] == pytest.approx(-4.0, abs=1e-9)
    assert g3["se3_look"] == pytest.approx(_g3(_dataset_b())["se3_look"], rel=1e-9)


# --- the SE, on the both-graded words, clustered by surah ---------------------------------------


def test_se3_look_is_the_surah_bootstrap_sd_of_the_paired_drop_rate_difference(dataset_a):
    assert dataset_a["se3_look"] == pytest.approx(0.15811, rel=TOLERANCE)
    assert dataset_a["se3_basis"] == "both_graded"


def test_se3_look_ignores_the_words_only_one_model_graded(dataset_a):
    assert dataset_a["se3_look"] == pytest.approx(_g3(_dataset_b())["se3_look"], rel=1e-9)


def test_se3_look_clusters_by_surah_not_by_word():
    # Each surah split into five words of 200 slots with a fifth of the drops: the same surahs,
    # so the same SE (the word-level SE would be sqrt(5) times smaller).
    split = [{"surah": word["surah"],
              "base": (word["base"][0] // 5, word["base"][1] // 5),
              "h448": (word["h448"][0] // 5, word["h448"][1] // 5)}
             for word in _dataset_b() for _ in range(5)]

    assert _g3(split)["se3_look"] == pytest.approx(_g3(_dataset_b())["se3_look"], rel=1e-9)


def test_the_result_does_not_depend_on_the_order_of_the_words(dataset_a):
    words = _dataset_a()
    random.Random(7).shuffle(words)

    shuffled = _g3(words)

    assert shuffled.keys() == dataset_a.keys()
    for key, value in dataset_a.items():
        assert shuffled[key] == pytest.approx(value, rel=1e-9), key


def test_the_same_input_gives_the_same_section_twice():
    assert _g3(_dataset_a()) == _g3(_dataset_a())


def test_identical_paired_differences_leave_no_se_to_power_against():
    # Every surah drops 10 against 20: the paired SE is 0, and so is any power computed from it.
    with pytest.raises(ValueError):
        _g3([_both(surah, 10, 20) for surah in range(1, 11)])


def test_a_single_both_graded_surah_cannot_be_bootstrapped():
    words = [_both(1, 10, 20), _both(1, 10, 20),
             {"surah": 2, "base": (10, 1000), "h448": None}]

    with pytest.raises(ValueError, match="surah"):
        _g3(words)


# --- the projection to confirm.1, the margin and the power ---------------------------------------


def test_se3_projects_the_look_se_by_the_gating_counts(dataset_a):
    assert dataset_a["se3"] == pytest.approx(dataset_a["se3_look"] * CONFIRM_1_SCALE, rel=1e-12)
    assert dataset_a["se3"] == pytest.approx(0.1133, rel=TOLERANCE)


def test_the_projection_reads_its_counts_from_the_arguments():
    section = freeze_calc.g3_section(_dataset_b(), look_gating=100, confirm_1_gating=400)

    assert section["se3"] == pytest.approx(section["se3_look"] * 0.5, rel=1e-12)


def test_the_margin_is_the_gap_plus_3_6_se3(dataset_a):
    assert dataset_a["m3_pts"] == pytest.approx(dataset_a["gap_pts"] + 3.6 * dataset_a["se3"],
                                                rel=1e-12)
    assert dataset_a["m3_pts"] == pytest.approx(1.408, rel=0.02)


def test_the_power_is_phi_of_the_margin_over_se3_minus_1_96(dataset_a):
    expected = NORMAL.cdf(dataset_a["m3_pts"] / dataset_a["se3"] - 1.96)

    assert dataset_a["p_pass"] == pytest.approx(expected, rel=1e-12)
    assert dataset_a["p_pass"] > 0.999


def test_a_negative_gap_gives_the_small_power_the_formula_gives():
    # Dataset B: gap = -0.5, se3 = 0.1133, m3 = -0.092, m3 / se3 - 1.96 = -2.77, Phi = 0.003.
    section = _g3(_dataset_b())

    assert section["gap_pts"] == pytest.approx(-0.5, abs=1e-9)
    assert section["p_pass"] == pytest.approx(NORMAL.cdf(section["m3_pts"] / section["se3"] - 1.96),
                                              rel=1e-12)
    assert section["p_pass"] == pytest.approx(0.003, abs=0.002)


def test_a_zero_gap_has_the_power_of_a_margin_of_3_6_se3():
    words = [_both(1, 10, 20), _both(2, 20, 10)] + [_both(s, 10, 10) for s in range(3, 11)]

    section = _g3(words)

    assert section["gap_pts"] == pytest.approx(0.0, abs=1e-9)
    assert section["p_pass"] == pytest.approx(NORMAL.cdf(3.6 - 1.96), rel=1e-12)


# --- the reported both-graded values ------------------------------------------------------------


def test_the_reported_both_graded_margin_is_the_both_graded_gap_plus_3_6_se3(dataset_a):
    assert dataset_a["m3_pts_both_graded"] == pytest.approx(
        dataset_a["gap_pts_both_graded"] + 3.6 * dataset_a["se3"], rel=1e-12)
    assert dataset_a["m3_pts_both_graded"] == pytest.approx(-0.092, abs=0.025)


def test_the_both_graded_values_are_not_the_gated_ones(dataset_a):
    assert dataset_a["gap_pts_both_graded"] != dataset_a["gap_pts"]
    assert dataset_a["m3_pts_both_graded"] != dataset_a["m3_pts"]


def test_without_one_sided_words_the_own_set_and_both_graded_values_coincide():
    section = _g3(_dataset_b())

    assert section["gap_pts_both_graded"] == pytest.approx(section["gap_pts"], abs=1e-9)
    assert section["m3_pts_both_graded"] == pytest.approx(section["m3_pts"], abs=1e-9)


# --- the committed data -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def committed_words() -> list[dict]:
    with gzip.open(WORDS, "rt", encoding="utf-8") as handle:
        return freeze_calc.g3_words_from_sizing([json.loads(line) for line in handle])


def _drops_and_slots(words: list[dict], model: str) -> tuple[int, int]:
    graded = [word[model] for word in words if word[model] is not None]
    return sum(drops for drops, _ in graded), sum(slots for _, slots in graded)


def test_the_words_from_the_sizing_hold_each_models_strict_gating_drops(committed_words):
    assert _drops_and_slots(committed_words, "base") == (893, 51_519)
    assert _drops_and_slots(committed_words, "h448") == (675, 48_186)


def test_the_words_from_the_sizing_mark_the_ungraded_ones_none(committed_words):
    both = [word for word in committed_words if word["base"] and word["h448"]]

    assert len(both) == 22_517
    assert _drops_and_slots(both, "base") == (595, 47_501)
    assert _drops_and_slots(both, "h448") == (619, 47_337)


def test_the_words_from_the_sizing_carry_the_surah_of_each_word(committed_words):
    assert {word["surah"] for word in committed_words} <= set(range(1, 115))
    assert len({word["surah"] for word in committed_words if word["base"] and word["h448"]}) == 106


def test_g3_on_the_committed_sizing_words(committed_words):
    section = _g3(committed_words)

    assert section["gap_pts"] == pytest.approx(0.3325, abs=1e-3)
    assert section["gap_pts_both_graded"] == pytest.approx(-0.055, abs=1e-3)
    assert section["se3_look"] == pytest.approx(0.0750, rel=TOLERANCE)
    assert section["se3"] == pytest.approx(0.0541, rel=TOLERANCE)
    assert 0.50 <= section["m3_pts"] <= 0.56
    assert 0.12 <= section["m3_pts_both_graded"] <= 0.16
    assert section["m3_pts"] == pytest.approx(section["gap_pts"] + 3.6 * section["se3"],
                                              rel=1e-12)


def test_the_words_from_the_sizing_drop_non_gating_and_shipped_default_rows():
    rows = [
        {"key": "k", "word": 1, "surah": 1, "model": model, "scoring": scoring, "gating": gating,
         "graded": True, "drops": ["x"] * drops, "drop_slots": {"fatha": slots}}
        for model, scoring, gating, drops, slots in (
            ("base", "strict", True, 2, 10), ("h448", "strict", True, 1, 10),
            ("base", "shipped_default", True, 9, 10), ("h448", "shipped_default", True, 9, 10),
            ("base", "strict", False, 9, 10))
    ] + [{"key": "k", "word": 2, "surah": 1, "model": "base", "scoring": "strict",
          "gating": False, "graded": True, "drops": [], "drop_slots": {"fatha": 5}}]

    assert freeze_calc.g3_words_from_sizing(rows) == [
        {"surah": 1, "base": (2, 10), "h448": (1, 10)}]


def test_the_words_from_the_sizing_give_none_to_a_model_that_did_not_grade_the_word():
    rows = [
        {"key": "k", "word": 1, "surah": 4, "model": "base", "scoring": "strict", "gating": True,
         "graded": True, "drops": [], "drop_slots": {"fatha": 3, "damma": 1}},
        {"key": "k", "word": 1, "surah": 4, "model": "h448", "scoring": "strict", "gating": True,
         "graded": False, "drops": [], "drop_slots": {"fatha": 3, "damma": 1}},
    ]

    assert freeze_calc.g3_words_from_sizing(rows) == [
        {"surah": 4, "base": (0, 4), "h448": None}]
