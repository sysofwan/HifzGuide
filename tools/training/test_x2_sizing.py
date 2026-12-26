"""Sizing X2's base − h448 gap on fresh.look gating (#348), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``training.x2_sizing``)
------------------------------------------------
Only base and h448, from their committed fresh.look dial manifests; the text prior is
``training.x2_text_prior``'s artifact. No arm decode, no arm log and no confirm.1 file is read.

* ``look_references(items, window_reference)`` maps each **gating** item's ``key`` to
  ``(reference, offsets)`` from ``window_reference(item)`` (never called for a non-gating item) and
  raises ``ValueError`` naming the key when ``len(offsets) - 1 != len(item["margins"])``.
* ``word_rows({"base": items, "h448": items}, references, priors)`` is one row per vowel-bearing
  reference word of every gating item, scored with ``minimal_pairs.decoded_words`` over
  ``decoding.committed_text(item["checks"])``. A row has at least ``surah``, ``skeleton``,
  ``reference_vowels``, ``decoded`` (``{"base": vowels, "h448": vowels}``; ``""`` is an unreached
  word) and the prior's ``unigram_guess`` and ``context_guess``. The two models must have the same
  gating keys (``ValueError`` otherwise).
* ``gap_report(rows, ambiguous)`` keeps the rows whose ``skeleton`` is in ``ambiguous`` and scores
  ``minimal_pairs``' own rule: a word is right iff the decoded vowels equal the reference's, so an
  unreached word is wrong, and both models are scored on the same words. Accuracies are fractions;
  the gap and its interval are percentage points (``*_pts``). The interval and SE come from ONE
  ``verdict_stats.SetDraw`` over the sorted surahs of **all** the rows passed (not just the
  ambiguous ones): ``lower_pts``/``upper_pts`` are ``verdict_stats.bounds`` of the replicates and
  ``se_pts`` is their ``ddof=1`` standard deviation. ``gap_replicates(rows, ambiguous)`` returns
  those replicates (base − h448, points).
* ``breach_chances(gap_pts, se_look_pts, *, look_gating_rows, confirm_gating_rows,
  ceiling_pts=1.0)``: the confirm.1 SE is ``se_look_pts * sqrt(look / confirm)``; a candidate that
  closes fraction ``f`` of the gap sits ``f * gap`` above h448, so the chance of breaching is
  ``1 - Phi((ceiling - f*gap) / SE)`` ("plug_in") and, with the look gap's own uncertainty,
  ``1 - Phi((ceiling - f*gap) / sqrt(SE**2 + f**2 * se_look**2))`` ("with_look_uncertainty").
* ``bootstrap_breach_chance(replicates_pts, gap_pts, scale, ceiling_pts=1.0)`` is the share of
  replicates, re-centred on the point and shrunk by ``scale``, that exceed the ceiling.
* ``docs/x2-sizing.json`` / ``docs/x2-sizing.md`` are the committed sizing and its plain-language
  readout; ``build_report()`` regenerates the JSON and ``render_markdown(report)`` the readout.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections import Counter
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

from training import verdict_stats, x2_sizing, x2_text_prior
from training.minimal_pairs import TextPriors, vowelization

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools"
REPORT_JSON = REPO / "docs" / "x2-sizing.json"
REPORT_MD = REPO / "docs" / "x2-sizing.md"
FREEZE = REPO / "docs" / "clean-tlog-freeze.json"
FRESH_META = TOOLS / "tadabur" / "tlog" / "fresh" / "meta.json"

FATHA, DAMMA = "\u064e", "\u064f"
K, T, B, R = "\u0643", "\u062a", "\u0628", "\u0631"
AMB, OTHER = K + T, B + R
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _row(surah, decoded_base, decoded_h448, *, skeleton=AMB, reference=FATHA,
         unigram=FATHA, context=FATHA):
    return {
        "surah": surah, "skeleton": skeleton, "reference_vowels": reference,
        "decoded": {"base": decoded_base, "h448": decoded_h448},
        "unigram_guess": unigram, "context_guess": context,
    }


# --- the rule: unreached = wrong, same words, three versions ---------------------------------------


def _four_word_rows():
    return [
        _row(1, FATHA, FATHA),                                  # both right
        _row(2, FATHA, DAMMA),                                  # h448 hears a wrong vowel
        _row(3, "", FATHA, unigram=DAMMA),                      # base never reached it
        _row(4, FATHA, "", unigram=DAMMA, context=DAMMA),       # h448 never reached it
        _row(1, DAMMA, DAMMA, skeleton=OTHER),                  # unambiguous: not in the set
    ]


def test_an_unreached_word_is_wrong_and_both_models_are_scored_on_the_same_words():
    report = x2_sizing.gap_report(_four_word_rows(), {AMB})

    assert report["words"] == 4
    assert report["base_accuracy"] == pytest.approx(0.75)
    assert report["h448_accuracy"] == pytest.approx(0.50)
    assert report["gap_pts"] == pytest.approx(25.0)


def test_both_reached_and_own_reached_are_separate_versions_with_their_coverage():
    report = x2_sizing.gap_report(_four_word_rows(), {AMB})

    assert report["coverage"] == pytest.approx({"base": 0.75, "h448": 0.75, "both": 0.5})
    both = report["both_reached"]
    assert both["words"] == 2
    assert both["base_accuracy"] == pytest.approx(1.0)
    assert both["h448_accuracy"] == pytest.approx(0.5)
    assert both["gap_pts"] == pytest.approx(50.0)
    own = report["own_reached"]
    assert (own["base_words"], own["h448_words"]) == (3, 3)
    assert own["base_accuracy"] == pytest.approx(1.0)
    assert own["h448_accuracy"] == pytest.approx(2 / 3)
    assert own["gap_pts"] == pytest.approx(100 / 3)


def test_the_text_only_priors_are_scored_on_the_same_words_and_the_strongest_is_the_larger():
    report = x2_sizing.gap_report(_four_word_rows(), {AMB})

    prior = report["text_prior"]
    assert prior["unigram_accuracy"] == pytest.approx(0.5)
    assert prior["context_accuracy"] == pytest.approx(0.75)
    assert prior["strongest_accuracy"] == pytest.approx(0.75)


def test_the_strongest_prior_can_be_the_unigram_one():
    rows = [_row(1, FATHA, FATHA, unigram=FATHA, context=DAMMA),
            _row(2, FATHA, FATHA, unigram=FATHA, context=DAMMA)]

    prior = x2_sizing.gap_report(rows, {AMB})["text_prior"]

    assert (prior["unigram_accuracy"], prior["context_accuracy"]) == (1.0, 0.0)
    assert prior["strongest_accuracy"] == 1.0


# --- the interval ---------------------------------------------------------------------------------


def _clustered_rows():
    """Thirty ambiguous words over five surahs plus a sixth surah with only an unambiguous word."""
    rows = []
    for index in range(30):
        base_ok, h448_ok = (index % 3 != 0), (index % 4 != 0)
        rows.append(_row(10 + index % 5, FATHA if base_ok else DAMMA, FATHA if h448_ok else DAMMA))
    rows.append(_row(99, FATHA, FATHA, skeleton=OTHER))
    return rows


def _expected_gap_points(rows):
    universe = sorted({row["surah"] for row in rows})
    draw = verdict_stats.SetDraw(universe)
    num_base, num_h448, den = Counter(), Counter(), Counter()
    for row in rows:
        if row["skeleton"] != AMB:
            continue
        den[row["surah"]] += 1
        num_base[row["surah"]] += row["decoded"]["base"] == row["reference_vowels"]
        num_h448[row["surah"]] += row["decoded"]["h448"] == row["reference_vowels"]
    return 100 * (draw.ratios(num_base, den) - draw.ratios(num_h448, den))


def test_the_replicates_are_one_shared_surah_draw_over_every_surah_of_the_rows():
    rows = _clustered_rows()

    replicates = x2_sizing.gap_replicates(rows, {AMB})

    np.testing.assert_array_equal(replicates, _expected_gap_points(rows))
    assert replicates.shape == (verdict_stats.REPLICATES,)


def test_the_interval_and_se_are_the_verdict_bootstraps_bounds_and_standard_deviation():
    rows = _clustered_rows()
    expected = _expected_gap_points(rows)
    lower, upper = verdict_stats.bounds(expected)

    report = x2_sizing.gap_report(rows, {AMB})

    assert report["lower_pts"] == pytest.approx(lower)
    assert report["upper_pts"] == pytest.approx(upper)
    assert report["se_pts"] == pytest.approx(float(np.std(expected, ddof=1)))
    # base is right on 20 of the 30 words (not at multiples of 3), h448 on 22 (not at multiples of 4).
    assert report["gap_pts"] == pytest.approx(100 * (20 - 22) / 30)


def test_the_report_is_deterministic():
    rows = _clustered_rows()

    assert x2_sizing.gap_report(rows, {AMB}) == x2_sizing.gap_report(rows, {AMB})


def test_own_reached_gap_is_none_when_one_model_reached_no_word():
    rows = [_row(1, FATHA, ""), _row(2, DAMMA, "")]

    report = x2_sizing.gap_report(rows, {AMB})

    assert report["coverage"]["h448"] == 0.0
    assert report["own_reached"]["base_accuracy"] == pytest.approx(0.5)
    assert report["own_reached"]["h448_words"] == 0
    assert report["own_reached"]["h448_accuracy"] is None
    assert report["own_reached"]["gap_pts"] is None
    assert report["both_reached"]["gap_pts"] is None


# --- the look references are rebuilt, and refused loudly when they do not fit ---------------------


def _item(key, margins, *, gating=True, checks=None, surah=1):
    return {"key": key, "surah": surah, "ayah": 1, "start_word": 1, "gating": gating,
            "margins": {str(word): 0.0 for word in margins},
            "checks": checks or []}


def test_an_item_whose_rebuilt_reference_does_not_match_its_margins_fails_naming_the_item():
    items = [_item("clean:shard:1", [1, 2]), _item("clean:shard:2", [1, 2, 3])]

    def window_reference(item):
        return "ref", [0, 1, 2, 3] if item["key"].endswith(":2") else [0, 1]

    with pytest.raises(ValueError, match="clean:shard:1"):
        x2_sizing.look_references(items, window_reference)


def test_references_are_rebuilt_for_gating_items_only():
    items = [_item("a", [1, 2]), _item("b", [1, 2], gating=False)]
    asked = []

    def window_reference(item):
        asked.append(item["key"])
        return "ref", [0, 1, 2]

    assert x2_sizing.look_references(items, window_reference) == {"a": ("ref", [0, 1, 2])}
    assert asked == ["a"]


# --- scoring the two models' committed decodes ----------------------------------------------------


REFERENCE = K + FATHA + T + FATHA + B + DAMMA + R + DAMMA
OFFSETS = [0, 4, 8]
PRIORS = TextPriors(
    unigram={AMB: Counter({FATHA * 2: 2, DAMMA * 2: 1}), OTHER: Counter({DAMMA * 2: 3})},
    context={("^", AMB, OTHER): Counter({FATHA * 2: 1})},
)


def _decoded_item(key, decode, *, gating=True, surah=7):
    checks = [{"hop": decode, "overlap": "", "flush": False, "stop": True}]
    return _item(key, [1, 2], gating=gating, checks=checks, surah=surah)


def test_word_rows_score_each_models_committed_decode_against_the_reference_and_the_prior():
    wrong_first_vowel = K + DAMMA + T + FATHA + B + DAMMA + R + DAMMA
    base = [_decoded_item("a", REFERENCE), _decoded_item("skipped", REFERENCE, gating=False)]
    h448 = [_decoded_item("a", wrong_first_vowel), _decoded_item("skipped", REFERENCE, gating=False)]

    rows = x2_sizing.word_rows(
        {"base": base, "h448": h448}, {"a": (REFERENCE, OFFSETS)}, PRIORS
    )

    assert [row["skeleton"] for row in rows] == [AMB, OTHER]
    assert {row["surah"] for row in rows} == {7}
    first, second = rows
    assert first["reference_vowels"] == vowelization(K + FATHA + T + FATHA)
    assert first["decoded"] == {
        "base": vowelization(K + FATHA + T + FATHA),
        "h448": vowelization(K + DAMMA + T + FATHA),
    }
    assert (first["unigram_guess"], first["context_guess"]) == (FATHA * 2, FATHA * 2)
    assert second["decoded"] == {"base": DAMMA * 2, "h448": DAMMA * 2}
    assert (second["unigram_guess"], second["context_guess"]) == (DAMMA * 2, DAMMA * 2)


def test_the_two_models_must_be_decoded_on_the_same_gating_items():
    base = [_decoded_item("a", REFERENCE), _decoded_item("b", REFERENCE)]
    h448 = [_decoded_item("a", REFERENCE)]

    with pytest.raises(ValueError):
        x2_sizing.word_rows(
            {"base": base, "h448": h448},
            {"a": (REFERENCE, OFFSETS), "b": (REFERENCE, OFFSETS)},
            PRIORS,
        )


# --- the projection onto confirm.1 ----------------------------------------------------------------


def test_the_confirm_1_se_is_the_look_se_scaled_by_the_registered_gating_rows():
    result = x2_sizing.breach_chances(
        1.5, 0.65, look_gating_rows=2_828, confirm_gating_rows=5_428
    )

    assert result["scale"] == pytest.approx(math.sqrt(2_828 / 5_428))
    assert result["se_confirm_pts"] == pytest.approx(0.65 * math.sqrt(2_828 / 5_428))


def test_the_breach_chance_of_a_candidate_closing_a_fraction_of_the_gap():
    gap, se_look = 1.5, 0.65
    result = x2_sizing.breach_chances(
        gap, se_look, look_gating_rows=2_828, confirm_gating_rows=5_428
    )
    se = se_look * math.sqrt(2_828 / 5_428)
    normal = NormalDist()

    assert [row["fraction"] for row in result["chances"]] == list(FRACTIONS)
    for row in result["chances"]:
        f = row["fraction"]
        assert row["plug_in"] == pytest.approx(1 - normal.cdf((1.0 - f * gap) / se))
        spread = math.sqrt(se**2 + f**2 * se_look**2)
        assert row["with_look_uncertainty"] == pytest.approx(
            1 - normal.cdf((1.0 - f * gap) / spread)
        )


def test_the_breach_chance_rises_with_the_share_of_the_gap_closed_and_the_ceiling_is_a_keyword():
    chances = x2_sizing.breach_chances(
        1.5, 0.65, look_gating_rows=2_828, confirm_gating_rows=5_428
    )["chances"]
    looser = x2_sizing.breach_chances(
        1.5, 0.65, look_gating_rows=2_828, confirm_gating_rows=5_428, ceiling_pts=2.0
    )["chances"]

    plug_in = [row["plug_in"] for row in chances]
    assert plug_in == sorted(plug_in)
    assert all(low <= high for low, high in zip((r["plug_in"] for r in looser), plug_in))


def test_the_bootstrap_breach_chance_recentres_on_the_point_and_shrinks_by_the_scale():
    replicates = np.array([0.0, 1.0, 2.0, 3.0])

    # 1.5 + (replicate - 1.5) * 0.5 = 0.75, 1.25, 1.75, 2.25: three of four exceed 1.0.
    assert x2_sizing.bootstrap_breach_chance(replicates, 1.5, 0.5) == pytest.approx(0.75)
    assert x2_sizing.bootstrap_breach_chance(replicates, 1.5, 0.5, ceiling_pts=2.0) == pytest.approx(0.25)


# --- the committed sizing and its readout ---------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def committed() -> dict:
    return json.loads(REPORT_JSON.read_text(encoding="utf-8"))


def test_the_report_names_exactly_the_committed_inputs_it_read(committed):
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))["inputs"]
    inputs = committed["inputs"]

    for name in ("dial_manifest_base_look", "dial_manifest_h448_look"):
        assert inputs[name]["sha256"] == freeze[name]["sha256"]
        assert inputs[name]["sha256"] == _sha256(REPO / freeze[name]["path"])
    assert inputs["fresh_meta"]["sha256"] == _sha256(FRESH_META)
    assert inputs["quran_db"] == freeze["quran_db"]
    assert inputs["quran_db"]["sha256"] == _sha256(REPO / "data" / "quran.db")
    artifact = x2_text_prior.read_artifact(x2_text_prior.ARTIFACT_PATH)
    assert inputs["text_prior_artifact"]["rows_sha256"] == artifact["rows_sha256"]
    assert inputs["text_prior_artifact"]["sha256"] == _sha256(x2_text_prior.ARTIFACT_PATH)


def test_the_report_sizes_the_gap_under_the_artifacts_set_and_the_whole_mushaf_set(committed):
    for name in ("artifact_set", "mushaf_set"):
        gap = committed["gap"][name]
        assert gap["words"] > 1_000
        assert gap["gap_pts"] == pytest.approx(
            100 * (gap["base_accuracy"] - gap["h448_accuracy"]), abs=1e-6
        )
        assert gap["lower_pts"] <= gap["gap_pts"] <= gap["upper_pts"]
        assert gap["se_pts"] > 0
        assert 0 < gap["coverage"]["both"] <= min(gap["coverage"]["base"], gap["coverage"]["h448"]) <= 1
        assert set(gap["both_reached"]) >= {"words", "base_accuracy", "h448_accuracy", "gap_pts"}
        assert set(gap["own_reached"]) >= {"base_words", "h448_words", "gap_pts"}
        assert set(gap["text_prior"]) >= {"unigram_accuracy", "context_accuracy", "strongest_accuracy"}


def test_the_projection_uses_the_registered_sizes_in_the_committed_fresh_metadata(committed):
    roles = json.loads(FRESH_META.read_text(encoding="utf-8"))["roles"]
    projection = committed["projection"]
    gap = committed["gap"]["artifact_set"]

    assert projection["look_gating_rows"] == roles["fresh.look"]["gating"] == 2_828
    assert projection["confirm_gating_rows"] == roles["fresh.confirm.1"]["gating"] == 5_428
    expected = x2_sizing.breach_chances(
        gap["gap_pts"], gap["se_pts"], look_gating_rows=2_828, confirm_gating_rows=5_428
    )
    assert projection["se_confirm_pts"] == pytest.approx(expected["se_confirm_pts"])
    for row, want in zip(projection["chances"], expected["chances"], strict=True):
        assert row == pytest.approx(want)
    assert [row["fraction"] for row in projection["chances"]] == list(FRACTIONS)


def test_the_normal_approximation_is_checked_against_the_bootstrap_at_full_closure(committed):
    projection = committed["projection"]
    plug_in_at_full = projection["chances"][-1]["plug_in"]

    assert abs(projection["bootstrap_at_full"] - plug_in_at_full) < 0.1


def test_the_report_states_its_assumptions(committed):
    assumptions = committed["projection"]["assumptions"]

    assert isinstance(assumptions, list) and len(assumptions) >= 3
    assert all(isinstance(line, str) and line for line in assumptions)
    joined = " ".join(assumptions).lower()
    assert "f * look_gap" in joined
    assert "independent" in joined
    assert "proxy" in joined and "not a bound" in joined


def test_the_readout_is_short_and_names_the_owner_and_every_closure_share():
    text = REPORT_MD.read_text(encoding="utf-8")

    assert 0 < len(text.splitlines()) <= 80
    assert "owner" in text.lower()
    for fraction in ("0%", "25%", "50%", "75%", "100%"):
        assert fraction in text


def test_the_report_refuses_a_quran_db_that_does_not_match_the_freezes_sha256(tmp_path):
    other = tmp_path / "quran.db"
    other.write_bytes(b"not the pinned reference database")

    with pytest.raises(ValueError, match="not the freeze's"):
        x2_sizing.require_quran_db(other)


def test_the_readout_handles_undefined_reached_gaps():
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    gap = report["gap"]["artifact_set"]
    gap["own_reached"] = {
        "base_words": 1, "h448_words": 0, "base_accuracy": 1.0,
        "h448_accuracy": None, "gap_pts": None,
    }
    gap["both_reached"] = {
        "words": 0, "base_accuracy": None, "h448_accuracy": None, "gap_pts": None,
    }

    text = x2_sizing.render_markdown(report)

    assert "gap undefined" in text


@pytest.mark.parametrize("module", [x2_sizing, x2_text_prior])
def test_the_modules_name_no_arm_output_training_log_or_confirm_1_file(module):
    source = inspect.getsource(module)

    for forbidden in ("metrics.jsonl", "arm_runs", "confirm.1.jsonl", "confirm.1.clips",
                      "ident/confirm"):
        assert forbidden not in source


@pytest.mark.slow
def test_the_committed_sizing_and_readout_regenerate_from_the_committed_inputs():
    report = x2_sizing.build_report()

    assert json.loads(json.dumps(report)) == json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    assert x2_sizing.render_markdown(report) == REPORT_MD.read_text(encoding="utf-8")
