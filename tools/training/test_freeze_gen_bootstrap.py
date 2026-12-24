"""The two bootstrap sections of the clean-tlog freeze: H1's SE and G6's (#409, round 1).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
``training.freeze_calc`` (the module ``test_freeze_gen_calc`` pins):

* ``h1_section(items, *, look_gating, confirm_1_gating) -> dict`` -- prereg §6 line 281 and
  fresh-slices §6. Each item is ``{"surah", "base_flags", "h448_flags"}`` (strict flags on a
  fresh.look gating item). The statistic is the ratio ``sum(base_flags) / sum(h448_flags)``
  (both models read the same pages, so flags per page divide to the same ratio); the cluster is
  the **surah**; one shared ``Resample`` draw of B = 10,000 at the verdict seed integer;
  ``se_look`` is the standard deviation of the replicate ratios, and
  ``se_confirm_1_projected = se_look x sqrt(look_gating / confirm_1_gating)``. ``bar_point`` and
  ``bar_upper`` are the signed 0.80 and 1.00.
* ``h1_feasibility(se_confirm_1) -> dict`` -- reported only, never gated (r26 §5; fresh-slices
  §6): ``p_upper_below_1_at_0_80 = Phi(0.20 / SE - 1.96)`` and
  ``ratio_at_85pct_point = 0.80 - 1.0364 x SE``.
* ``fresh_gating_counts(meta) -> (look, confirm_1)`` -- the gating counts from
  ``tools/tadabur/tlog/fresh/meta.json`` ``roles.*.gating``, never literals.
* ``g6_section(items) -> dict`` -- prereg §5.2 G6 and §6 line 289, with principal r12 §4. Each
  item is ``{"reciter", "base": (flagged, graded), "h448": (flagged, graded)}`` (shipped-default
  all-cause false flags on a qdat item). The statistic is the paired difference of the two
  models' flags per 1,000 graded words; the cluster is the **reciter** (all 1,505 qdat items are
  one surah, so a surah bootstrap would have one cluster); ``margin_per_1000 = 3.0 x SE`` and
  ``p_pass = Phi(3.0 - 1.96) = 0.8508``.

The expected SEs are hand-worked closed forms. With clusters that have equal denominators a
percentile-bootstrap replicate is the mean of K drawn cluster values, so its SD is
``sqrt(population variance / K)``; the tolerance covers the Monte-Carlo error of 10,000
replicates (about 1%) and the choice between ddof 0 and 1 (0.005%).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist

import pytest

from training import freeze_calc
from training import freeze_fixtures as fixtures
from training import freeze_record

CONFIRM_1_SCALE = math.sqrt(2828 / 5428)
META = Path(__file__).resolve().parents[1] / "tadabur" / "tlog" / "fresh" / "meta.json"
TOLERANCE = 0.05


def _h1_items(base_flags_by_surah, h448_flags=100, per_surah=1):
    """``per_surah`` equal items in each surah; the surah's base flags are shared out evenly."""
    return [{"surah": surah, "base_flags": flags / per_surah, "h448_flags": h448_flags / per_surah}
            for surah, flags in enumerate(base_flags_by_surah, start=1)
            for _ in range(per_surah)]


# --- H1 --------------------------------------------------------------------------------------


def test_h1_se_is_the_surah_bootstrap_sd_of_the_flag_ratio():
    # Ten surahs, h448 flags 100 each (the denominator is the constant 1,000); base flags 50 in
    # five and 60 in five. A replicate's ratio is the mean of ten drawn values / 100, so
    # SE = sd_population(50 / 60) / 100 / sqrt(10) = 5 / 100 / 3.1623 = 0.015811.
    items = _h1_items([50] * 5 + [60] * 5)

    h1 = freeze_calc.h1_section(items, look_gating=2828, confirm_1_gating=5428)

    assert h1["se_look"] == pytest.approx(0.015811, rel=TOLERANCE)
    assert h1["se_confirm_1_projected"] == pytest.approx(h1["se_look"] * CONFIRM_1_SCALE,
                                                         rel=1e-12)
    assert h1["se_confirm_1_projected"] == pytest.approx(0.011413, rel=TOLERANCE)
    assert (h1["bar_point"], h1["bar_upper"]) == (0.80, 1.00)


def test_h1_clusters_by_surah_not_by_item():
    # The same ten surahs, each split into two items of half the flags. Clustering by surah
    # gives 0.015811 again; clustering the twenty items would give 2.5 / 50 / sqrt(20) = 0.01118.
    items = _h1_items([50] * 5 + [60] * 5, per_surah=2)

    h1 = freeze_calc.h1_section(items, look_gating=2828, confirm_1_gating=5428)

    assert h1["se_look"] == pytest.approx(0.015811, rel=TOLERANCE)


def test_h1_projection_uses_the_gating_counts_it_is_given():
    items = _h1_items([50] * 5 + [60] * 5)

    h1 = freeze_calc.h1_section(items, look_gating=100, confirm_1_gating=400)

    assert h1["se_confirm_1_projected"] == pytest.approx(h1["se_look"] * 0.5, rel=1e-12)


def test_h1_is_reproducible():
    items = _h1_items([50] * 5 + [60] * 5)

    first = freeze_calc.h1_section(items, look_gating=2828, confirm_1_gating=5428)
    second = freeze_calc.h1_section(list(reversed(items)), look_gating=2828,
                                    confirm_1_gating=5428)

    assert first == second


def test_h1_needs_at_least_two_surahs():
    items = [{"surah": 5, "base_flags": 50, "h448_flags": 100},
             {"surah": 5, "base_flags": 60, "h448_flags": 100}]

    with pytest.raises(ValueError, match="surah"):
        freeze_calc.h1_section(items, look_gating=2828, confirm_1_gating=5428)


def test_h1_needs_h448_flags_to_divide_by():
    items = [{"surah": 1, "base_flags": 5, "h448_flags": 0},
             {"surah": 2, "base_flags": 5, "h448_flags": 0}]

    with pytest.raises(ValueError, match="h448"):
        freeze_calc.h1_section(items, look_gating=2828, confirm_1_gating=5428)


def test_the_h1_section_passes_the_schema():
    h1 = freeze_calc.h1_section(_h1_items([50] * 5 + [60] * 5), look_gating=2828,
                                confirm_1_gating=5428)

    record = fixtures.valid_record()
    record["h1"] = h1
    assert freeze_record.validate(record) is None


def test_the_h1_feasibility_lines_are_reported_numbers_from_the_projected_se():
    # SE 0.1: Phi(0.20 / 0.1 - 1.96) = Phi(0.04) = 0.5160 and 0.80 - 1.0364 x 0.1 = 0.6964.
    lines = freeze_calc.h1_feasibility(0.1)

    assert lines["p_upper_below_1_at_0_80"] == pytest.approx(0.5160, abs=1e-3)
    assert lines["ratio_at_85pct_point"] == pytest.approx(0.6964, abs=1e-3)
    assert lines["p_upper_below_1_at_0_80"] == pytest.approx(
        NormalDist().cdf(0.20 / 0.1 - 1.96), abs=1e-9)


def test_the_gating_counts_are_read_from_the_slice_meta():
    meta = json.loads(META.read_text(encoding="utf-8"))

    assert freeze_calc.fresh_gating_counts(meta) == (2828, 5428)


def test_a_meta_without_a_gating_count_is_refused():
    with pytest.raises(ValueError, match="gating"):
        freeze_calc.fresh_gating_counts({"roles": {"fresh.look": {"rows": 10}}})


# --- G6 --------------------------------------------------------------------------------------


def _g6_item(reciter, base_flagged, h448_flagged, graded=1000) -> dict:
    return {"reciter": reciter, "base": (base_flagged, graded), "h448": (h448_flagged, graded)}


def test_g6_se_is_the_reciter_bootstrap_sd_of_the_paired_difference_per_1000():
    # Ten reciters with one item of 1,000 graded words each. The per-item gap (base - h448) is
    # +10 for five and -10 for five, so a replicate is the mean of ten drawn gaps and
    # SE = sqrt(100 / 10) = 3.1623 flags per 1,000.
    items = [_g6_item(r, 20, 10) for r in range(5)] + [_g6_item(r, 10, 20) for r in range(5, 10)]

    g6 = freeze_calc.g6_section(items)

    assert g6["se_per_1000"] == pytest.approx(3.1623, rel=TOLERANCE)
    assert g6["margin_per_1000"] == pytest.approx(3.0 * g6["se_per_1000"], rel=1e-12)
    # P(pass | no change) = Phi(3.0 - 1.96) = Phi(1.04) = 0.8508.
    assert g6["p_pass"] == pytest.approx(0.8508, abs=1e-4)


def test_g6_clusters_by_reciter_not_by_item():
    # Five reciters with two identical items each; gaps +10, +10, +10, -10, -10. By reciter
    # SE = sqrt(96 / 5) = 4.382; clustering the ten items would give sqrt(96 / 10) = 3.098.
    gaps = [(20, 10), (20, 10), (20, 10), (10, 20), (10, 20)]
    items = [_g6_item(reciter, base, h448) for reciter, (base, h448) in enumerate(gaps)
             for _ in range(2)]

    g6 = freeze_calc.g6_section(items)

    assert g6["se_per_1000"] == pytest.approx(4.382, rel=TOLERANCE)


def test_g6_is_reproducible_and_does_not_depend_on_item_order():
    items = [_g6_item(r, 20, 10) for r in range(5)] + [_g6_item(r, 10, 20) for r in range(5, 10)]

    assert freeze_calc.g6_section(items) == freeze_calc.g6_section(list(reversed(items)))


def test_g6_refuses_a_single_reciter_whose_bootstrap_would_have_no_spread():
    items = [_g6_item("r1", 20, 10), _g6_item("r1", 10, 20)]

    with pytest.raises(ValueError, match="reciter"):
        freeze_calc.g6_section(items)


def test_g6_refuses_models_that_never_differ():
    items = [_g6_item(r, 10, 10) for r in range(6)]

    with pytest.raises(ValueError, match="SE"):
        freeze_calc.g6_section(items)


def test_the_g6_section_passes_the_schema():
    items = [_g6_item(r, 20, 10) for r in range(5)] + [_g6_item(r, 10, 20) for r in range(5, 10)]
    g6 = freeze_calc.g6_section(items)

    record = fixtures.valid_record()
    record["g6"] = g6
    record["power"]["per_bar"]["G6"] = g6["p_pass"]
    assert freeze_record.validate(fixtures.reprice(record)) is None
