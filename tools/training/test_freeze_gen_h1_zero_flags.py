"""H1 keeps a surah with no h448 flag in the draw (#409, reviewer r1 R1.1).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``freeze_calc.h1_section``; prereg §6 line 281; fresh-slices §6)
-----------------------------------------------------------------------------------------
H1's statistic is the ratio of two pooled flag counts, ``sum(base_flags) / sum(h448_flags)`` over
the surahs of a bootstrap draw. A surah with no h448 flag is part of the signed fresh.look gating
population and stays in the draw (it adds base flags and no denominator). So:

* a zero-flag surah does not make the section refuse, and the SE is the SD of the ratios over
  draws that include it;
* the section refuses when the **pooled** h448 count is zero, and when a draw's denominator is
  zero (so its ratio is undefined): a ``ValueError`` matching "h1" (the locked
  ``test_h1_needs_h448_flags_to_divide_by`` keeps its "h448" match for the pooled case).

Hand-worked: ten surahs, base 50 flags each, h448 100 flags in surahs 1-9 and none in surah 10.
A draw of ten surahs has base total 500 and h448 total 100 m, with m the number of drawn surahs
among 1-9, Binomial(10, 0.9); the ratio is 5 / m. Its SD over m = 1..10 (the 1e-10 chance of
m = 0 is ignored) is 0.06812. On the committed sizing rows (strict, gating, base and h448 flags
per surah): 106 surahs, surah 82 has 13 words and no h448 flag, 2,424 base flags and 4,395 h448
flags, and the same ``Resample`` draw gives ``se_look = 0.02504``.
"""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import pytest

from training import freeze_calc, freeze_record
from training import freeze_fixtures as fixtures

CONFIRM_1_SCALE = math.sqrt(2828 / 5428)
WORDS = Path(__file__).resolve().parents[1] / "tadabur" / "substitution_sizing" / "words.jsonl.gz"
TOLERANCE = 0.05


def _items(h448_flags_by_surah, base_flags=50) -> list[dict]:
    return [{"surah": surah, "base_flags": base_flags, "h448_flags": flags}
            for surah, flags in enumerate(h448_flags_by_surah, start=1)]


def _h1(items) -> dict:
    return freeze_calc.h1_section(items, look_gating=2828, confirm_1_gating=5428)


def test_a_surah_without_h448_flags_stays_in_the_draw():
    h1 = _h1(_items([100] * 9 + [0]))

    assert h1["se_look"] == pytest.approx(0.06812, rel=TOLERANCE)
    assert h1["se_confirm_1_projected"] == pytest.approx(h1["se_look"] * CONFIRM_1_SCALE,
                                                         rel=1e-12)


def test_the_zero_flag_surah_may_be_any_of_the_surahs():
    first = _h1(_items([0] + [100] * 9))
    middle = _h1(_items([100] * 4 + [0] + [100] * 5))

    assert first["se_look"] == pytest.approx(0.06812, rel=TOLERANCE)
    assert middle["se_look"] == pytest.approx(0.06812, rel=TOLERANCE)


def test_a_pooled_h448_count_of_zero_is_still_refused():
    with pytest.raises(ValueError, match="h448"):
        _h1(_items([0] * 10))


def test_a_draw_whose_denominator_is_zero_is_refused():
    # Only surah 1 has h448 flags: about a third of the draws of ten leave it out.
    with pytest.raises(ValueError, match="h1"):
        _h1(_items([100] + [0] * 9))


def test_the_section_with_a_zero_flag_surah_passes_the_schema():
    record = fixtures.valid_record()
    record["h1"] = _h1(_items([100] * 9 + [0]))

    assert freeze_record.validate(record) is None


def _committed_items() -> list[dict]:
    flags = defaultdict(lambda: {"base": 0, "h448": 0})
    with gzip.open(WORDS, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["scoring"] == "strict" and row["gating"]:
                counts = flags[row["surah"]]
                counts[row["model"]] += 1 if row["flagged"] else 0
    return [{"surah": surah, "base_flags": counts["base"], "h448_flags": counts["h448"]}
            for surah, counts in sorted(flags.items())]


def test_h1_on_the_committed_sizing_rows_includes_the_zero_flag_surah():
    items = _committed_items()
    assert len(items) == 106
    assert [item["h448_flags"] for item in items if item["surah"] == 82] == [0]
    assert (sum(item["base_flags"] for item in items),
            sum(item["h448_flags"] for item in items)) == (2424, 4395)

    h1 = _h1(items)

    assert h1["se_look"] == pytest.approx(0.02504, rel=TOLERANCE)
    assert h1["se_confirm_1_projected"] == pytest.approx(0.02504 * CONFIRM_1_SCALE,
                                                         rel=TOLERANCE)
