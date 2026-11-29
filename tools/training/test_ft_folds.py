"""The FT grading folds (#338): Muraja-normalization-only folds, switchable per group.

Two groups, applied in the harness's copy of Muraja's ``normalizePhonemes`` and off by default:

* ``rare_marks``: ٲ→ء, ۪→َ, ـ→ا, ؙ→ُ, a length-preserving map on both sides;
* ``madd_collapse``: on the *heard* side only, each run of one madd letter (ا ۦ ۥ) written once,
  a mark on a member of the run dropped. The reference is never folded, so the dagger alif
  (which only the reference holds) is exempt.

The first half is pure Python (the scoring's shape and what a request carries); the second
half replays items through the harness built at :data:`CURRENT_COMMIT` and is skipped where it
is not built (``muraja_harness/build.sh``).
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from muraja_harness.make_parity_fixtures import AYAH, recited, words
from training import muraja_policy as mp

HARNESS = mp.Harness.locate(commit=mp.CURRENT_COMMIT)
needs_harness = pytest.mark.skipif(HARNESS is None, reason="the Muraja harness is not built here")
GROUPS = ("rare_marks", "madd_collapse")


# --- the scoring's shape (pure Python) ---------------------------------------------------------
def test_the_fold_groups_are_named():
    assert mp.FT_FOLD_GROUPS == GROUPS


def test_folds_are_off_by_default_and_leave_every_existing_record_as_it_was():
    for scoring in (mp.STRICT, mp.SHIPPED_DEFAULT, mp.ALLOWANCES_ON, *mp.SCORINGS):
        assert scoring.ft_folds == ()
        assert "ft_folds" not in scoring.as_dict()
    runs = mp.engine_runs([mp.STRICT, mp.SHIPPED_DEFAULT])
    assert all("ft_folds" not in run for run in runs)
    assert mp.STRICT.engine_name == "strict|soft_pairs=None|shaddah=None"


def test_a_scoring_with_folds_says_so_in_its_record_and_its_engine_run():
    folded = replace(mp.STRICT, name="strict+rare", ft_folds=("rare_marks",))
    assert folded.as_dict()["ft_folds"] == ["rare_marks"]
    (run,) = mp.engine_runs([folded])
    assert run["ft_folds"] == ["rare_marks"]
    json.dumps(run)  # a request is JSON


def test_a_fold_set_is_a_different_engine_run():
    names = {
        replace(mp.STRICT, ft_folds=folds).engine_name
        for folds in ((), ("rare_marks",), ("madd_collapse",), GROUPS)
    }
    assert len(names) == 4


def test_an_unknown_fold_group_is_refused():
    with pytest.raises(ValueError, match="bogus"):
        mp.Scoring("x", ft_folds=("bogus",))


def test_each_group_alone_and_all_together_are_the_scorings_a_report_runs():
    scorings = mp.ft_fold_scorings(mp.STRICT)
    assert [s.ft_folds for s in scorings] == [(), ("rare_marks",), ("madd_collapse",), GROUPS]
    assert scorings[0] == mp.STRICT
    assert {s.mode for s in scorings} == {"strict"}
    assert len({s.name for s in scorings}) == 4
    assert len({s.engine_name for s in scorings}) == 4


# --- the folds through the harness's engine -----------------------------------------------------
def _final(checks: list[dict], surah: int, ayah: int, start: int, word: int,
           scorings: list[mp.Scoring]) -> dict[str, dict]:
    """``{scoring name: the kept grade of ``word``}`` for one item replayed under ``scorings``."""
    item = mp.Item("probe", (), tuple(checks))
    placement = mp.Placement(surah, ayah, start, {"w": mp.MurajaSite(surah, ayah, word, None)})
    _, results = HARNESS.run([mp.request(item, placement, scorings)], workers=1)
    by_engine = {r["scoring"]: r for r in results}
    return {s.name: {g["word"]: g for g in by_engine[s.engine_name]["final"]}[word] for s in scorings}


@pytest.fixture
def strict_all() -> list[mp.Scoring]:
    return mp.ft_fold_scorings(mp.STRICT)


@needs_harness
def test_the_binary_declares_the_fold_key_without_a_protocol_bump():
    assert "ftFolds" in HARNESS.build["scoring_keys"]
    assert HARNESS.build["protocol_version"] == mp.HARNESS_PROTOCOL == 3


@needs_harness
def test_no_folds_grades_exactly_as_a_request_that_never_mentions_them():
    checks = recited(words(1, 7, w3="تَمَسسنَ"))
    item = mp.Item("probe", (), tuple(checks))
    placement = mp.Placement(2, 80, 1, {"w": mp.MurajaSite(2, 80, 3, None)})
    plain = mp.request(item, placement, [mp.STRICT])
    explicit = {**plain, "scorings": [{**plain["scorings"][0], "ft_folds": []}]}
    assert HARNESS.run([plain], workers=1)[1] == HARNESS.run([explicit], workers=1)[1]


# 11:41's sixth word is مَجڇر۪ــهَاا; a heard fatha where the mushaf writes the imala mark ۪ is a
# tashkeel error to Muraja until the rare-mark fold reads ۪ as a fatha on both sides.
IMALA_AYAH = (
    "وَقَاالَ ركَبُۥۥ فِۦۦهَاا بِسمِ للَااهِ مَجڇر۪ــهَاا وَمُرسَااهَاااا ءِننننَ رَببِۦۦ لَغَفُۥۥرُ ررَحِۦۦم"
).split(" ")


@needs_harness
def test_the_rare_mark_fold_reads_the_imala_mark_as_a_fatha_and_the_madd_fold_does_not(strict_all):
    heard = list(IMALA_AYAH)
    heard[5] = heard[5].replace("۪", "َ")
    grades = _final(recited("".join(heard[:9])), 11, 41, 1, 6, strict_all)
    unfolded = next(s for s in strict_all if s.ft_folds == ())
    rare = next(s for s in strict_all if s.ft_folds == ("rare_marks",))
    madd = next(s for s in strict_all if s.ft_folds == ("madd_collapse",))
    everything = next(s for s in strict_all if s.ft_folds == GROUPS)
    assert grades[unfolded.name]["quality"] == "tashkeelError"
    assert grades[madd.name]["quality"] == "tashkeelError"
    assert grades[rare.name]["quality"] == "correct"
    assert grades[everything.name]["quality"] == "correct"


@needs_harness
def test_the_folds_leave_a_word_without_those_marks_alone(strict_all):
    grades = _final(recited(words(1, 7)), 2, 80, 1, 3, strict_all)
    assert {g["quality"] for g in grades.values()} == {"correct"}
    assert {g["score"] for g in grades.values()} == {1}


@needs_harness
@pytest.mark.parametrize("heard_first", ["وَقَاَالُۥۥ", "وَقَااَالُۥۥ", "وَقَاالُۥۥُ", "وَقَاالُۥُۥ"])
def test_a_madd_run_with_a_mark_on_one_member_grades_as_the_clean_run_under_the_madd_fold(heard_first, strict_all):
    # heard-side only: a mark on a member of a madd run would split the run into two groups
    heard = [heard_first, *AYAH[1:7]]
    grades = _final(recited("".join(heard)), 2, 80, 1, 1, strict_all)
    madd = next(s for s in strict_all if s.ft_folds == ("madd_collapse",))
    assert grades[madd.name]["quality"] == "correct"
    assert grades[madd.name]["score"] == 1

