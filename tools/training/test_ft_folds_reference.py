"""The FT folds' reference side (#338): the heard-side madd fold never touches the reference.

Each fold lands at its own side's text entry point, so a reference that holds a marked madd run
-- a run of one madd letter with a mark on a member -- is graded exactly as it is with the folds
off when only the heard-side ``madd_collapse`` is switched on. The pinned corpus has no such
reference word, so the test copies ``quran.db`` and marks one, which is the input that would
expose a fold applied inside Muraja's normalization.
"""

from __future__ import annotations

import shutil
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from muraja_harness.make_parity_fixtures import recited, words
from training import muraja_policy as mp

HARNESS = mp.Harness.locate(commit=mp.CURRENT_COMMIT)
needs_harness = pytest.mark.skipif(HARNESS is None, reason="the Muraja harness is not built here")

#: 2:80's first reference word with a fatha inside its alif run: `وَقَاالَ` -> `وَقَاَالَ`.
MARKED_WORD = "وَقَاَالَ"


def _marked_harness(tmp_path: Path) -> mp.Harness:
    """The built harness reading a copy of ``quran.db`` whose 2:80 word 1 has a marked madd run."""
    db = tmp_path / "marked.db"
    shutil.copy(HARNESS.quran_db, db)
    with sqlite3.connect(db) as conn:
        (phonemes,) = conn.execute(
            "SELECT phonemes FROM ayahs WHERE surah=2 AND ayah=80").fetchone()
        conn.execute(
            "UPDATE ayahs SET phonemes=? WHERE surah=2 AND ayah=80",
            (MARKED_WORD + phonemes[phonemes.index(" "):],),
        )
        conn.commit()
    return replace(HARNESS, quran_db=db)


@needs_harness
def test_the_heard_madd_fold_leaves_a_marked_reference_run_alone(tmp_path):
    harness = _marked_harness(tmp_path)
    madd = replace(mp.STRICT, name="strict+madd", ft_folds=("madd_collapse",))
    item = mp.Item("probe", (), tuple(recited(words(1, 7))))
    placement = mp.Placement(2, 80, 1, {"w": mp.MurajaSite(2, 80, 1, None)})
    _, results = harness.run([mp.request(item, placement, [mp.STRICT, madd])], workers=1)
    by_engine = {result["scoring"]: result for result in results}
    unfolded, folded = by_engine[mp.STRICT.engine_name], by_engine[madd.engine_name]
    assert unfolded["final"]  # the word was graded, so the comparison is not vacuous
    assert folded["final"] == unfolded["final"]
    assert folded["checks"] == unfolded["checks"]
