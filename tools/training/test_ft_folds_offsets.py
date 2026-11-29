"""The heard-side fold's offsets stay raw-query scalar indices (#338, Muraja ``HeardText``).

``transcription(ofQuery:)`` reports offsets into the raw query, and shadow evidence reads the raw
query at them. The FT fold runs before that transcription and deletes scalars, so its deletions
must be composed into the offsets; without that, a collapsed madd run shifts every later offset
and the evidence points at the wrong query text. The harness's ``--heard-offsets`` mode makes the
map observable.

The four madd *grade* cases (``test_ft_folds.py``) cannot show this: Muraja already normalizes
madd length the same way, so they score 1 with the fold off too. This is the fold's one real,
observable effect in that group.
"""

from __future__ import annotations

import json
import subprocess

import pytest

from training import muraja_policy as mp

HARNESS = mp.Harness.locate(commit=mp.CURRENT_COMMIT)
needs_harness = pytest.mark.skipif(HARNESS is None, reason="the Muraja harness is not built here")


def _heard(raw: str, folds: list[str]) -> dict:
    """``raw`` folded as the heard side folds it: ``{"text", "offsets"}`` from the harness."""
    completed = subprocess.run(
        [str(HARNESS.binary), "--heard-offsets"],
        input=json.dumps({"raw": raw, "ft_folds": folds}, ensure_ascii=False) + "\n",
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    (line,) = completed.stdout.splitlines()
    return json.loads(line)


def _scalars(text: str) -> list[str]:
    return list(text)


@needs_harness
def test_folds_off_reports_the_query_unchanged_except_muraja_s_trim():
    raw = "  اااابَ "
    heard = _heard(raw, [])
    assert heard["text"] == raw.strip()
    assert heard["offsets"] == list(range(2, len(raw) - 1))


@needs_harness
def test_a_collapsed_madd_run_keeps_the_raw_query_offsets():
    # ا ا ا ا ب َ: the run keeps its first alif, the rest are gone at raw indices 1-3
    heard = _heard("اااابَ", ["madd_collapse"])
    assert heard["text"] == "ابَ"
    assert heard["offsets"] == [0, 4, 5]
    assert [_scalars("اااابَ")[offset] for offset in heard["offsets"]] == _scalars(heard["text"])


@needs_harness
def test_a_mark_on_a_collapsed_member_does_not_move_the_offsets():
    # اَ ا بَ : the kept alif's fatha is dropped with the run's marks, later offsets stay raw
    heard = _heard("اَابَ", ["madd_collapse"])
    assert heard["text"] == "ابَ"
    assert heard["offsets"] == [0, 3, 4]


@needs_harness
def test_the_rare_mark_fold_swaps_in_place_so_every_index_survives():
    heard = _heard("ٲ۪ـؙ", ["rare_marks"])
    assert heard["text"] == "ءَاُ"
    assert heard["offsets"] == [0, 1, 2, 3]


@needs_harness
def test_both_folds_compose_and_the_dagger_alif_is_not_a_madd_letter():
    # ٲ→ء keeps index 0; the alif run ااا collapses to one at index 1
    heard = _heard("ٲااا", ["rare_marks", "madd_collapse"])
    assert heard["text"] == "ءا"
    assert heard["offsets"] == [0, 1]


@needs_harness
def test_trimming_to_the_first_folded_scalar_keeps_the_raw_index():
    heard = _heard("  اااابَ ", ["madd_collapse"])
    assert heard["text"] == "ابَ"
    assert heard["offsets"] == [2, 6, 7]


@needs_harness
def test_every_offset_names_the_raw_scalar_the_folded_text_kept():
    raw = "وَقَاالُۥۥ بَ"
    heard = _heard(raw, ["madd_collapse"])
    assert heard["text"] == "وَقَالُۥ بَ"
    assert heard["offsets"] == [0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 12]
    assert [_scalars(raw)[offset] for offset in heard["offsets"]] == _scalars(heard["text"])
