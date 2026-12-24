"""Helpers read the repository being generated, not the checkout holding the code (#409, S1.5).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (selfcheck r1 S1.5)
-------------------------------------------
* ``freeze_calc.hurdle_section(sizing, bar, *, fresh_meta=None)`` and
  ``freeze_calc.planning_closures(sizing, *, fresh_meta=None)``: when ``fresh_meta`` (the loaded
  ``fresh_meta`` input, a dict like ``tlog/fresh/meta.json``) is given, the sizing's
  ``confirm_scale`` is checked against **its** gating counts, never against the meta file of the
  checkout the code lives in. Without it they behave as before (the locked tests call them with
  two and one arguments).
* ``freeze_a8.a8_section(root)`` builds the Ship A exclusions from the guard files under
  ``root``: ``root/tools/tadabur/ship_a/waqf_guard.jsonl`` and ``onset_guard.jsonl``, as it
  already does for the verdicts, staged clips, sites, worklist and exposure registry. A8's
  digests then depend on those files: a root whose guard is empty gives other lists, so the
  rebuild refuses ("digest"), where reading the module checkout's own guards would not notice.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from training import freeze_a8, freeze_calc

REPO = Path(__file__).resolve().parents[2]
SIZING = json.loads((REPO / "docs" / "substitution-sizing.json").read_text(encoding="utf-8"))
META = json.loads((REPO / "tools/tadabur/tlog/fresh/meta.json").read_text(encoding="utf-8"))


def _meta(look: int, confirm_1: int) -> dict:
    meta = copy.deepcopy(META)
    meta["roles"]["fresh.look"]["gating"] = look
    meta["roles"]["fresh.confirm.1"]["gating"] = confirm_1
    return meta


def _sizing_with_scale(scale: float) -> dict:
    return {**SIZING, "confirm_scale": scale}


# --- the fresh meta ---------------------------------------------------------------------------


def test_the_given_meta_with_the_real_counts_changes_nothing():
    meta = _meta(2828, 5428)

    assert freeze_calc.planning_closures(SIZING, fresh_meta=meta) == (
        freeze_calc.planning_closures(SIZING))
    for bar in ("G8", "G9"):
        assert freeze_calc.hurdle_section(SIZING, bar, fresh_meta=meta) == (
            freeze_calc.hurdle_section(SIZING, bar))


def test_a_sizing_scaled_for_other_counts_is_refused_against_the_given_meta():
    with pytest.raises(ValueError, match="confirm_scale"):
        freeze_calc.planning_closures(SIZING, fresh_meta=_meta(2000, 4000))
    with pytest.raises(ValueError, match="confirm_scale"):
        freeze_calc.hurdle_section(SIZING, "G9", fresh_meta=_meta(2000, 4000))


def test_the_scale_is_checked_against_the_given_meta_not_the_code_checkouts():
    scaled = _sizing_with_scale(math.sqrt(2000 / 4000))

    with pytest.raises(ValueError, match="confirm_scale"):
        freeze_calc.planning_closures(scaled)                       # the checkout's own meta
    assert freeze_calc.planning_closures(scaled, fresh_meta=_meta(2000, 4000)) == (
        freeze_calc.planning_closures(SIZING))


def test_a_meta_without_gating_counts_is_refused():
    meta = copy.deepcopy(META)
    del meta["roles"]["fresh.look"]["gating"]

    with pytest.raises(ValueError, match="gating"):
        freeze_calc.planning_closures(SIZING, fresh_meta=meta)


# --- A8's guards ------------------------------------------------------------------------------

LINKED = ("tools/tadabur/ship_a/worklist.jsonl", "tools/tadabur/ship_a/sites.jsonl",
          "tools/tadabur/listening_session/verdicts.jsonl",
          "tools/tadabur/staged_audio/clips.jsonl", "tools/tadabur/exposure")
GUARDS = ("tools/tadabur/ship_a/waqf_guard.jsonl", "tools/tadabur/ship_a/onset_guard.jsonl")


def _root(tmp_path: Path, *, empty: str | None = None) -> Path:
    """A root linking the committed A8 inputs, with real guards except the ``empty`` one."""
    root = tmp_path / "root"
    for relative in (*LINKED, *GUARDS):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if empty is not None and relative.endswith(f"{empty}_guard.jsonl"):
            target.write_text("", encoding="utf-8")
        elif relative in GUARDS:
            target.write_bytes((REPO / relative).read_bytes())
        else:
            target.symlink_to(REPO / relative)
    return root


def test_a8_rebuilds_from_a_root_holding_the_real_guards(tmp_path):
    section = freeze_a8.a8_section(_root(tmp_path))

    assert section == freeze_a8.a8_section()


@pytest.mark.parametrize("empty", ["waqf", "onset"])
def test_a8_reads_the_guard_under_the_root_it_is_given(tmp_path, empty):
    root = _root(tmp_path, empty=empty)

    with pytest.raises(ValueError, match="digest"):
        freeze_a8.a8_section(root)
