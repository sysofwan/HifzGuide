"""The arms' training data excludes every held-out slice (PRD #333 S4, issue #346, architect r12),
written before the code. These pin the real committed artifacts, not fixtures.

Locked: later turns may add tests but never weaken or rewrite these.

What is held out, and why each is covered
-----------------------------------------
* **tlog ``fresh.look``, ``fresh.confirm.1`` and the sealed ``fresh.confirm.2``**: the arms' tlog
  rows are ``tlog.training.v2``, the pool minus the three fresh manifests, so no row key, clip
  digest or audio path is shared. Only keys and digests are read; the sealed manifest's labels
  are not.
* **The #340 truth panel**: drawn from ``fresh.look``, so its items are look clips and, by the
  above, never training rows.
* **The #341 deliberate takes**: the owner's recordings. Their audio is written outside the
  checkout, and no stream the arms read can carry one: the arms' two sources are the tlog
  schedule and h448's Tadabur shards, and neither names a take.
* **Tadabur**: ``clean_tlog.training`` drops every barred recording (``test_exposure_clean_tlog``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tadabur import deliberate_takes, exposure, tlog_fresh, tlog_pool
from tadabur.tlog_schedule import SCHEDULE_PATH, read_schedule

TOOLS = Path(__file__).resolve().parents[1]
FRESH = TOOLS / "tadabur" / "tlog" / "fresh"
PANEL = TOOLS / "tadabur" / "truth_panel" / "worklist.jsonl"
ROLES = {"look": "look.jsonl", "confirm.1": "confirm.1.jsonl", "confirm.2": "confirm.2.jsonl"}


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@pytest.fixture(scope="module")
def v2_rows() -> list[dict]:
    return tlog_fresh.load_training_v2_rows()


@pytest.fixture(scope="module")
def fresh() -> dict[str, list[dict]]:
    return {role: _read(FRESH / name) for role, name in ROLES.items()}


@pytest.mark.parametrize("role", ROLES)
def test_no_training_row_is_a_held_out_tlog_row(v2_rows, fresh, role):
    training = {tlog_pool.row_key(row) for row in v2_rows}

    assert fresh[role]
    assert not training & {tlog_pool.row_key(row) for row in fresh[role]}


@pytest.mark.parametrize("role", ROLES)
def test_no_training_clip_is_a_held_out_clip_by_digest_or_path(v2_rows, fresh, role):
    assert not {row["audio_sha256"] for row in v2_rows} & {r["audio_sha256"] for r in fresh[role]}
    assert not {row["audio_path"] for row in v2_rows} & {r["audio_path"] for r in fresh[role]}


def test_the_training_rows_pass_the_registrys_disjointness_check_against_every_evaluation_use(
        v2_rows):
    exposure.check_row_set_disjoint(v2_rows)


def test_the_truth_panel_is_drawn_from_the_look_slice_and_so_never_trains(v2_rows, fresh):
    panel = {item["audio_sha256"] for item in _read(PANEL)}

    assert panel
    assert panel <= {row["audio_sha256"] for row in fresh["look"]}
    assert not panel & {row["audio_sha256"] for row in v2_rows}


def test_the_committed_schedule_walks_the_legacy_pool_and_the_arms_read_only_its_v2_remainder():
    """The reader binds the schedule to ``tlog.training.v2`` and skips the carved rows, so the
    schedule may be the legacy pool's while the arms still never see a fresh row."""
    registry = exposure.load_registry()
    legacy = registry.row_sets[exposure.TLOG_TRAINING]
    v2 = registry.row_sets[exposure.TLOG_TRAINING_V2]

    assert read_schedule(SCHEDULE_PATH).rows_sha256 == legacy.rows_sha256
    assert 0 < v2.count < legacy.count


def test_no_take_audio_is_in_the_checkout_or_in_any_registered_use():
    takes = TOOLS / "tadabur" / "deliberate_takes"
    audio = [path for path in takes.rglob("*") if path.suffix.lower() in {".wav", ".flac", ".mp3"}]
    assert not audio

    registered = {clip.audio_filename for clips in exposure.load_registry().clips.values()
                  for clip in clips}
    assert not {name for name in registered if "deliberate" in name.lower()}
    assert deliberate_takes.DEFAULT_OUT_DIR.parts[-1] == "deliberate-takes"
    assert TOOLS.parent not in deliberate_takes.DEFAULT_OUT_DIR.parents
