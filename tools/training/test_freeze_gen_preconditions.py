"""Amendment 1 A5's preconditions of the freeze (#409, round 1).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``training.freeze_calc``)
--------------------------------------------------
``preconditions_section(repo, *, look_mistakes_sitting_file, deliberate_takes_sitting_file,
attest_no_arm_decoded, attest_confirm_1_sealed) -> dict`` -- the record's ``preconditions`` key
(A5: both sittings stopped, no arm decoded on evaluation audio, fresh.confirm.1 not opened;
architect r26 §8):

* each sitting's last commit is the last commit of ``repo`` that touched its (repo-relative)
  record file, ``git log -1 --format=%H -- <file>``;
* the two booleans are what the operator attests, because a machine cannot see cuda-dev's
  scratch: both attestations are required, and a ``False`` is refused by name, so a record never
  says ``true`` for something nobody attested;
* a sitting file that is not committed (missing, untracked, or changed since its last commit) is
  refused by name: its sitting has not stopped.

The scan of committed artifacts for an arm decode (r26 §8) is pinned in ``test_freeze_gen_scan.py``
(round 2): item 1 as written would also hit the fresh slices' own provenance, so only a decode
record can be a hit.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from training import freeze_calc


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e.x",
                           "-c", "commit.gpgsign=false", *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def _commit(root: Path, relative: str, text: str) -> str:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    _git(root, "add", relative)
    _git(root, "commit", "-qm", f"write {relative}")
    return _git(root, "rev-parse", "HEAD")


@pytest.fixture
def sittings(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-q")
    look = _commit(root, "look/verdicts.jsonl", "1\n")
    takes = _commit(root, "takes/log.jsonl", "1\n")
    _commit(root, "elsewhere.txt", "unrelated commit after both sittings\n")
    return root, look, takes


def _section(root, **overrides):
    arguments = {"look_mistakes_sitting_file": "look/verdicts.jsonl",
                 "deliberate_takes_sitting_file": "takes/log.jsonl",
                 "attest_no_arm_decoded": True, "attest_confirm_1_sealed": True}
    arguments.update(overrides)
    return freeze_calc.preconditions_section(root, **arguments)


def test_each_sittings_last_commit_is_the_last_one_that_touched_its_file(sittings):
    root, look, takes = sittings

    section = _section(root)

    assert section == {"look_mistakes_sitting_last_commit": look,
                       "deliberate_takes_sitting_last_commit": takes,
                       "no_arm_decoded_on_evaluation_audio": True,
                       "fresh_confirm_1_not_opened": True}


def test_a_later_sitting_commit_moves_the_recorded_commit(sittings):
    root, _, takes = sittings
    later = _commit(root, "look/verdicts.jsonl", "1\n2\n")

    section = _section(root)

    assert section["look_mistakes_sitting_last_commit"] == later
    assert section["deliberate_takes_sitting_last_commit"] == takes


@pytest.mark.parametrize(("flag", "name"), [
    ("attest_no_arm_decoded", "no_arm_decoded"),
    ("attest_confirm_1_sealed", "confirm_1"),
])
def test_an_attestation_that_is_not_made_is_refused_by_name(sittings, flag, name):
    root, _, _ = sittings

    with pytest.raises(ValueError, match=name):
        _section(root, **{flag: False})


@pytest.mark.parametrize("state", ["missing", "untracked", "modified"])
def test_a_sitting_file_that_is_not_committed_is_refused_by_name(sittings, state):
    root, _, _ = sittings
    path = root / "takes" / "log.jsonl"
    if state == "missing":
        _git(root, "rm", "-q", "takes/log.jsonl")
        _git(root, "commit", "-qm", "drop")
    elif state == "untracked":
        _git(root, "rm", "-q", "--cached", "takes/log.jsonl")
    else:
        path.write_text("edited\n", encoding="utf-8")

    with pytest.raises(ValueError, match="takes/log.jsonl"):
        _section(root)
