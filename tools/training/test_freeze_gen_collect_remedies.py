"""The committed remedies file the collector reads (#409; architect r28 §6, principal r13 §4).

Contract this file pins: ``training.clean_tlog_freeze.read_remedies(repo) -> tuple[dict, ...]``.

* ``docs/clean-tlog-freeze-remedies.json`` is optional. Without it the remedies are ``()``; they
  are never typed on the command line.
* With it, the file is a JSON list of ``{kind, bar, commit, date, ...}`` objects. The file must be
  committed and clean (``ValueError`` otherwise, naming it): untracked, staged but not committed,
  edited after its commit, and malformed (not JSON, not a list, not a list of objects) are all
  refused (principal r13 §4; the brief's Decisions). Each remedy's ``commit`` must be a
  commit of ``repo`` **and** must touch a ``docs/clean-tlog-preregistration-amendment-*.md`` file,
  so an owner amendment is a signed document and not only a commit id (r13 §4); otherwise
  ``ValueError`` naming the commit. The remedies come back in file order, as the file has them.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from training import clean_tlog_freeze

REMEDIES = "docs/clean-tlog-freeze-remedies.json"
AMENDMENT = "docs/clean-tlog-preregistration-amendment-2.md"


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e.x",
         "-c", "commit.gpgsign=false", *args], check=True, capture_output=True, text=True)
    return done.stdout.strip()


def _commit(root: Path, path: str, text: str) -> str:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    _git(root, "add", path)
    _git(root, "commit", "-qm", f"add {path}")
    return _git(root, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path) -> Path:
    _git(tmp_path, "init", "-q")
    _commit(tmp_path, "README.md", "x\n")
    return tmp_path


def _remedy(commit: str, bar: str = "S3") -> dict:
    return {"kind": "owner_amendment", "bar": bar, "commit": commit, "date": "2026-12-24"}


def test_no_remedies_file_means_no_remedies(repo):
    assert clean_tlog_freeze.read_remedies(repo) == ()


def test_committed_remedies_come_back_in_file_order(repo):
    amendment = _commit(repo, AMENDMENT, "an amendment\n")
    remedies = [_remedy(amendment, "S3"), _remedy(amendment, "G1")]
    _commit(repo, REMEDIES, json.dumps(remedies))

    assert clean_tlog_freeze.read_remedies(repo) == tuple(remedies)


def test_an_uncommitted_remedies_file_is_refused(repo):
    amendment = _commit(repo, AMENDMENT, "an amendment\n")
    (repo / REMEDIES).write_text(json.dumps([_remedy(amendment)]), encoding="utf-8")

    with pytest.raises(ValueError, match="remedies"):
        clean_tlog_freeze.read_remedies(repo)


def test_a_staged_but_uncommitted_remedies_file_is_refused(repo):
    amendment = _commit(repo, AMENDMENT, "an amendment\n")
    (repo / REMEDIES).write_text(json.dumps([_remedy(amendment)]), encoding="utf-8")
    _git(repo, "add", REMEDIES)

    with pytest.raises(ValueError, match="remedies"):
        clean_tlog_freeze.read_remedies(repo)


@pytest.mark.parametrize("text", [
    "", "not json", "[{\"kind\": ", "{}", "{\"kind\": \"owner_amendment\"}", "null", "\"S3\"",
    "[1]", "[\"a\"]", "[null]"])
def test_a_malformed_remedies_file_is_refused_even_when_committed(repo, text):
    _commit(repo, REMEDIES, text)

    with pytest.raises(ValueError, match="remedies"):
        clean_tlog_freeze.read_remedies(repo)


def test_an_empty_committed_list_means_no_remedies(repo):
    _commit(repo, REMEDIES, "[]\n")

    assert clean_tlog_freeze.read_remedies(repo) == ()


def test_a_remedies_file_edited_after_its_commit_is_refused(repo):
    amendment = _commit(repo, AMENDMENT, "an amendment\n")
    _commit(repo, REMEDIES, json.dumps([_remedy(amendment)]))
    (repo / REMEDIES).write_text("[]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="remedies"):
        clean_tlog_freeze.read_remedies(repo)


def test_a_remedy_naming_a_commit_that_is_not_in_the_repository_is_refused(repo):
    missing = "d" * 40
    _commit(repo, REMEDIES, json.dumps([_remedy(missing)]))

    with pytest.raises(ValueError, match=missing):
        clean_tlog_freeze.read_remedies(repo)


def test_a_remedy_whose_commit_touches_no_amendment_document_is_refused(repo):
    other = _commit(repo, "docs/notes.md", "not an amendment\n")
    _commit(repo, REMEDIES, json.dumps([_remedy(other)]))

    with pytest.raises(ValueError, match=other):
        clean_tlog_freeze.read_remedies(repo)


def test_a_remedy_without_a_date_or_commit_is_refused(repo):
    _commit(repo, REMEDIES, json.dumps([{"kind": "owner_amendment", "bar": "S3"}]))

    with pytest.raises(ValueError, match="remed"):
        clean_tlog_freeze.read_remedies(repo)
