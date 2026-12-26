"""The readout pins amendments 1, 2 and 3 by SHA-256 and reports the "not opened" attestation
(#348, PR 3b-i), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* ``training.verdict_amendments.PINS`` maps ``amendment_1``, ``amendment_2`` and ``amendment_3`` to
  the SHA-256 of ``docs/clean-tlog-preregistration-amendment-{1,2,3}.md`` as merged. The digests
  are the signed ones (amendment 1's is the freeze record's ``documents.amendment_1_sha256``;
  amendment 2's is on #348 and amendment 3's on #410) and the committed files hash to them.
* ``verdict_readout.run`` reads each amendment as a COMMITTED file of the checkout
  (``freeze_guard.REPO_ROOT``): a file that is missing, uncommitted, edited on disk or committed
  with other bytes is a ``ValueError`` naming the amendment. This holds with and without site
  files. Nothing is written to any amendment.
* The output carries ``documents``: ``{"freeze": <the freeze record's documents block>,
  "amendments": {name: {"path": <repo-relative path>, "sha256": <the pin>}}}``, so the three
  digests sit beside the freeze's own, and ``attestation``: ``{"fresh_confirm_1_not_opened":
  <the freeze's precondition>, "text": <str>}``. The text carries amendment 2 B4/B5's disclosure
  and the owner's ruling of 2026-12-26 on #348: "opened" means listened to, or decoded or graded
  for the verdict. The output stays strict JSON.
"""

from __future__ import annotations

import hashlib
import json
import re

import pytest

from training import verdict_amendments
from training import verdict_readout_fixtures as fx
from training import verdict_readout_site_fixtures as sfx

PINS = {
    "amendment_1": "52eea09a6308927cd80da2c5386791067ff3c097b72244005591eaae0faf01b6",
    "amendment_2": "88ec2c1674a689f78525282cd6ce96838dd34eef6381e2f5d4430be9a45d26a2",
    "amendment_3": "19a758bf51a97b3d21161ba9a95278cb56848516bd07a183d7cbc4355ab2113a",
}
PATHS = {name: f"docs/clean-tlog-preregistration-amendment-{name[-1]}.md" for name in PINS}


def named(name: str) -> str:
    return rf"amendment[ _-]?{name[-1]}"


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("amendments"))


def test_the_pins_are_the_signed_digests():
    assert dict(verdict_amendments.PINS) == PINS


@pytest.mark.parametrize("name", sorted(PINS))
def test_the_committed_amendment_is_the_pinned_one(name):
    assert hashlib.sha256(fx.real_amendment(name)).hexdigest() == PINS[name]


def test_the_freeze_record_pins_the_same_amendment_1():
    assert fx.record()["documents"]["amendment_1_sha256"] == PINS["amendment_1"]


def test_the_output_reports_the_three_digests_beside_the_freeze_documents(out):
    assert out["documents"]["freeze"] == fx.record()["documents"]
    assert out["documents"]["amendments"] == {
        name: {"path": PATHS[name], "sha256": PINS[name]} for name in PINS}


def test_the_output_stays_strict_json(out):
    json.dumps(out, allow_nan=False)


def test_the_attestation_carries_the_disclosure_and_the_owners_ruling(out):
    attestation = out["attestation"]
    assert attestation["fresh_confirm_1_not_opened"] is True
    text = attestation["text"]
    for needle in ("listened to", "decoded or graded", "2026-12-26", "#348"):
        assert needle in text, needle
    assert re.search(r"amendment 2", text, re.IGNORECASE)
    assert "B4" in text and "B5" in text


def test_a_run_with_site_files_reports_them_too(tmp_path):
    result = sfx.readout(tmp_path)
    assert result["documents"]["amendments"]["amendment_3"]["sha256"] == PINS["amendment_3"]
    assert result["attestation"]["fresh_confirm_1_not_opened"] is True


@pytest.mark.parametrize("name", sorted(PINS))
def test_an_amendment_committed_with_other_bytes_is_refused(tmp_path, name):
    other = fx.real_amendment(name) + b"\nA sentence the owner never signed.\n"
    with pytest.raises(ValueError, match=named(name)):
        fx.readout(tmp_path, amendments={name: other})


@pytest.mark.parametrize("name", sorted(PINS))
def test_an_amendment_that_is_not_committed_is_refused(tmp_path, name):
    with pytest.raises(ValueError, match=named(name)):
        fx.readout(tmp_path, amendments={name: None})


@pytest.mark.parametrize("name", sorted(PINS))
def test_an_amendment_on_disk_with_the_right_bytes_but_never_committed_is_refused(tmp_path, name):
    """Self-check r1 S1.2: present, byte-identical to the pin, untracked. A reader that hashed the
    working-tree file without asking Git would accept it."""
    with pytest.raises(ValueError, match=named(name)):
        fx.readout(tmp_path, amendment_uncommitted=(name,))


def test_an_uncommitted_amendment_is_refused_with_site_files_too(tmp_path):
    with pytest.raises(ValueError, match=named("amendment_1")):
        sfx.readout(tmp_path, amendment_uncommitted=("amendment_1",))


@pytest.mark.parametrize("name", sorted(PINS))
def test_an_amendment_edited_on_disk_after_its_commit_is_refused(tmp_path, name):
    with pytest.raises(ValueError, match=named(name)):
        fx.readout(tmp_path, amendment_tamper=(name,))


def test_the_same_refusal_holds_with_site_files(tmp_path):
    with pytest.raises(ValueError, match=named("amendment_2")):
        sfx.readout(tmp_path, amendments={"amendment_2": b"edited\n"})
