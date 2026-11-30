"""The 44-class snapshot and the Muraja commit it is pinned with (#347), without a built harness.

The vocabulary snapshot (``tadabur/fixtures/muraja_phoneme_vocabulary.json``) is refreshed only
together with the harness pin :data:`SUKUN_COMMIT` (Muraja 18d300b4, the squash of Muraja#296):
a snapshot from one commit and a pin to another would let the parity fixtures replay against a
vocabulary Muraja no longer has. The flag-off fixtures (``parity_fixtures.json``, recorded at the
frozen pin) must stay byte-identical; the flag-on cells live in their own file."""

from __future__ import annotations

import hashlib
import json

from muraja_harness import make_parity_fixtures as fx
from tadabur.muraja_phoneme_snapshot import load_muraja_phoneme_snapshot
from training import muraja_policy as mp

#: ``parity_fixtures.json`` as committed before #347; the flag-off cells never change.
FLAG_OFF_FIXTURES_SHA256 = "d3501ad17bc53f469f9583003a411043952d3419a4637ae2941617c632a713f8"


def test_the_snapshot_and_the_pinned_commit_agree():
    assert load_muraja_phoneme_snapshot().commit_sha == mp.SUKUN_COMMIT


def test_the_sukun_pin_is_a_full_sha_and_a_commit_of_its_own():
    assert len(mp.SUKUN_COMMIT) == 40 and set(mp.SUKUN_COMMIT) <= set("0123456789abcdef")
    assert mp.SUKUN_COMMIT not in (mp.MURAJA_COMMIT, mp.CURRENT_COMMIT)


def test_the_frozen_pin_and_the_audits_commit_stay():
    assert mp.MURAJA_COMMIT == "99c326f3fb7c6c53ff525568976c7e2442ccde3c"
    assert mp.CURRENT_COMMIT == "028bc513eeb233caa7240a5c37c423da59f3d9d7"


def test_the_flag_off_parity_fixtures_are_byte_identical_to_before():
    assert hashlib.sha256(fx.FIXTURES_PATH.read_bytes()).hexdigest() == FLAG_OFF_FIXTURES_SHA256


def test_the_recording_binary_declared_the_sukun_key():
    """The item harness built at the pin speaks protocol 3 and declares the key the cells ask
    for; ``Harness.check`` refuses a key a binary does not declare, so this is what lets the
    flag-on requests through."""
    build = json.loads(fx.SUKUN_FIXTURES_PATH.read_text(encoding="utf-8"))["build"]
    assert build["protocol_version"] == 3
    assert "modelHearsSukun" in build["scoring_keys"]


def test_the_sukun_fixtures_were_recorded_from_the_pinned_commit_with_the_flag_on():
    recorded = json.loads(fx.SUKUN_FIXTURES_PATH.read_text(encoding="utf-8"))
    assert recorded["build"]["muraja_commit"] == mp.SUKUN_COMMIT
    assert [c["case"] for c in recorded["cases"]] == [c["case"] for c in fx.SUKUN_CASES]
    for case in recorded["cases"]:
        assert {s["name"] for s in case["scorings"]} == {"strict", "balanced", "lenient"}
        assert all(s["model_hears_sukun"] is True for s in case["scorings"]), case["case"]
        assert {r["scoring"] for r in case["expected"]} == {"strict", "balanced", "lenient"}
