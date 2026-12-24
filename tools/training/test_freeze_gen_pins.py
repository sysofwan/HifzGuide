"""The ``pins`` section of the clean-tlog freeze (#409, round 2).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
``training.freeze_calc.pins_section(sizing, *, harness_binary_sha256, quran_db_sha256) -> dict``
(prereg §3 and §6; ``freeze_record.SIGNED_CONSTANTS``):

* ``muraja_commit`` is the commit the committed substitution sizing was graded at
  (``docs/substitution-sizing.json`` ``pin_commit``, 18d300b4...: the harness the freeze regrades
  with, prereg §3); ``muraja_regression_commit`` is the sizing's ``regression_commit`` and must be
  the signed 028bc513eeb233caa7240a5c37c423da59f3d9d7, or the call raises ``ValueError``
  naming "regression".
* ``base_model`` and ``h448_sha256`` are the signed constants (prereg §1), never read from a
  file.
* ``harness_binary_sha256`` and ``quran_db_sha256`` are passed through. No committed file records
  the harness binary's digest, and the sizing's provenance records two different digests of its
  grader database (the file's and the grading content's), so the caller says which; each must be
  64 lowercase hex or the call raises ``ValueError`` naming the argument.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training import freeze_calc
from training import freeze_fixtures as fixtures
from training import freeze_record

SIZING = Path(__file__).resolve().parents[2] / "docs" / "substitution-sizing.json"
BINARY, DATABASE = "3" * 64, "4" * 64


@pytest.fixture(scope="module")
def sizing() -> dict:
    return json.loads(SIZING.read_text(encoding="utf-8"))


def _pins(sizing, **overrides) -> dict:
    arguments = {"harness_binary_sha256": BINARY, "quran_db_sha256": DATABASE, **overrides}
    return freeze_calc.pins_section(sizing, **arguments)


def test_the_pins_are_the_sizings_commits_the_signed_models_and_the_given_digests(sizing):
    pins = _pins(sizing)

    assert pins == {
        "muraja_commit": "18d300b4f9fe15da9cf50108695849fc7c7c44fd",
        "muraja_regression_commit": "028bc513eeb233caa7240a5c37c423da59f3d9d7",
        "harness_binary_sha256": BINARY,
        "quran_db_sha256": DATABASE,
        "base_model": {"hub_id": "obadx/muaalem-model-v3_2",
                       "revision": fixtures.BASE_MODEL_REVISION},
        "h448_sha256": fixtures.H448_SHA256,
    }


def test_the_muraja_commit_is_whatever_the_sizing_was_graded_at(sizing):
    pins = _pins({**sizing, "pin_commit": "b" * 40})

    assert pins["muraja_commit"] == "b" * 40


def test_a_sizing_graded_against_another_regression_commit_is_refused(sizing):
    with pytest.raises(ValueError, match="regression"):
        _pins({**sizing, "regression_commit": "c" * 40})


@pytest.mark.parametrize("key", ["pin_commit", "regression_commit"])
def test_a_sizing_without_its_commits_is_refused(sizing, key):
    without = {name: value for name, value in sizing.items() if name != key}

    with pytest.raises(ValueError, match=key):
        _pins(without)


@pytest.mark.parametrize("argument", ["harness_binary_sha256", "quran_db_sha256"])
@pytest.mark.parametrize("digest", ["", "abc", "A" * 64, "g" * 64, "3" * 63, None])
def test_a_digest_that_is_not_64_lowercase_hex_is_refused_by_name(sizing, argument, digest):
    with pytest.raises(ValueError, match=argument):
        _pins(sizing, **{argument: digest})


def test_the_pins_pass_the_schema(sizing):
    record = fixtures.valid_record()
    record["pins"] = _pins(sizing)

    assert freeze_record.validate(record) is None


def test_the_same_inputs_give_the_same_pins(sizing):
    assert _pins(sizing) == _pins(sizing)
