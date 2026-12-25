"""Every registered row is in the readout, computed or listed as not yet available (#348, PR 2),
written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* ``training.verdict_registry.ROWS`` maps a row id to a ``Row`` with ``role`` (``headline``,
  ``guard``, ``ceiling``, ``reported``, ``feeds_rule_2c`` or ``rule``) and the signed section
  that registers it. ``check_complete(rows)`` raises ``ValueError`` naming every registry id
  missing from ``rows`` and every id in ``rows`` the registry does not know.
* The readout (``verdict_readout.run``) returns ``rows`` keyed by registry id, each with
  ``status`` ``"computed"`` or ``"not_yet_available"`` (the latter with a non-empty ``reason``), and
  its ``role``. A row added to the registry that the readout does not produce fails the run.
* Ids are derived from the pinned documents: every table id of pre-registration §5 (H, G, X, S),
  S2 of §8 and every amendment section (A1-A8) is either a registry id or listed here as one that
  has no row of its own; a new id in a pinned document fails this test until it is decided.
* PR 2 computes the word and slot rows; every other row is at least listed as not yet available
  (PR 3 flips the site rows, A8 and the ship rule; this file says only that PR 2's rows are
  computed and that nothing is silently absent).
* H4 feeds ship rule 5.4 2(c) and nothing else; H5, the drop rates and A8 are reported only.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from training import freeze_record
from training import verdict_readout_fixtures as fx
from training import verdict_registry

DOCS = Path(__file__).resolve().parents[2] / "docs"
PREREGISTRATION = DOCS / "clean-tlog-preregistration.md"
AMENDMENT = DOCS / "clean-tlog-preregistration-amendment-1.md"

ROLES = {
    "H1": "headline", "H2": "reported", "H3": "reported", "H4": "feeds_rule_2c",
    "H5": "reported",
    **{f"G{n}": "guard" for n in range(1, 10)},
    "X1": "ceiling", "X2": "ceiling", "S1": "ceiling", "S3": "ceiling", "S4": "ceiling",
    "S2": "reported", "A3": "reported", "A4": "reported", "A8": "reported",
    "DROP_RATES": "reported", "GRADED_COVERAGE": "reported", "H1_PER_1000_WORDS": "reported",
    "PER_MARK": "reported", "OP_CLASSES": "reported", "PER_PAIR": "reported",
    "HARAKA_AGREEMENT": "reported", "RESIDUE_TRIGGERS": "reported",
    "STILL_LEARNING": "reported", "PLANTS": "reported", "TAU_S_REPORTED": "reported",
    "FINAL_WASL": "reported", "NONE_STRATUM": "reported", "CONFIRM_1_FRAME": "reported",
    "TASHKEEL_CELL": "reported",
    "RULE_2": "rule", "RULE_3": "rule", "RULE_4": "rule", "RULE_5": "rule",
}
#: Amendment sections with no row of their own: A1/A2 are records, A5 is the freeze's timing,
#: A7 says what did not change; A6 is G3's sign and H5's outcomes, tested with those rows.
AMENDMENT_WITHOUT_ROW = {"A1", "A2", "A5", "A6", "A7"}
PR2_COMPUTED = {"H1", "H2", "H3", "H4", "H5", "G3", "G4", "G5", "G6", "G8", "G9",
                "DROP_RATES", "GRADED_COVERAGE", "A3", "A4"}


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("registry"))


def test_the_pinned_documents_are_the_ones_the_registry_was_derived_from():
    assert hashlib.sha256(PREREGISTRATION.read_bytes()).hexdigest() == \
        freeze_record.PREREGISTRATION_SHA256
    assert hashlib.sha256(AMENDMENT.read_bytes()).hexdigest() == freeze_record.AMENDMENT_1_SHA256


def test_every_table_id_of_the_signed_documents_is_a_registry_row_or_explained():
    text = PREREGISTRATION.read_text(encoding="utf-8")
    ids = set(re.findall(r"^\| ([HGXS]\d) \|", text, flags=re.M))
    ids |= set(re.findall(r"\*\*(S2) ", text))
    ids |= set(re.findall(r"^## (A\d)\.", AMENDMENT.read_text(encoding="utf-8"), flags=re.M))
    assert ids >= {"H1", "H5", "G1", "G9", "X1", "X2", "S1", "S3", "S4", "S2", "A3", "A8"}
    assert ids - AMENDMENT_WITHOUT_ROW <= set(verdict_registry.ROWS)
    assert not (AMENDMENT_WITHOUT_ROW & set(verdict_registry.ROWS))


def test_the_registry_holds_exactly_the_rows_with_their_roles():
    assert {row_id: row.role for row_id, row in verdict_registry.ROWS.items()} == ROLES


def test_check_complete_names_a_missing_and_an_unknown_row():
    complete = {row_id: {} for row_id in verdict_registry.ROWS}
    verdict_registry.check_complete(complete)
    missing = {k: v for k, v in complete.items() if k not in ("G6", "X2")}
    with pytest.raises(ValueError, match=r"G6.*X2|X2.*G6"):
        verdict_registry.check_complete(missing)
    with pytest.raises(ValueError, match="ZZ9"):
        verdict_registry.check_complete({**complete, "ZZ9": {}})


def test_the_readout_lists_every_registered_row_with_its_role(readout):
    assert set(readout["rows"]) == set(ROLES)
    assert {row_id: row["role"] for row_id, row in readout["rows"].items()} == ROLES


def test_the_word_and_slot_rows_are_computed_and_no_row_is_silently_absent(readout):
    for row_id, row in readout["rows"].items():
        assert row["status"] in ("computed", "not_yet_available"), row_id
        if row["status"] == "computed":
            assert "value" in row, row_id
        else:
            assert row["reason"].strip(), row_id
    for row_id in PR2_COMPUTED:
        assert readout["rows"][row_id]["status"] == "computed", row_id


def test_a_row_added_to_the_registry_but_not_to_the_readout_fails_the_run(tmp_path, monkeypatch):
    monkeypatch.setitem(verdict_registry.ROWS, "ZZ_NEW", verdict_registry.ROWS["H1"])
    with pytest.raises(ValueError, match="ZZ_NEW"):
        fx.readout(tmp_path)


def test_only_h4_feeds_a_decision_besides_the_bars(readout):
    reported_only = {row_id for row_id, row in readout["rows"].items()
                     if row["role"] == "reported"}
    assert {"H2", "H3", "H5", "DROP_RATES", "A8"} <= reported_only
    assert readout["rows"]["H4"]["role"] == "feeds_rule_2c"
    for arm in fx.ARMS:
        verdicts = set(readout["verdicts"][arm])
        assert {"H1", "G3", "G4", "G5", "G6", "G8", "G9"} <= verdicts
        assert not verdicts & {"H2", "H3", "H4", "H5", "DROP_RATES", "A8", "S2"}
