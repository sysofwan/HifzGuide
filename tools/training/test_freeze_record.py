"""The ``clean-tlog-freeze/1`` record schema (#348, PR 1), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* ``training.freeze_record`` owns the schema, shared by the guard, the freeze generator and the
  readout. ``SCHEMA == "clean-tlog-freeze/1"``; ``validate(record)`` returns ``None`` for a
  complete record and otherwise raises ``ValueError`` whose message names the offending key by
  its dotted path (``keepers.control.sha256``).
* Every key of architect r24 §1 is required, nested keys included. A key marked "or null" must
  still be present (``null`` is a value; absence is an error).
* ``status`` is ``"complete"`` and nothing else; ``keepers.<arm>.weights`` is ``"ema"`` and
  nothing else; ``documents.*`` equal the pinned SHA-256 of the pre-registration, amendment 1 and
  the owner-signed parent text.
* Types are checked (a string where a number belongs is refused). **No number is judged**: a
  record with any margin, SE, power or count is valid so long as its type is right.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from training import freeze_fixtures as fixtures
from training import freeze_record

DOCS = Path(__file__).resolve().parents[2] / "docs"
#: A required key's dotted path: each is deleted in turn and must be named in the refusal.
NESTED_KEYS = (
    "generator.module", "generator.git_commit",
    "documents.preregistration_sha256", "documents.amendment_1_sha256",
    "documents.signed_parent_sha256",
    "pins.muraja_commit", "pins.harness_binary_sha256", "pins.quran_db_sha256",
    "pins.base_model.hub_id", "pins.base_model.revision", "pins.h448_sha256",
    "keepers.control", "keepers.labels_sukun",
    "keepers.control.sha256", "keepers.control.step", "keepers.control.registered_steps",
    "keepers.control.weights", "keepers.control.ema_decay", "keepers.labels_sukun.config_arm",
    "statistics.replicates", "statistics.seed", "statistics.seed_int", "statistics.bound",
    "statistics.undefined_replicate", "statistics.clusters.tlog",
    "statistics.clusters.deliberate_takes", "statistics.clusters.truth_panel",
    "statistics.clusters.look_mistakes",
    "ungradable.rule",
    "tau.values", "tau.no_dial_row", "tau.replaced", "tau.owner_decision",
    "tau_s.value", "tau_s.reported",
    "h1.se_look", "h1.se_confirm_1_projected", "h1.bar_point", "h1.bar_upper",
    "g1.cells", "g1.n", "g1.x", "g1.se_bootstrap", "g1.se_binomial", "g1.se_used", "g1.p_10",
    "g1.p_15", "g1.margin_pts", "g1.stop_reason", "g1.blocks", "g1.owner_amendment",
    "g2.n_mid_word", "g2.margin_pts", "g2.planning_discordant_per_100", "g2.p_pass",
    "g3.gap_pts", "g3.se3", "g3.m3_pts", "g3.p_pass",
    "g6.se_per_1000", "g6.margin_per_1000",
    "g8.se_look", "g8.se_confirm_1", "g8.margin", "g8.h448_look_rate", "g8.discordant",
    "g8.demoted", "g8.demotion_reason", "g8.p_pass",
    "g9.se_look", "g9.demoted", "g9.demotion_reason", "g9.p_pass",
    "x1.discordant_base_h448", "x1.k", "x1.p_pass",
    "s1.population_n", "s1.ceiling_items", "s1.demoted",
    "s3.unseen_slots", "s3.demoted",
    "s4.n", "s4.ceiling_sites",
    "g7.seed", "g7.sample_size", "g7.excluded_words_from",
    "flag_cause_split.other_consonant_only_share", "flag_cause_split.tashkeel_only_share",
    "flag_cause_split.h448_only_words", "flag_cause_split.h448_only_other_consonant_only",
    "a8.lists", "a8.h448_check_sites", "a8.lists.letter_swap", "a8.lists.letter_swap.sha256",
    "a8.lists.shaddah_as_prescribed.sites", "a8.lists.mushaf_letter.clips",
    "power.per_bar", "power.product",
)
TOP_LEVEL_KEYS = tuple(fixtures.valid_record())


def _without(record: dict, dotted: str) -> dict:
    *parents, leaf = dotted.split(".")
    holder = record
    for key in parents:
        holder = holder[key]
    del holder[leaf]
    return record


def _set(record: dict, dotted: str, value) -> dict:
    *parents, leaf = dotted.split(".")
    holder = record
    for key in parents:
        holder = holder[key]
    holder[leaf] = value
    return record


def _refused(record, dotted: str) -> None:
    with pytest.raises(ValueError, match=dotted.replace(".", r"\.")):
        freeze_record.validate(record)


def test_the_schema_version_is_the_one_the_architect_chose():
    assert freeze_record.SCHEMA == "clean-tlog-freeze/1"


def test_a_complete_record_is_valid():
    assert freeze_record.validate(fixtures.valid_record()) is None


def test_a_record_read_back_from_json_is_valid():
    record = json.loads(json.dumps(fixtures.valid_record(), ensure_ascii=False))

    assert freeze_record.validate(record) is None


def test_the_fixture_lists_every_top_level_key_of_the_design():
    assert set(TOP_LEVEL_KEYS) == {
        "schema", "status", "frozen_on", "generator", "documents", "pins", "keepers", "inputs",
        "statistics", "ungradable", "tau", "tau_s", "h1", "g1", "g2", "g3", "g6", "g8", "g9",
        "x1", "s1", "s3", "s4", "g7", "flag_cause_split", "a8", "power", "remedies"}


@pytest.mark.parametrize("key", TOP_LEVEL_KEYS)
def test_a_record_missing_a_top_level_key_is_refused_naming_it(key):
    _refused(_without(fixtures.valid_record(), key), key)


@pytest.mark.parametrize("dotted", NESTED_KEYS)
def test_a_record_missing_a_nested_key_is_refused_naming_its_path(dotted):
    _refused(_without(fixtures.valid_record(), dotted), dotted)


@pytest.mark.parametrize("name", fixtures.INPUT_NAMES)
def test_a_record_missing_a_required_input_is_refused_naming_it(name):
    _refused(_without(fixtures.valid_record(), f"inputs.{name}"), f"inputs.{name}")


@pytest.mark.parametrize("name", ["fresh_confirm_1_manifest", "look_mistake_order",
                                  "arm_log_labels_sukun"])
@pytest.mark.parametrize("field", ["path", "sha256"])
def test_an_input_needs_both_its_path_and_its_sha256(name, field):
    dotted = f"inputs.{name}.{field}"
    _refused(_without(fixtures.valid_record(), dotted), dotted)


@pytest.mark.parametrize("dotted", ["tau.owner_decision", "g1.owner_amendment",
                                    "g8.demotion_reason", "g9.demotion_reason"])
def test_an_or_null_key_is_valid_as_null_and_refused_when_absent(dotted):
    record = _set(fixtures.valid_record(), dotted, None)
    assert freeze_record.validate(record) is None

    _refused(_without(record, dotted), dotted)


def test_a_replaced_tau_records_the_owner_decision():
    record = _set(fixtures.valid_record(), "tau.replaced", True)
    _set(record, "tau.owner_decision",
         {"date": "2026-12-23", "values": [1, 3, 6], "used_381": False})

    assert freeze_record.validate(record) is None


def test_a_record_with_no_remedies_has_the_key_with_an_empty_list():
    assert fixtures.valid_record()["remedies"] == []
    record = _set(fixtures.valid_record(), "remedies",
                  [{"kind": "rerun", "commit": "a" * 40, "date": "2026-12-24"}])

    assert freeze_record.validate(record) is None


@pytest.mark.parametrize("record", [[], None, "complete", 3])
def test_a_record_that_is_not_an_object_is_refused(record):
    with pytest.raises(ValueError):
        freeze_record.validate(record)


# --- fixed values ------------------------------------------------------------------------------


@pytest.mark.parametrize("schema", ["clean-tlog-freeze/2", "clean-tlog-freeze", "", None, 1])
def test_another_schema_version_is_refused(schema):
    _refused(_set(fixtures.valid_record(), "schema", schema), "schema")


@pytest.mark.parametrize("status", ["draft", "pending", "Complete", "", None, True])
def test_only_a_complete_status_is_accepted(status):
    _refused(_set(fixtures.valid_record(), "status", status), "status")


@pytest.mark.parametrize("arm", ["control", "labels_sukun"])
@pytest.mark.parametrize("weights", ["raw", "live", "EMA", None])
def test_a_keeper_is_decoded_with_its_ema_weights_and_no_other(arm, weights):
    dotted = f"keepers.{arm}.weights"
    _refused(_set(fixtures.valid_record(), dotted, weights), dotted)


@pytest.mark.parametrize("document", ["preregistration_sha256", "amendment_1_sha256",
                                      "signed_parent_sha256"])
@pytest.mark.parametrize("digest", ["0" * 64, "", None])
def test_a_pinned_document_sha256_must_equal_the_pin(document, digest):
    dotted = f"documents.{document}"
    _refused(_set(fixtures.valid_record(), dotted, digest), dotted)


def test_the_pinned_documents_are_the_committed_files():
    """The literals the tests pin are the owner-approved texts, so a pin cannot drift unseen."""
    for name, digest in (("clean-tlog-preregistration.md", fixtures.PREREGISTRATION_SHA256),
                         ("clean-tlog-preregistration-amendment-1.md",
                          fixtures.AMENDMENT_1_SHA256)):
        assert hashlib.sha256((DOCS / name).read_bytes()).hexdigest() == digest


# --- types -------------------------------------------------------------------------------------


@pytest.mark.parametrize("dotted, value", [
    ("frozen_on", "24 December 2026"),
    ("frozen_on", 20261224),
    ("statistics.replicates", "10000"),
    ("statistics.seed_int", "1234"),
    ("statistics.seed", 7),
    ("statistics.clusters", ["surah"]),
    ("keepers.control.sha256", 12345),
    ("keepers.control.step", "15060"),
    ("keepers.labels_sukun.registered_steps", 15060.5),
    ("keepers.control.ema_decay", "0.999"),
    ("pins.muraja_commit", 7),
    ("pins.base_model", "obadx/muaalem-model-v3_2"),
    ("inputs.fresh_meta", "data/fresh_meta.json"),
    ("inputs.fresh_meta.sha256", None),
    ("tau.values", "2,4,8"),
    ("tau.replaced", "no"),
    ("tau_s.reported", 0.1),
    ("g1.cells", "consonant"),
    ("g1.n", "100"),
    ("g1.se_used", "0.05"),
    ("g1.margin_pts", "-10"),
    ("g2.n_mid_word", None),
    ("g3.se3", "0.5"),
    ("g8.demoted", "false"),
    ("g9.discordant", "100"),
    ("x1.k", "60"),
    ("s1.ceiling_items", "none"),
    ("s3.demoted", 0),
    ("g7.sample_size", "100"),
    ("g7.excluded_words_from", "truth_panel_verdicts"),
    ("a8.lists", ["letter_swap"]),
    ("a8.h448_check_sites", "443"),
    ("power.per_bar", [0.9]),
    ("power.product", "0.5"),
    ("remedies", {}),
    ("ungradable.rule", "no_ayah"),
    ("generator", "training.clean_tlog_freeze"),
])
def test_a_value_of_the_wrong_type_is_refused_naming_its_key(dotted, value):
    _refused(_set(fixtures.valid_record(), dotted, value), dotted)


@pytest.mark.parametrize("dotted, value", [
    ("g1.margin_pts", -15),
    ("g2.margin_pts", -15),
    ("g1.stop_reason", "cap"),
    ("g1.x", 0),
    ("g6.margin_per_1000", 0.0),
    ("g3.p_pass", 0.0),
    ("power.product", 0.0),
    ("x1.k", 0),
])
def test_no_number_is_judged(dotted, value):
    """The guard and the readout apply the bars; the schema only types them."""
    assert freeze_record.validate(_set(fixtures.valid_record(), dotted, value)) is None
