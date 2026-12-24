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
* Types are checked (a string where a number belongs is refused).
* ``validate`` re-derives no statistic and adds no bar, but it checks the identities between keys
  that the owner-signed rules state (principal r11 §4): a keeper's step is the registered and
  the committed arm file's; G1's margin follows its power; G2's follows n; S4 mirrors G2; margins
  follow SEs; demotions follow their thresholds; ceilings follow populations; every bar with a
  margin has power >= 0.85 unless a remedy of kind ``owner_amendment`` names it; the A8 list
  digests are the amendment's. A float identity is compared with ``math.isclose``. A refusal
  names the offending key, or the common parent of the keys it relates (``keepers.control``).
* Principal r11 §3's keys are required: the keepers' completion/run-config/provenance digests,
  ``pins.muraja_regression_commit``, the further inputs (arm files, label-set manifest, X2's
  references, the look-mistake frame, Ship A's sites and guards, staged-audio registry, the G1
  power record, ``exposure_registry.files``), ``decode`` (a fingerprint per baseline decode set),
  ``preconditions`` (A5), ``g1.listening_minutes`` and ``power.h4`` / ``power.h5`` (reported).
* Reviewer r1 (R1.3, R1.5, R1.6, R1.8) tightens that: ``tau_s`` is the signed schedule (value 0.5,
  reported [0.1, 0.9]) and nothing else; no number anywhere is NaN or infinite; a bar's power is
  one number (``power.per_bar.<BAR>`` equals the bar's own ``p_pass`` for G2, G3, G8, G9 and X1);
  the keepers' steps and ``inputs.arm_file_<arm>.sha256`` are bound to the arm files **as
  committed at HEAD** (read through ``freeze_record.ARMS_DIR``'s git checkout, never the working
  tree); every digest is 64 lowercase hex and every commit id 7-40 lowercase hex, so an empty or
  malformed identifier is refused.
* A G1 margin outside what the power rules give is recorded only with a dated owner amendment
  ``g1.owner_amendment = {date, margin_pts, reason}`` whose ``margin_pts`` is ``g1.margin_pts``.
"""

from __future__ import annotations

import hashlib
import json
import math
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
    "keepers.control.completion_sha256", "keepers.control.run_config_sha256",
    "keepers.control.provenance_sha256", "keepers.labels_sukun.completion_sha256",
    "keepers.labels_sukun.run_config_sha256", "keepers.labels_sukun.provenance_sha256",
    "pins.muraja_regression_commit", "inputs.exposure_registry.files",
    "decode.fresh_look", "decode.deliberate_takes", "decode.qdat",
    "decode.qdat.mode", "decode.qdat.weights_dtype", "decode.qdat.batch_size",
    "decode.qdat.device_type", "decode.qdat.autocast",
    "preconditions.look_mistakes_sitting_last_commit",
    "preconditions.deliberate_takes_sitting_last_commit",
    "preconditions.no_arm_decoded_on_evaluation_audio", "preconditions.fresh_confirm_1_not_opened",
    "g1.listening_minutes", "power.h4", "power.h5",
    "statistics.replicates", "statistics.seed", "statistics.seed_int", "statistics.bound",
    "statistics.undefined_replicate", "statistics.clusters.tlog",
    "statistics.clusters.deliberate_takes", "statistics.clusters.truth_panel",
    "statistics.clusters.look_mistakes", "statistics.clusters.qdat",
    "ungradable.rule",
    "tau.values", "tau.no_dial_row", "tau.replaced", "tau.owner_decision",
    "tau_s.value", "tau_s.reported",
    "h1.se_look", "h1.se_confirm_1_projected", "h1.bar_point", "h1.bar_upper",
    "g1.cells", "g1.n", "g1.x", "g1.se_bootstrap", "g1.se_binomial", "g1.se_used", "g1.p_10",
    "g1.p_15", "g1.margin_pts", "g1.stop_reason", "g1.blocks", "g1.owner_amendment",
    "g2.n_mid_word", "g2.margin_pts", "g2.planning_discordant_per_100", "g2.p_pass",
    "g3.gap_pts", "g3.se3", "g3.se3_look", "g3.m3_pts", "g3.p_pass",
    "g6.se_per_1000", "g6.margin_per_1000",
    "g8.se_look", "g8.se_confirm_1", "g8.margin", "g8.h448_look_rate", "g8.discordant",
    "g8.demoted", "g8.demotion_reason", "g8.p_pass",
    "g9.se_look", "g9.demoted", "g9.demotion_reason", "g9.p_pass",
    "x1.discordant_base_h448", "x1.k", "x1.p_pass",
    "s1.population_n", "s1.ceiling_items", "s1.demoted", "s1.engine",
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
        "decode", "preconditions", "statistics", "ungradable", "tau", "tau_s", "h1", "g1", "g2", "g3", "g6", "g8", "g9",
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
    _set(record, "tau.values", [1, 3, 6])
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
    ("s1.ceiling_items", [1]),
    ("s4.ceiling_sites", []),
    ("keepers.control.completion_sha256", 7),
    ("pins.muraja_regression_commit", 28),
    ("inputs.exposure_registry.files", {"path": "x"}),
    ("decode.qdat", "bf16"),
    ("decode.qdat.batch_size", "16"),
    ("decode.fresh_look.autocast", "yes"),
    ("preconditions.fresh_confirm_1_not_opened", "true"),
    ("preconditions.look_mistakes_sitting_last_commit", 7),
    ("g1.listening_minutes", "120"),
    ("power.h4", "0.8"),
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
    ("g1.x", 0),
    ("power.h4", 0.1),
    ("power.h5", 0.0),
    ("h1.se_look", 5.0),
    ("g8.h448_look_rate", 0.9),
    ("flag_cause_split.tashkeel_only_share", 0.99),
])
def test_a_number_that_no_signed_rule_relates_to_another_is_not_judged(dotted, value):
    """The guard and the readout apply the bars; the schema only types them."""
    assert freeze_record.validate(_set(fixtures.valid_record(), dotted, value)) is None


# --- the signed rule identities (principal r11 §4) -----------------------------------------------


def _accepted(record) -> None:
    assert freeze_record.validate(record) is None


def _with_g2(record: dict, n: int, margin_pts: int) -> dict:
    record["g2"], record["s4"] = fixtures.g2_and_s4(n, margin_pts)
    return record


def _with_g1(record: dict, **fields) -> dict:
    record["g1"].update(fields)
    return record


KEEPER_BREAKS = {
    "step is not the registered steps": lambda keeper: keeper.update(step=15059),
    "registered steps differ from the arm file": lambda keeper: keeper.update(
        registered_steps=15059),
    "both differ from the arm file": lambda keeper: keeper.update(step=15000,
                                                                   registered_steps=15000),
    "ema decay is not 0.999": lambda keeper: keeper.update(ema_decay=0.99),
    "config arm is the other arm": lambda keeper: keeper.update(config_arm="other"),
}


@pytest.mark.parametrize("arm", ["control", "labels_sukun"])
@pytest.mark.parametrize("name", sorted(KEEPER_BREAKS))
def test_a_keeper_that_breaks_a_signed_rule_is_refused(arm, name):
    record = fixtures.valid_record()
    KEEPER_BREAKS[name](record["keepers"][arm])

    _refused(record, f"keepers.{arm}")


def test_a_keeper_whose_config_arm_is_the_other_arms_is_refused():
    record = _set(fixtures.valid_record(), "keepers.control.config_arm", "labels_sukun")

    _refused(record, "keepers.control")


def test_g1_takes_the_larger_of_its_two_standard_errors():
    _refused(_with_g1(fixtures.valid_record(), se_used=0.04), "g1.se_used")
    _refused(_with_g1(fixtures.valid_record(), se_used=0.06), "g1.se_used")
    _accepted(_with_g1(fixtures.valid_record(), se_bootstrap=0.03, se_binomial=0.07, se_used=0.07))


@pytest.mark.parametrize("fields", [
    {"p_10": 0.85, "margin_pts": -10},
    {"p_10": 0.5, "p_15": 0.85, "margin_pts": -15},
    {"p_10": 0.5, "p_15": 0.9, "margin_pts": -15},
])
def test_g1_margin_follows_its_power(fields):
    record = _with_g1(fixtures.valid_record(), **fields)
    record["power"]["per_bar"]["G1"] = record["g1"][
        "p_10" if record["g1"]["margin_pts"] == -10 else "p_15"]
    _accepted(fixtures.reprice(record))


@pytest.mark.parametrize("fields", [
    {"p_10": 0.9, "margin_pts": -15},
    {"p_10": 0.5, "p_15": 0.9, "margin_pts": -10},
    {"p_10": 0.8499, "p_15": 0.9, "margin_pts": -10},
    {"p_10": 0.5, "p_15": 0.9, "margin_pts": -20},
])
def test_a_g1_margin_that_its_power_does_not_give_is_refused(fields):
    _refused(_with_g1(fixtures.valid_record(), **fields), "g1.margin_pts")


AMENDMENT = {"date": "2026-12-24", "margin_pts": -20, "reason": "power fell short at -15"}


def test_a_g1_margin_neither_power_check_gives_needs_a_dated_owner_amendment():
    record = _with_g1(fixtures.valid_record(), p_10=0.5, p_15=0.6, margin_pts=-20)
    _refused(record, "g1.owner_amendment")

    record["g1"]["owner_amendment"] = dict(AMENDMENT)
    _accepted(record)


def test_a_g1_owner_amendment_names_its_date():
    amendment = {key: value for key, value in AMENDMENT.items() if key != "date"}
    record = _with_g1(fixtures.valid_record(), p_10=0.5, p_15=0.6, margin_pts=-20,
                      owner_amendment=amendment)

    _refused(record, "g1.owner_amendment.date")


def test_g1_stops_below_30_only_at_the_listening_cap():
    _refused(_with_g1(fixtures.valid_record(), n=29, stop_reason="power"), "g1.n")
    _accepted(_with_g1(fixtures.valid_record(), n=29, stop_reason="cap",
                       listening_minutes=240))
    _accepted(_with_g1(fixtures.valid_record(), n=30, stop_reason="power"))


@pytest.mark.parametrize("n, margin_pts", [(100, -20), (159, -20), (160, -15), (200, -15)])
def test_g2_margin_follows_n_and_s4_follows_g2(n, margin_pts):
    _accepted(_with_g2(fixtures.valid_record(), n, margin_pts))


@pytest.mark.parametrize("n, margin_pts", [(99, -20), (201, -15)])
def test_g2_n_is_between_100_and_200(n, margin_pts):
    _refused(_with_g2(fixtures.valid_record(), n, margin_pts), "g2.n_mid_word")


@pytest.mark.parametrize("n, margin_pts", [(100, -15), (159, -15), (160, -20), (200, -20)])
def test_a_g2_margin_that_n_does_not_give_is_refused(n, margin_pts):
    _refused(_with_g2(fixtures.valid_record(), n, margin_pts), "g2.margin_pts")


def test_s4_has_g2s_n_and_a_ceiling_of_five_percent_rounded_down():
    _refused(_set(fixtures.valid_record(), "s4.n", 101), "s4.n")
    _refused(_set(fixtures.valid_record(), "s4.ceiling_sites", 6), "s4.ceiling_sites")
    _refused(_set(fixtures.valid_record(), "s4.ceiling_sites", 4), "s4.ceiling_sites")
    record = _with_g2(fixtures.valid_record(), 159, -20)
    assert record["s4"]["ceiling_sites"] == 7
    _set(record, "s4.ceiling_sites", 8)
    _refused(record, "s4.ceiling_sites")


@pytest.mark.parametrize("k, valid", [(2, False), (3, True)])
def test_x1_needs_at_least_three_discordant_sides(k, valid):
    record = _set(fixtures.valid_record(), "x1.k", k)
    if valid:
        _accepted(record)
    else:
        _refused(record, "x1.k")


def test_g3_g6_margins_are_their_standard_errors_times_the_signed_multiples():
    _refused(_set(fixtures.valid_record(), "g3.m3_pts", 5.0), "g3.m3_pts")
    _refused(_set(fixtures.valid_record(), "g6.margin_per_1000", 2.0), "g6.margin_per_1000")
    record = _set(fixtures.valid_record(), "g3.gap_pts", 2.0)
    _refused(record, "g3.m3_pts")
    _set(record, "g3.m3_pts", 2.0 + 3.6 * record["g3"]["se3"])
    _accepted(record)
    record = _set(fixtures.valid_record(), "g6.se_per_1000", 2.0)
    _set(record, "g6.margin_per_1000", 3.0 * 2.0)
    _accepted(record)


@pytest.mark.parametrize("bar", ["g8", "g9"])
class TestHurdles:
    def test_the_margin_is_3_6_standard_errors_of_confirm_1(self, bar):
        record = fixtures.valid_record()
        record[bar]["margin"] = 0.05
        _refused(record, f"{bar}.margin")
        record[bar] = fixtures.hurdle(se_confirm_1=0.02)
        _accepted(record)

    def test_a_margin_above_the_h448_rate_demotes(self, bar):
        record = fixtures.valid_record()
        record[bar] = fixtures.hurdle(se_confirm_1=0.1, h448_look_rate=0.3)
        _refused(record, f"{bar}.demoted")
        record[bar] = fixtures.hurdle(se_confirm_1=0.1, h448_look_rate=0.3, demoted=True,
                                      demotion_reason="margin above h448's look rate")
        _accepted(fixtures.reprice(record))

    def test_fewer_than_ten_discordant_demotes(self, bar):
        record = fixtures.valid_record()
        record[bar] = fixtures.hurdle(discordant=9)
        _refused(record, f"{bar}.demoted")
        record[bar] = fixtures.hurdle(discordant=9, demoted=True, demotion_reason="sparse")
        _accepted(fixtures.reprice(record))
        record[bar] = fixtures.hurdle(discordant=10)
        _accepted(fixtures.reprice(record))

    def test_nothing_else_demotes(self, bar):
        record = fixtures.valid_record()
        record[bar] = fixtures.hurdle(demoted=True, demotion_reason="no reason the rule knows")

        _refused(record, f"{bar}.demoted")


@pytest.mark.parametrize("population_n, ceiling, demoted", [
    (100, 10, False), (109, 10, False), (20, 2, False), (19, 1, True), (0, 0, True)])
def test_s1_ceiling_and_demotion_follow_its_population(population_n, ceiling, demoted):
    record = fixtures.valid_record()
    record["s1"] = {"population_n": population_n, "ceiling_items": ceiling, "demoted": demoted,
                    "engine": "harness"}

    _accepted(record)


@pytest.mark.parametrize("population_n, ceiling, demoted, key", [
    (100, 11, False, "s1.ceiling_items"), (109, 11, False, "s1.ceiling_items"),
    (100, 9, False, "s1.ceiling_items"), (19, 1, False, "s1.demoted"),
    (20, 2, True, "s1.demoted")])
def test_an_s1_entry_the_rule_does_not_give_is_refused(population_n, ceiling, demoted, key):
    record = fixtures.valid_record()
    record["s1"] = {"population_n": population_n, "ceiling_items": ceiling, "demoted": demoted,
                    "engine": "harness"}

    _refused(record, key)


@pytest.mark.parametrize("unseen_slots, demoted, valid", [
    (200, False, True), (199, True, True), (199, False, False), (200, True, False)])
def test_s3_is_demoted_below_200_unseen_slots(unseen_slots, demoted, valid):
    record = fixtures.valid_record()
    record["s3"] = {**record["s3"], "unseen_slots": unseen_slots, "demoted": demoted}
    if valid:
        _accepted(record)
    else:
        _refused(record, "s3.demoted")


def test_tau_has_three_values_and_they_are_2_4_8_unless_replaced():
    _refused(_set(fixtures.valid_record(), "tau.values", [2, 4]), "tau.values")
    _refused(_set(fixtures.valid_record(), "tau.values", [2, 4, 8, 16]), "tau.values")
    _refused(_set(fixtures.valid_record(), "tau.values", [1, 3, 6]), "tau.values")


def test_a_replaced_tau_needs_the_owner_decision():
    record = _set(fixtures.valid_record(), "tau.replaced", True)
    _set(record, "tau.values", [1, 3, 6])

    _refused(record, "tau.owner_decision")


def test_a_replaced_tau_still_has_three_values():
    record = _set(fixtures.valid_record(), "tau.replaced", True)
    _set(record, "tau.owner_decision", {"date": "2026-12-23", "values": [1, 3], "used_381": False})
    _set(record, "tau.values", [1, 3])

    _refused(record, "tau.values")


def test_every_bar_has_power_at_least_85_percent_unless_an_owner_amendment_names_it():
    record = fixtures.valid_record()
    record["power"]["per_bar"]["G3"] = record["g3"]["p_pass"] = 0.849
    _refused(fixtures.reprice(record), "power.per_bar")

    record["power"]["per_bar"]["G3"] = record["g3"]["p_pass"] = 0.85
    _accepted(fixtures.reprice(record))


@pytest.mark.parametrize("remedy, valid", [
    ({"kind": "owner_amendment", "bar": "G3", "commit": "a" * 40, "date": "2026-12-24"}, True),
    ({"kind": "owner_amendment", "bar": "G1", "commit": "a" * 40, "date": "2026-12-24"}, False),
    ({"kind": "rerun", "bar": "G3", "commit": "a" * 40, "date": "2026-12-24"}, False),
])
def test_a_remedy_excuses_only_the_bar_it_names_and_only_as_an_owner_amendment(remedy, valid):
    record = fixtures.valid_record()
    record["power"]["per_bar"]["G3"] = record["g3"]["p_pass"] = 0.5
    record["remedies"] = [remedy]
    fixtures.reprice(record)
    if valid:
        _accepted(record)
    else:
        _refused(record, "power.per_bar")


@pytest.mark.parametrize("name", fixtures.LIST_NAMES)
def test_an_a8_list_digest_must_be_the_amendments(name):
    dotted = f"a8.lists.{name}.sha256"
    _refused(_set(fixtures.valid_record(), dotted, "0" * 64), dotted)


@pytest.mark.parametrize("condition", ["no_arm_decoded_on_evaluation_audio",
                                       "fresh_confirm_1_not_opened"])
def test_an_a5_condition_that_does_not_hold_is_refused(condition):
    dotted = f"preconditions.{condition}"
    _refused(_set(fixtures.valid_record(), dotted, False), dotted)


def test_the_fixture_derives_its_floats_by_the_stated_identities():
    record = fixtures.valid_record()

    assert math.isclose(record["g3"]["m3_pts"], record["g3"]["gap_pts"] + 3.6 * record["g3"]["se3"])
    assert math.isclose(record["g8"]["margin"], 3.6 * record["g8"]["se_confirm_1"])


# --- reviewer r1: R1.3 the signed sukun gate schedule -----------------------------------------------


@pytest.mark.parametrize("value", [0.7, 0.4, 0.51, 0.0, 1.0, 5])
def test_tau_s_value_is_the_signed_0_5_and_nothing_else(value):
    _refused(_set(fixtures.valid_record(), "tau_s.value", value), "tau_s.value")


@pytest.mark.parametrize("reported", [[0.2, 0.8], [0.1], [0.9, 0.1], [0.1, 0.9, 0.5], [], [0.1, 0.5]])
def test_tau_s_reported_are_the_signed_0_1_and_0_9_and_nothing_else(reported):
    _refused(_set(fixtures.valid_record(), "tau_s.reported", reported), "tau_s.reported")


# --- R1.5: no non-finite number, one probability per bar ---------------------------------------------

NON_FINITE = [float("nan"), float("inf"), float("-inf")]


@pytest.mark.parametrize("value", NON_FINITE, ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("dotted", [
    "power.per_bar.G3", "power.per_bar.G1", "power.product", "power.h4", "g3.p_pass", "g1.p_10",
    "g1.se_bootstrap", "g6.se_per_1000", "h1.se_look", "h1.bar_point", "tau_s.value",
    "flag_cause_split.tashkeel_only_share", "x1.p_pass", "g8.se_confirm_1", "g8.h448_look_rate"])
def test_a_non_finite_number_is_refused_wherever_it_is(dotted, value):
    _refused(_set(fixtures.valid_record(), dotted, value), dotted)


def test_a_record_read_back_from_json_with_a_nan_is_refused():
    text = json.dumps(fixtures.valid_record()).replace('"G3": 0.9', '"G3": NaN')
    assert "NaN" in text

    _refused(json.loads(text), "power.per_bar.G3")


BAR_SECTIONS = {"G2": "g2", "G3": "g3", "G8": "g8", "G9": "g9", "X1": "x1"}


@pytest.mark.parametrize("bar", BAR_SECTIONS)
def test_a_bars_power_is_one_number_in_both_places(bar):
    section = BAR_SECTIONS[bar]
    record = fixtures.valid_record()
    record[section]["p_pass"] = 0.0

    with pytest.raises(ValueError, match=rf"{section}\.p_pass|power\.per_bar\.{bar}"):
        freeze_record.validate(record)

    record["power"]["per_bar"][bar] = 0.0
    fixtures.reprice(record)
    with pytest.raises(ValueError, match=rf"power\.per_bar|{section}\.p_pass"):
        freeze_record.validate(record)  # now agreeing, and below 0.85 with no remedy

    record["remedies"] = [{"kind": "owner_amendment", "bar": bar, "commit": "a" * 40,
                           "date": "2026-12-24"}]
    _accepted(record)


@pytest.mark.parametrize("bar", BAR_SECTIONS)
def test_a_per_bar_power_below_its_sections_p_pass_is_refused_even_when_the_section_is_high(bar):
    record = fixtures.valid_record()
    record["power"]["per_bar"][bar] = 0.5
    record["remedies"] = [{"kind": "owner_amendment", "bar": bar, "commit": "a" * 40,
                           "date": "2026-12-24"}]
    fixtures.reprice(record)

    with pytest.raises(ValueError, match=rf"{BAR_SECTIONS[bar]}\.p_pass|power\.per_bar\.{bar}"):
        freeze_record.validate(record)


# --- R1.6: arm steps and arm-file digests are the arm files as committed ----------------------------


def _arms_checkout(tmp_path, monkeypatch, *, steps: int = fixtures.ARM_STEPS) -> Path:
    """A throwaway git checkout whose committed arm files register ``steps``; ``ARMS_DIR`` is
    pointed at it, so no real arm file or checkpoint is involved."""
    import subprocess

    root = tmp_path / "arms-checkout"
    arms = root / "tools" / "training" / "arms"
    arms.mkdir(parents=True)
    for arm in ("control", "labels_sukun"):
        (arms / f"{arm}.json").write_text(
            json.dumps({"arm": arm, "steps": steps, "ema_decay": 0.999}, sort_keys=True) + "\n",
            encoding="utf-8")
    git = ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=t@example.com",
           "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q"], check=True, capture_output=True)
    subprocess.run([*git, "add", "."], check=True, capture_output=True)
    subprocess.run([*git, "commit", "-qm", "arms"], check=True, capture_output=True)
    monkeypatch.setattr(freeze_record, "ARMS_DIR", arms)
    return arms


def _bound_record(arms: Path, *, steps: int = fixtures.ARM_STEPS) -> dict:
    """A record whose keepers and arm-file digests follow the arm files committed in ``arms``."""
    import subprocess

    record = fixtures.valid_record()
    for arm in ("control", "labels_sukun"):
        committed = subprocess.run(["git", "-C", str(arms.parents[2]), "show",
                                    f"HEAD:tools/training/arms/{arm}.json"],
                                   check=True, capture_output=True).stdout
        record["inputs"][f"arm_file_{arm}"]["sha256"] = hashlib.sha256(committed).hexdigest()
        record["keepers"][arm].update(step=steps, registered_steps=steps)
    return record


def _drift(arms: Path, steps: int = 5) -> None:
    """Edit the working-tree arm files without committing."""
    for arm in ("control", "labels_sukun"):
        (arms / f"{arm}.json").write_text(
            json.dumps({"arm": arm, "steps": steps, "ema_decay": 0.999}, sort_keys=True) + "\n",
            encoding="utf-8")


def test_a_record_that_follows_the_committed_arm_files_is_valid(tmp_path, monkeypatch):
    arms = _arms_checkout(tmp_path, monkeypatch)

    _accepted(_bound_record(arms))


def test_local_drift_in_the_arm_files_does_not_change_what_is_valid(tmp_path, monkeypatch):
    arms = _arms_checkout(tmp_path, monkeypatch)
    record = _bound_record(arms)
    _drift(arms, steps=5)

    _accepted(record)


@pytest.mark.parametrize("arm", ["control", "labels_sukun"])
def test_a_record_naming_the_drifted_steps_is_refused(tmp_path, monkeypatch, arm):
    arms = _arms_checkout(tmp_path, monkeypatch)
    _drift(arms, steps=5)
    record = _bound_record(arms)
    record["keepers"][arm].update(step=5, registered_steps=5)

    _refused(record, f"keepers.{arm}")


@pytest.mark.parametrize("arm", ["control", "labels_sukun"])
def test_a_record_binding_the_drifted_arm_file_bytes_is_refused(tmp_path, monkeypatch, arm):
    arms = _arms_checkout(tmp_path, monkeypatch)
    record = _bound_record(arms)
    _drift(arms, steps=5)
    record["inputs"][f"arm_file_{arm}"]["sha256"] = hashlib.sha256(
        (arms / f"{arm}.json").read_bytes()).hexdigest()

    _refused(record, f"inputs.arm_file_{arm}")


@pytest.mark.parametrize("arm", ["control", "labels_sukun"])
def test_an_arm_file_digest_that_is_not_the_committed_one_is_refused(tmp_path, monkeypatch, arm):
    arms = _arms_checkout(tmp_path, monkeypatch)
    record = _bound_record(arms)
    record["inputs"][f"arm_file_{arm}"]["sha256"] = "a" * 64

    _refused(record, f"inputs.arm_file_{arm}")


def test_a_record_registering_other_steps_than_the_committed_arm_files_is_refused(
        tmp_path, monkeypatch):
    arms = _arms_checkout(tmp_path, monkeypatch, steps=15000)
    record = _bound_record(arms, steps=fixtures.ARM_STEPS)

    _refused(record, "keepers.control")


def test_a_committed_arm_file_that_registers_other_steps_is_followed(tmp_path, monkeypatch):
    """The 15,060 is the committed files', not a constant of the schema."""
    arms = _arms_checkout(tmp_path, monkeypatch, steps=15000)

    _accepted(_bound_record(arms, steps=15000))


# --- R1.8: identifiers are digests and commits, not just strings --------------------------------------

DIGEST_PATHS = (
    "pins.harness_binary_sha256", "pins.quran_db_sha256", "pins.h448_sha256",
    "keepers.control.sha256", "keepers.labels_sukun.sha256",
    "keepers.control.completion_sha256", "keepers.control.run_config_sha256",
    "keepers.control.provenance_sha256", "keepers.labels_sukun.completion_sha256",
    "keepers.labels_sukun.run_config_sha256", "keepers.labels_sukun.provenance_sha256",
    "inputs.label_set_manifest.sha256", "inputs.fresh_meta.sha256",
    "inputs.exposure_registry.sha256", "inputs.arm_log_control.sha256",
)
COMMIT_PATHS = (
    "generator.git_commit", "pins.muraja_commit", "pins.muraja_regression_commit",
    "pins.base_model.revision", "preconditions.look_mistakes_sitting_last_commit",
    "preconditions.deliberate_takes_sitting_last_commit",
)


@pytest.mark.parametrize("digest", ["", " ", "abc", "g" * 64, "A" * 64, "a" * 63, "a" * 65],
                         ids=["empty", "blank", "short", "not hex", "uppercase", "63", "65"])
@pytest.mark.parametrize("dotted", DIGEST_PATHS)
def test_a_digest_that_is_not_64_lowercase_hex_is_refused(dotted, digest):
    _refused(_set(fixtures.valid_record(), dotted, digest), dotted)


def test_an_exposure_registry_file_needs_a_real_digest_too():
    record = fixtures.valid_record()
    record["inputs"]["exposure_registry"]["files"][0]["sha256"] = ""

    _refused(record, "inputs.exposure_registry.files")


@pytest.mark.parametrize("commit", ["", " ", "not-a-commit", "g" * 40, "a" * 6, "a" * 41],
                         ids=["empty", "blank", "words", "not hex", "6 digits", "41 digits"])
@pytest.mark.parametrize("dotted", COMMIT_PATHS)
def test_a_commit_that_is_not_7_to_40_lowercase_hex_is_refused(dotted, commit):
    _refused(_set(fixtures.valid_record(), dotted, commit), dotted)


SHAPE_ONLY_COMMIT_PATHS = tuple(
    dotted for dotted in COMMIT_PATHS
    if dotted not in ("pins.muraja_regression_commit", "pins.base_model.revision")
)


@pytest.mark.parametrize("commit", ["028bc51", "a" * 40])
@pytest.mark.parametrize("dotted", SHAPE_ONLY_COMMIT_PATHS)
def test_a_short_or_full_commit_id_is_accepted(dotted, commit):
    _accepted(_set(fixtures.valid_record(), dotted, commit))
