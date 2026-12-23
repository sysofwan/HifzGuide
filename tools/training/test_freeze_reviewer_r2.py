"""Reviewer r2 regressions for the freeze record schema and the guard (#348, PR 1).

Covers the signed-constant table, G1's one canonical power, non-finite values anywhere
including input extensions, arm-file path binding, and legacy checkpoint arm identification.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tadabur.muaalem")

from training import decoding as dc  # noqa: E402
from training import distill_student as ds  # noqa: E402
from training import freeze_fixtures as fixtures  # noqa: E402
from training import freeze_record  # noqa: E402

CPU = torch.device("cpu")
TINY = "freeze-r2-tiny"
SPEC = ds.StudentSpec(TINY, hidden_size=32, intermediate_size=64, num_attention_heads=2,
                      num_hidden_layers=2)
REFUSED = (SystemExit, RuntimeError, ValueError)


def _set(record: dict, dotted: str, value) -> dict:
    *parents, leaf = dotted.split(".")
    holder = record
    for key in parents:
        holder = holder[key]
    holder[leaf] = value
    return record


# --- R2.2: every signed constant in one table -------------------------------------------------


def _changed(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 0.1
    if isinstance(value, list):
        return [_changed(item) for item in value]
    if isinstance(value, str):
        if re.fullmatch(r"[0-9a-f]{64}", value):
            return "0" * 64 if value != "0" * 64 else "1" * 64
        return value + "-changed"
    raise TypeError(value)


@pytest.mark.parametrize("dotted, expected, source", freeze_record.SIGNED_CONSTANTS,
                         ids=[entry[0] for entry in freeze_record.SIGNED_CONSTANTS])
def test_changing_any_signed_constant_is_refused(dotted, expected, source):
    record = _set(copy.deepcopy(fixtures.valid_record()), dotted, _changed(expected))

    with pytest.raises(ValueError, match=re.escape(dotted)):
        freeze_record.validate(record)


# --- R1.5: G1's canonical power, and no non-finite number anywhere ----------------------------


def test_an_amended_g1_margin_keeps_its_explicit_probability_under_the_gate():
    record = fixtures.valid_record()
    record["g1"].update(p_10=0.5, p_15=0.6, margin_pts=-20,
                        owner_amendment={"date": "2026-12-24", "margin_pts": -20,
                                         "reason": "power fell short at -15"})
    record["power"]["per_bar"]["G1"] = 0.5
    fixtures.reprice(record)

    with pytest.raises(ValueError, match=r"power\.per_bar\.G1"):
        freeze_record.validate(record)

    record["remedies"] = [{"kind": "owner_amendment", "bar": "G1", "commit": "a" * 40,
                           "date": "2026-12-24"}]
    assert freeze_record.validate(record) is None


def test_a_nan_in_an_input_extension_is_refused():
    record = fixtures.valid_record()
    record["inputs"]["fresh_meta"]["extension"] = float("nan")

    with pytest.raises(ValueError, match=r"inputs\.fresh_meta\.extension"):
        freeze_record.validate(record)


def test_a_non_finite_value_in_an_additional_input_entry_is_refused():
    record = fixtures.valid_record()
    record["inputs"]["look_mistake_extension"] = {
        "path": "data/look_mistake_extension.json", "sha256": "a" * 64,
        "count": float("inf")}

    with pytest.raises(ValueError, match=r"inputs\.look_mistake_extension\.count"):
        freeze_record.validate(record)


def test_an_additional_input_entry_has_the_same_shape_as_the_required_ones():
    record = fixtures.valid_record()
    record["inputs"]["look_mistake_extension"] = {"path": "data/extension.json"}

    with pytest.raises(ValueError, match=r"inputs\.look_mistake_extension\.sha256"):
        freeze_record.validate(record)


# --- R1.6: the arm-file path is bound to the committed file ------------------------------------


def _arms_checkout(tmp_path, monkeypatch, *, steps: int = fixtures.ARM_STEPS) -> Path:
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


def _bound_record(arms: Path) -> dict:
    record = fixtures.valid_record()
    for arm in ("control", "labels_sukun"):
        blob = subprocess.run(
            ["git", "-C", str(arms.parents[2]), "show",
             f"HEAD:tools/training/arms/{arm}.json"],
            check=True, capture_output=True).stdout
        record["inputs"][f"arm_file_{arm}"]["sha256"] = hashlib.sha256(blob).hexdigest()
    return record


def test_an_arm_file_path_naming_another_arms_file_is_refused(tmp_path, monkeypatch):
    arms = _arms_checkout(tmp_path, monkeypatch)
    record = _bound_record(arms)
    record["inputs"]["arm_file_control"]["path"] = "tools/training/arms/labels_sukun.json"

    with pytest.raises(ValueError, match=r"inputs\.arm_file_control\.path"):
        freeze_record.validate(record)


# --- R2.1: a legacy-encoding checkpoint is still identified as an arm --------------------------


@pytest.fixture
def legacy_arm_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setitem(ds.PRESETS, TINY, SPEC)
    torch.manual_seed(0)
    state = {k: v.clone() for k, v in ds.build_student(SPEC).state_dict().items()}
    path = tmp_path / "legacy-arm.pt"
    torch.save({"config": {"preset": TINY, "arm": "control"}, "student": state, "step": 5},
               path, _use_new_zipfile_serialization=False)
    return path


def test_a_legacy_encoding_arm_checkpoint_is_identified_as_an_arm(legacy_arm_checkpoint):
    from training import freeze_guard

    assert freeze_guard._identity(legacy_arm_checkpoint) == "arm:control"


def test_a_legacy_encoding_arm_is_refused_with_no_evaluation_set(
        legacy_arm_checkpoint, monkeypatch):
    def loaded(*args, **kwargs):
        raise AssertionError("weights were loaded before the guard refused")

    monkeypatch.setattr(dc, "load_student_from_checkpoint", loaded)

    with pytest.raises(REFUSED, match="refusing"):
        dc.Decoder.load(legacy_arm_checkpoint, CPU, weights_dtype="fp32")


# --- R3.2: G1's power follows the selected margin, amendments only explicit --------------------


def test_g1_power_must_follow_the_selected_minus_15_margin_when_both_clear_085():
    record = fixtures.valid_record()
    record["g1"].update(p_10=0.70, p_15=0.86, margin_pts=-15)
    record["power"]["per_bar"]["G1"] = 0.99
    fixtures.reprice(record)

    with pytest.raises(ValueError, match=r"power\.per_bar\.G1"):
        freeze_record.validate(record)

    record["power"]["per_bar"]["G1"] = 0.86
    fixtures.reprice(record)
    assert freeze_record.validate(record) is None


def test_g1_power_must_follow_the_selected_minus_10_margin():
    record = fixtures.valid_record()
    record["g1"].update(p_10=0.86, p_15=0.96, margin_pts=-10)
    record["power"]["per_bar"]["G1"] = 0.99
    fixtures.reprice(record)

    with pytest.raises(ValueError, match=r"power\.per_bar\.G1"):
        freeze_record.validate(record)

    record["power"]["per_bar"]["G1"] = 0.86
    fixtures.reprice(record)
    assert freeze_record.validate(record) is None


# --- R3.1: fixed values written literally, so an omitted table row is caught -------------------


SIGNED_FIELD_MUTATIONS = (
    ("documents.preregistration_sha256",
     "b76f0b1b10128c2f87c4762a0b50ed76eaa00edba21a7e3b1203a5bc553f6615", "0" * 64),
    ("documents.amendment_1_sha256",
     "52eea09a6308927cd80da2c5386791067ff3c097b72244005591eaae0faf01b6", "0" * 64),
    ("documents.signed_parent_sha256",
     "66517f716f1ef55690c5ed966a19a56e3b56d4ab029591506ee4ff710cfda63e", "0" * 64),
    ("pins.base_model.hub_id", "obadx/muaalem-model-v3_2", "obadx/other-model"),
    ("pins.base_model.revision", "01a1ef9fbe40d144ef845101e89ff924aed3fef5", "deadbeef"),
    ("pins.h448_sha256",
     "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a", "0" * 64),
    ("pins.muraja_regression_commit",
     "028bc513eeb233caa7240a5c37c423da59f3d9d7",
     "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"),
    ("keepers.control.weights", "ema", "raw"),
    ("keepers.labels_sukun.weights", "ema", "raw"),
    ("keepers.control.ema_decay", 0.999, 0.99),
    ("keepers.labels_sukun.ema_decay", 0.999, 0.99),
    ("inputs.label_set_manifest.sha256",
     "55e1d9fce4726a311b17d12c2f885e58d05af70a14308b4be58b7a9777f967ad", "0" * 64),
    ("inputs.look_mistake_draw.sha256",
     "4f75681819433d6c5c345dc7971d195568c04b96ada74c835057cdc9778ffde9", "0" * 64),
    ("inputs.look_mistake_key.sha256",
     "6821e054ab46051cdcb18180c6cb6e02dda986dce6757adbb5abc43cd422ef62", "0" * 64),
    ("inputs.truth_panel_verdicts.sha256",
     "6b682d06ce927f896230c658e64c0f0cbadbebcc020e392239db500ba468b009", "0" * 64),
    ("inputs.deliberate_sites.sha256",
     "a60d315c428d1f29f1a83ab10b0a32a802f618f42371d871966a427df5ac69e5", "0" * 64),
    ("inputs.ship_a_worklist.sha256",
     "097181fd5d56316c057c5f615812e262ab73bcf4a788d6f5e75ef67cd3576bb0", "0" * 64),
    ("inputs.listening_verdicts.sha256",
     "447ffc05633231f7f9d1ffcd404144445254344146fec5c856f92124d80c060d", "0" * 64),
    ("decode.fresh_look.mode", "muraja-app-checks-v2", "checks"),
    ("decode.deliberate_takes.mode", "muraja-app-checks-v2", "checks"),
    ("decode.qdat.mode", "muraja-app-checks-v2", "checks"),
    ("statistics.replicates", 10000, 10001),
    ("statistics.seed", "clean-tlog-verdict-2026-12", "clean-tlog-verdict-2026-13"),
    ("statistics.bound", "type7 2.5/97.5", "type7 2.5/98"),
    ("statistics.undefined_replicate", "adverse_endpoint", "drop"),
    ("statistics.clusters.tlog", "surah", "ayah"),
    ("statistics.clusters.deliberate_takes", "site", "surah"),
    ("statistics.clusters.truth_panel", "within_ht_cell", "site"),
    ("statistics.clusters.look_mistakes", "within_ht_cell", "site"),
    ("ungradable.rule", ["no_ayah", "55:17", "90:8-10", "106:1-4"],
     ["no_ayah", "55:17", "90:8-10", "106:1-5"]),
    ("tau.no_dial_row", True, False),
    ("tau_s.value", 0.5, 0.4),
    ("tau_s.reported", [0.1, 0.9], [0.1, 0.8]),
    ("h1.bar_point", 0.80, 0.81),
    ("h1.bar_upper", 1.00, 0.99),
    ("g1.cells", ["consonant", "shaddah", "skipped", "unrecorded"],
     ["consonant", "shaddah", "skipped", "other"]),
    ("g2.planning_discordant_per_100", 40, 41),
    ("g7.seed", "clean-tlog-catch-loss-2026-12", "clean-tlog-catch-loss-2026-13"),
    ("g7.sample_size", 100, 101),
    ("g7.excluded_words_from", ["truth_panel_verdicts", "look_mistake_verdicts"],
     ["truth_panel_verdicts"]),
    ("a8.h448_check_sites", 443, 442),
    ("a8.lists.letter_swap.sites", 45, 46),
    ("a8.lists.letter_swap.clips", 44, 45),
    ("a8.lists.shaddah_not_prescribed.sites", 22, 23),
    ("a8.lists.shaddah_not_prescribed.clips", 18, 19),
    ("a8.lists.mushaf_letter.sites", 364, 365),
    ("a8.lists.shaddah_as_prescribed.sites", 42, 43),
    ("a8.lists.letter_swap.sha256",
     "0da76bdcdbb7da5fdb32252145f4b20b39f368c7c294f485c7714f19d22fc23f", "0" * 64),
    ("a8.lists.shaddah_not_prescribed.sha256",
     "691dc4ef3cf9ea596e20e0ff714c61a55b236474aee6cbe976e376de406b3328", "0" * 64),
    ("a8.lists.mushaf_letter.sha256",
     "05bc1986fae6fc54b20d30ef29085e51cd203e35222818854ae3b75498bc486d", "0" * 64),
    ("a8.lists.shaddah_as_prescribed.sha256",
     "da48d572eac3fa090e936b5fd0d822f13c18b4d60f59f4f970c82b1f197f2eb5", "0" * 64),
)


def _holder(record: dict, dotted: str):
    *parents, leaf = dotted.split(".")
    for key in parents:
        record = record[key]
    return record, leaf


@pytest.mark.parametrize("dotted, signed, mutant", SIGNED_FIELD_MUTATIONS,
                         ids=[case[0] for case in SIGNED_FIELD_MUTATIONS])
def test_a_signed_field_changed_alone_is_refused_as_a_signed_constant(
        dotted, signed, mutant):
    record = copy.deepcopy(fixtures.valid_record())
    holder, leaf = _holder(record, dotted)
    assert holder[leaf] == signed

    holder[leaf] = mutant
    with pytest.raises(ValueError, match=re.escape(dotted) + r".*signed constant"):
        freeze_record.validate(record)


# --- R4.1: committed fingerprint mode and full regression commit id -----------------------------


def test_the_committed_base_report_decode_fingerprint_is_a_valid_record_entry():
    report = json.loads(
        (Path(__file__).resolve().parents[1] / "tadabur" / "confidence_dial" / "base"
         / "report.json").read_text(encoding="utf-8"))
    fingerprint = report["producer"]["fingerprints"]["checks"]
    record = fixtures.valid_record()
    record["decode"]["fresh_look"] = {
        field: fingerprint[field]
        for field in ("mode", "weights_dtype", "batch_size", "device_type", "autocast")
    }
    assert fingerprint["mode"] == "muraja-app-checks-v2"

    assert freeze_record.validate(record) is None


def test_the_full_recorded_regression_commit_id_is_accepted():
    record = fixtures.valid_record()
    record["pins"]["muraja_regression_commit"] = (
        "028bc513eeb233caa7240a5c37c423da59f3d9d7")

    assert freeze_record.validate(record) is None


# --- R4.2: cap stop minutes and power-stop ceiling ---------------------------------------------


def test_an_early_claimed_cap_is_refused():
    record = fixtures.valid_record()
    record["g1"].update(n=5, x=4, stop_reason="cap", listening_minutes=10)

    with pytest.raises(ValueError, match=r"g1\.listening_minutes"):
        freeze_record.validate(record)


def test_a_cap_stop_without_recorded_minutes_is_refused():
    record = fixtures.valid_record()
    record["g1"].update(stop_reason="cap", listening_minutes=None)

    with pytest.raises(ValueError, match=r"g1\.listening_minutes"):
        freeze_record.validate(record)


def test_a_power_stop_over_the_cap_is_refused():
    record = fixtures.valid_record()
    record["g1"].update(stop_reason="power", listening_minutes=300)

    with pytest.raises(ValueError, match=r"g1\.listening_minutes"):
        freeze_record.validate(record)


@pytest.mark.parametrize("stop_reason, minutes, accepted", [
    ("power", None, True), ("power", 240, True), ("cap", 240, True),
    ("cap", 239, False), ("power", 241, False),
])
def test_listening_minutes_against_the_signed_cap(stop_reason, minutes, accepted):
    record = fixtures.valid_record()
    record["g1"].update(stop_reason=stop_reason, listening_minutes=minutes)
    if accepted:
        assert freeze_record.validate(record) is None
    else:
        with pytest.raises(ValueError, match=r"g1\.listening_minutes"):
            freeze_record.validate(record)
