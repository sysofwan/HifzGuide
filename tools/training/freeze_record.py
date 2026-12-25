"""The ``clean-tlog-freeze/1`` record schema (#348, PR 1).

One module owns the freeze record's shape so the guard, the freeze generator and the readout
read the same contract. :func:`validate` checks required keys, types and the identities
between keys that the owner-signed pre-registration and amendment state (principal r11 §4).
It re-derives no statistic and adds no bar: the readout applies the numbers, the schema only
refuses a record that cannot be what the signed rules allow.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from datetime import date
from pathlib import Path

SCHEMA = "clean-tlog-freeze/1"

#: SHA-256 of the owner-approved documents the record's ``documents`` section pins.
PREREGISTRATION_SHA256 = "b76f0b1b10128c2f87c4762a0b50ed76eaa00edba21a7e3b1203a5bc553f6615"
AMENDMENT_1_SHA256 = "52eea09a6308927cd80da2c5386791067ff3c097b72244005591eaae0faf01b6"
SIGNED_PARENT_SHA256 = "66517f716f1ef55690c5ed966a19a56e3b56d4ab029591506ee4ff710cfda63e"
DOCUMENT_SHA256 = {
    "preregistration_sha256": PREREGISTRATION_SHA256,
    "amendment_1_sha256": AMENDMENT_1_SHA256,
    "signed_parent_sha256": SIGNED_PARENT_SHA256,
}

#: Amendment 1 A8: the SHA-256 of each list's sorted site ids joined by newlines.
A8_DIGESTS = {
    "letter_swap": "0da76bdcdbb7da5fdb32252145f4b20b39f368c7c294f485c7714f19d22fc23f",
    "shaddah_not_prescribed": "691dc4ef3cf9ea596e20e0ff714c61a55b236474aee6cbe976e376de406b3328",
    "mushaf_letter": "05bc1986fae6fc54b20d30ef29085e51cd203e35222818854ae3b75498bc486d",
    "shaddah_as_prescribed": "da48d572eac3fa090e936b5fd0d822f13c18b4d60f59f4f970c82b1f197f2eb5",
}
A8_H448_CHECK_SITES = 443

#: Audit of both signed documents for the fixed values this record repeats:
#: prereg §1: pins.base_model (Muaalem hub id and revision 01a1ef9), pins.h448_sha256,
#:   inputs.label_set_manifest, look_mistake_draw, look_mistake_key, truth_panel_verdicts.
#:   (deliberate_sites is superseded by amendment A4's 210-row list; its old digest is not
#:   pinned.) Candidate/harness/quran.db digests are not fixed here: they are recorded inputs.
#: prereg §2: keepers.*.weights ("ema"), keepers.*.ema_decay (0.999). Steps are the committed
#:   arm files', not a literal.
#: prereg §3: decode.*.mode (the recorded fingerprint's versioned APP_CHECKS value,
#:   muraja-app-checks-v2); tau_s (value 0.5, reported [0.1, 0.9]); ungradable.rule.
#:   pins.muraja_commit = 18d300b4 is conditional (§3 allows a later commit only if #361 needs
#:   one), so it is shape-checked. Base/h448 decode dtype, batch size, device and autocast are
#:   the committed decodes' fingerprint, not literals in the text.
#: prereg §4: tau.no_dial_row; tau.values [2, 4, 8] is conditional on the one owner replacement.
#: prereg §5.1: h1.bar_point, h1.bar_upper. H2-H5 are reported, nothing the record repeats.
#: prereg §5.2: g1.cells, g7.seed, g7.sample_size, g7.excluded_words_from. Margins, ceilings and
#:   demotion thresholds are rule identities below, not literals.
#: prereg §6: pins.muraja_regression_commit (028bc51, recorded in full as
#:   028bc513eeb233caa7240a5c37c423da59f3d9d7), g2.planning_discordant_per_100 (40),
#:   statistics.bound (2.5/97.5 percentiles, type 7), the power floor 0.85 (rule identity),
#:   g3.se3 = g3.se3_look x sqrt(2828 / 5428) (rule identity).
#: prereg §7: statistics.replicates (10000), statistics.seed, statistics.clusters.
#: principal r12 §4: statistics.clusters.qdat is "reciter" (the signed text is silent; 1,505
#:   qdat items are all one surah, 161 reciters, so the independent unit is the reciter).
#: prereg line 248: s1.engine is "harness" (a slot is sukun when the harness reports it).
#: prereg §8-§9: nothing the record repeats (reported lines and disclosures).
#: amendment A3: g1 cells, se_used = max, n >= 30 unless cap, margin choice (rule identities).
#: amendment A4: g2 margin by n, s4 ceiling, inputs.deliberate_sites digest (rule identity).
#: amendment A5: preconditions true (rule identity); final-step EMA keepers.
#: amendment A6: G3 sign and margin (rule identity).
#: amendment A7: nothing the record repeats.
#: amendment A8: a8 list digests/counts (clips are fixed for the first two lists only),
#:   a8.h448_check_sites, inputs.ship_a_worklist and inputs.listening_verdicts digests.
#:   A8's Ship A decode protocol (b = 0, fp32) has no field in this record.
#: Every constant the signed documents fix that the record repeats: (dotted path, value,
#: citation). One table so a new signed constant is added once and checked by both the guard
#: and the parametrised schema test.
SIGNED_CONSTANTS = (
    ("documents.preregistration_sha256", PREREGISTRATION_SHA256, "preregistration text"),
    ("documents.amendment_1_sha256", AMENDMENT_1_SHA256, "amendment 1 text"),
    ("documents.signed_parent_sha256", SIGNED_PARENT_SHA256, "owner-signed parent text"),
    ("pins.base_model.hub_id", "obadx/muaalem-model-v3_2", "prereg §1 teacher (Muaalem)"),
    ("pins.base_model.revision", "01a1ef9fbe40d144ef845101e89ff924aed3fef5",
     "prereg §1 teacher"),
    ("pins.h448_sha256",
     "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a", "prereg §1"),
    ("pins.muraja_regression_commit", "028bc513eeb233caa7240a5c37c423da59f3d9d7",
     "prereg §6 (full recorded id)"),
    ("keepers.control.weights", "ema", "prereg §2"),
    ("keepers.labels_sukun.weights", "ema", "prereg §2"),
    ("keepers.control.ema_decay", 0.999, "prereg §2"),
    ("keepers.labels_sukun.ema_decay", 0.999, "prereg §2"),
    ("inputs.label_set_manifest.sha256",
     "55e1d9fce4726a311b17d12c2f885e58d05af70a14308b4be58b7a9777f967ad", "prereg §1"),
    ("inputs.look_mistake_draw.sha256",
     "4f75681819433d6c5c345dc7971d195568c04b96ada74c835057cdc9778ffde9", "prereg §1"),
    ("inputs.look_mistake_key.sha256",
     "6821e054ab46051cdcb18180c6cb6e02dda986dce6757adbb5abc43cd422ef62", "prereg §1"),
    ("inputs.truth_panel_verdicts.sha256",
     "6b682d06ce927f896230c658e64c0f0cbadbebcc020e392239db500ba468b009", "prereg §1"),
    ("inputs.deliberate_sites.sha256",
     "a60d315c428d1f29f1a83ab10b0a32a802f618f42371d871966a427df5ac69e5", "amendment A4"),
    ("inputs.ship_a_worklist.sha256",
     "097181fd5d56316c057c5f615812e262ab73bcf4a788d6f5e75ef67cd3576bb0", "amendment A8"),
    ("inputs.listening_verdicts.sha256",
     "447ffc05633231f7f9d1ffcd404144445254344146fec5c856f92124d80c060d", "amendment A8"),
    ("decode.fresh_look.mode", "muraja-app-checks-v2", "prereg §3 (APP_CHECKS)"),
    ("decode.deliberate_takes.mode", "muraja-app-checks-v2", "prereg §3 (APP_CHECKS)"),
    ("decode.qdat.mode", "muraja-app-checks-v2", "prereg §3 (APP_CHECKS)"),
    ("statistics.replicates", 10000, "prereg §7"),
    ("statistics.seed", "clean-tlog-verdict-2026-12", "prereg §7"),
    ("statistics.bound", "type7 2.5/97.5", "prereg §6"),
    ("statistics.undefined_replicate", "adverse_endpoint", "architect r24 §1"),
    ("statistics.clusters.tlog", "surah", "prereg §7"),
    ("statistics.clusters.deliberate_takes", "site", "prereg §7"),
    ("statistics.clusters.truth_panel", "within_ht_cell", "prereg §7"),
    ("statistics.clusters.look_mistakes", "within_ht_cell", "prereg §7"),
    ("statistics.clusters.qdat", "reciter", "principal r12 §4 (signed text silent)"),
    ("s1.engine", "harness", "prereg line 248"),
    ("ungradable.rule", ["no_ayah", "55:17", "90:8-10", "106:1-4"], "prereg §3"),
    ("tau.no_dial_row", True, "prereg §4"),
    ("tau_s.value", 0.5, "prereg §3"),
    ("tau_s.reported", [0.1, 0.9], "prereg §3"),
    ("h1.bar_point", 0.80, "prereg §5.1 H1"),
    ("h1.bar_upper", 1.00, "prereg §5.1 H1"),
    ("g1.cells", ["consonant", "shaddah", "skipped", "unrecorded"], "prereg §5.2 / A3"),
    ("g2.planning_discordant_per_100", 40, "prereg §6"),
    ("g7.seed", "clean-tlog-catch-loss-2026-12", "prereg §5.2 G7"),
    ("g7.sample_size", 100, "prereg §5.2 G7"),
    ("g7.excluded_words_from", ["truth_panel_verdicts", "look_mistake_verdicts"],
     "prereg §5.2 G7"),
    ("s3.cases", ["mid_word", "wasl_final", "sakt"],
     "principal r13 (signed text silent)"),
    ("s3.engine", "site_outcomes", "principal r13 (signed text silent)"),
    ("x1.engine", "site_outcomes", "principal r13 (signed text silent)"),
    ("x1.sites", "first_n_mid_word_kept_drop", "principal r13 (signed text silent)"),
    ("a8.h448_check_sites", A8_H448_CHECK_SITES, "amendment A8"),
    ("a8.lists.letter_swap.sites", 45, "amendment A8"),
    ("a8.lists.letter_swap.clips", 44, "amendment A8"),
    ("a8.lists.shaddah_not_prescribed.sites", 22, "amendment A8"),
    ("a8.lists.shaddah_not_prescribed.clips", 18, "amendment A8"),
    ("a8.lists.mushaf_letter.sites", 364, "amendment A8"),
    ("a8.lists.shaddah_as_prescribed.sites", 42, "amendment A8"),
    *(
        (f"a8.lists.{name}.sha256", digest, "amendment A8")
        for name, digest in A8_DIGESTS.items()
    ),
)

ARMS_DIR = Path(__file__).resolve().parent / "arms"
ARMS = ("control", "labels_sukun")
#: The registered EMA decay (both ``training/arms/*.json`` files carry it).
EMA_DECAY = 0.999

INPUT_NAMES = (
    "fresh_look_manifest", "fresh_meta", "fresh_confirm_1_manifest",
    "dial_manifest_base_look", "dial_manifest_h448_look",
    "substitution_sizing_words", "substitution_sizing_json",
    "look_mistake_key", "look_mistake_draw", "look_mistake_allocation", "look_mistake_order",
    "look_mistake_verdicts", "look_mistake_frame", "look_mistake_snips", "look_mistake_worklist",
    "deliberate_sites", "deliberate_take_log",
    "deliberate_takes_provenance", "deliberate_decodes_base", "deliberate_decodes_h448",
    "truth_panel_worklist", "truth_panel_draw", "truth_panel_verdicts",
    "qdat_worklist", "qdat_decodes_base", "qdat_decodes_h448",
    "ship_a_worklist", "ship_a_sites", "ship_a_waqf_guard", "ship_a_onset_guard",
    "staged_audio_clips", "listening_verdicts", "exclusion_verdicts",
    "exposure_registry", "plant_pairs", "arm_log_control", "arm_log_labels_sukun",
    "arm_file_control", "arm_file_labels_sukun", "label_set_manifest",
    "x2_text_prior_references", "g1_power_record",
)
DECODE_FIELDS = ("mode", "weights_dtype", "batch_size", "device_type", "autocast")
DECODE_SETS = ("fresh_look", "deliberate_takes", "qdat")
#: Every bar with a margin (prereg §6): its recorded power must be at least 0.85 unless excused.
#: H1 has a point and an upper bound but no margin, so it is neither floored nor in the product.
BAR_NAMES = ("G1", "G2", "G3", "G6", "G8", "G9", "X1")
#: Bars an owner-signed demotion rule can take out of the power product.
DEMOTABLE_BARS = ("G8", "G9")
#: G3's SE is read on fresh.look (2,828 items) and projected to confirm.1 (5,428 items).
CONFIRM_1_SCALE = math.sqrt(2828 / 5428)

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_HEX = re.compile(r"^[0-9a-f]{7,40}$")


def _fail(path: str, message: str) -> None:
    raise ValueError(f"{path}: {message}")


def _require_keys(obj, path: str, keys: tuple[str, ...]) -> None:
    if not isinstance(obj, dict):
        _fail(path, "must be an object")
    for key in keys:
        if key not in obj:
            _fail(f"{path}.{key}" if path else key, "missing required key")


def _object(value, path: str, keys: tuple[str, ...]) -> dict:
    _require_keys(value, path, keys)
    return value


def _string(value, path: str) -> str:
    if not isinstance(value, str):
        _fail(path, "must be a string")
    return value


def _nonempty_string(value, path: str) -> str:
    _string(value, path)
    if not value.strip():
        _fail(path, "must not be empty")
    return value


def _date(value, path: str) -> str:
    text = _string(value, path)
    if not _ISO_DATE.match(text):
        _fail(path, "must be an ISO date (YYYY-MM-DD)")
    try:
        date.fromisoformat(text)
    except ValueError:
        _fail(path, "must be a real ISO date (YYYY-MM-DD)")
    return text


def _bool(value, path: str) -> bool:
    if not isinstance(value, bool):
        _fail(path, "must be a boolean")
    return value


def _int(value, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(path, "must be an integer")
    return value


def _number(value, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(path, "must be a number")
    if not math.isfinite(value):
        _fail(path, "must be a finite number")
    return float(value)


def _digest(value, path: str) -> str:
    text = _string(value, path)
    if not _SHA256_HEX.fullmatch(text):
        _fail(path, "must be 64 lowercase hex digits")
    return text


def _commit(value, path: str) -> str:
    text = _string(value, path)
    if not _COMMIT_HEX.fullmatch(text):
        _fail(path, "must be 7-40 lowercase hex digits")
    return text


def _list(value, path: str) -> list:
    if not isinstance(value, list):
        _fail(path, "must be a list")
    return value


def _list_of(value, path: str, check) -> None:
    for index, item in enumerate(_list(value, path)):
        check(item, f"{path}.{index}")


def _strings(value, path: str) -> None:
    _list_of(value, path, _string)


def _ints(value, path: str) -> None:
    _list_of(value, path, _int)


def _close(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)


def _check_finite(value, path: str = "") -> None:
    """Refuse a NaN or infinite number anywhere, including fields the schema does not name."""
    if isinstance(value, dict):
        for key, item in value.items():
            _check_finite(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_finite(item, f"{path}.{index}" if path else str(index))
    elif isinstance(value, float) and not math.isfinite(value):
        _fail(path or "record", "must be a finite number")


def _committed_arm_files() -> dict[str, tuple[str, int, str]]:
    """Each arm's committed file at HEAD: its SHA-256, ``steps`` and repo-relative path.

    Read through git from :data:`ARMS_DIR`'s checkout, never the working tree, so a local edit
    cannot authorize a different step count, digest or path.
    """
    top = subprocess.run(["git", "-C", str(ARMS_DIR), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    if top.returncode != 0:
        raise ValueError(f"inputs.arm_file: cannot locate the git checkout of {ARMS_DIR}")
    root = Path(top.stdout.strip())
    try:
        relative = Path(ARMS_DIR).resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(f"inputs.arm_file: {ARMS_DIR} is outside {root}") from error
    files: dict[str, tuple[str, int, str]] = {}
    for arm in ARMS:
        committed_path = f"{relative}/{arm}.json"
        blob = subprocess.run(["git", "-C", str(root), "show", f"HEAD:{committed_path}"],
                              capture_output=True)
        if blob.returncode != 0:
            raise ValueError(f"inputs.arm_file_{arm}: not committed at HEAD")
        try:
            steps = int(json.loads(blob.stdout.decode("utf-8"))["steps"])
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"inputs.arm_file_{arm}: unreadable committed arm file") from error
        files[arm] = (hashlib.sha256(blob.stdout).hexdigest(), steps, committed_path)
    return files


# --- section shapes (presence and types) ------------------------------------------------------


def _check_generator(record: dict) -> None:
    generator = _object(record["generator"], "generator", ("module", "git_commit"))
    _string(generator["module"], "generator.module")
    _commit(generator["git_commit"], "generator.git_commit")


def _check_documents(record: dict) -> None:
    documents = _object(record["documents"], "documents", tuple(DOCUMENT_SHA256))
    for name in DOCUMENT_SHA256:
        _digest(documents[name], f"documents.{name}")


def _check_pins(record: dict) -> None:
    keys = ("muraja_commit", "muraja_regression_commit", "harness_binary_sha256",
            "quran_db_sha256", "base_model", "h448_sha256")
    pins = _object(record["pins"], "pins", keys)
    _commit(pins["muraja_commit"], "pins.muraja_commit")
    _commit(pins["muraja_regression_commit"], "pins.muraja_regression_commit")
    for name in ("harness_binary_sha256", "quran_db_sha256", "h448_sha256"):
        _digest(pins[name], f"pins.{name}")
    base = _object(pins["base_model"], "pins.base_model", ("hub_id", "revision"))
    _string(base["hub_id"], "pins.base_model.hub_id")
    _commit(base["revision"], "pins.base_model.revision")


def _check_keepers(record: dict) -> None:
    keepers = _object(record["keepers"], "keepers", ARMS)
    keys = ("sha256", "step", "registered_steps", "weights", "ema_decay", "config_arm",
            "completion_sha256", "run_config_sha256", "provenance_sha256")
    for arm in ARMS:
        keeper = _object(keepers[arm], f"keepers.{arm}", keys)
        for name in ("sha256", "completion_sha256", "run_config_sha256", "provenance_sha256"):
            _digest(keeper[name], f"keepers.{arm}.{name}")
        for name in ("weights", "config_arm"):
            _string(keeper[name], f"keepers.{arm}.{name}")
        _int(keeper["step"], f"keepers.{arm}.step")
        _int(keeper["registered_steps"], f"keepers.{arm}.registered_steps")
        _number(keeper["ema_decay"], f"keepers.{arm}.ema_decay")


def _check_inputs(record: dict) -> None:
    inputs = _object(record["inputs"], "inputs", INPUT_NAMES)
    for name, entry in inputs.items():
        path = f"inputs.{name}"
        _object(entry, path, ("path", "sha256"))
        _string(entry["path"], f"{path}.path")
        _digest(entry["sha256"], f"{path}.sha256")
    registry = inputs["exposure_registry"]
    if "files" not in registry:
        _fail("inputs.exposure_registry.files", "missing required key")
    files = _list(registry["files"], "inputs.exposure_registry.files")
    for index, item in enumerate(files):
        path = f"inputs.exposure_registry.files.{index}"
        _object(item, path, ("path", "sha256"))
        _string(item["path"], f"{path}.path")
        _digest(item["sha256"], f"{path}.sha256")


def _check_decode(record: dict) -> None:
    decode = _object(record["decode"], "decode", DECODE_SETS)
    for name in DECODE_SETS:
        _object(decode[name], f"decode.{name}", DECODE_FIELDS)
    for name, entry in decode.items():
        path = f"decode.{name}"
        _object(entry, path, DECODE_FIELDS)
        _string(entry["mode"], f"{path}.mode")
        _string(entry["weights_dtype"], f"{path}.weights_dtype")
        _int(entry["batch_size"], f"{path}.batch_size")
        _string(entry["device_type"], f"{path}.device_type")
        _bool(entry["autocast"], f"{path}.autocast")


def _check_preconditions(record: dict) -> None:
    keys = ("look_mistakes_sitting_last_commit", "deliberate_takes_sitting_last_commit",
            "no_arm_decoded_on_evaluation_audio", "fresh_confirm_1_not_opened")
    pre = _object(record["preconditions"], "preconditions", keys)
    _commit(pre["look_mistakes_sitting_last_commit"],
            "preconditions.look_mistakes_sitting_last_commit")
    _commit(pre["deliberate_takes_sitting_last_commit"],
            "preconditions.deliberate_takes_sitting_last_commit")
    _bool(pre["no_arm_decoded_on_evaluation_audio"],
          "preconditions.no_arm_decoded_on_evaluation_audio")
    _bool(pre["fresh_confirm_1_not_opened"], "preconditions.fresh_confirm_1_not_opened")


def _check_statistics(record: dict) -> None:
    keys = ("replicates", "seed", "seed_int", "bound", "undefined_replicate", "clusters")
    stats = _object(record["statistics"], "statistics", keys)
    _int(stats["replicates"], "statistics.replicates")
    _string(stats["seed"], "statistics.seed")
    _int(stats["seed_int"], "statistics.seed_int")
    _string(stats["bound"], "statistics.bound")
    _string(stats["undefined_replicate"], "statistics.undefined_replicate")
    cluster_keys = ("tlog", "deliberate_takes", "truth_panel", "look_mistakes", "qdat")
    clusters = _object(stats["clusters"], "statistics.clusters", cluster_keys)
    for name in cluster_keys:
        _string(clusters[name], f"statistics.clusters.{name}")


def _check_ungradable(record: dict) -> None:
    section = _object(record["ungradable"], "ungradable", ("rule",))
    _strings(section["rule"], "ungradable.rule")


def _check_tau(record: dict) -> None:
    keys = ("values", "no_dial_row", "replaced", "owner_decision")
    tau = _object(record["tau"], "tau", keys)
    _ints(tau["values"], "tau.values")
    _bool(tau["no_dial_row"], "tau.no_dial_row")
    _bool(tau["replaced"], "tau.replaced")
    if tau["owner_decision"] is not None:
        decision = _object(tau["owner_decision"], "tau.owner_decision",
                           ("date", "values", "used_381"))
        _date(decision["date"], "tau.owner_decision.date")
        _ints(decision["values"], "tau.owner_decision.values")
        _bool(decision["used_381"], "tau.owner_decision.used_381")


def _check_tau_s(record: dict) -> None:
    section = _object(record["tau_s"], "tau_s", ("value", "reported"))
    _number(section["value"], "tau_s.value")
    _list_of(section["reported"], "tau_s.reported", _number)


def _check_h1(record: dict) -> None:
    keys = ("se_look", "se_confirm_1_projected", "bar_point", "bar_upper")
    section = _object(record["h1"], "h1", keys)
    for name in keys:
        _number(section[name], f"h1.{name}")


def _check_g1(record: dict) -> None:
    keys = ("cells", "n", "x", "se_bootstrap", "se_binomial", "se_used", "p_10", "p_15",
            "margin_pts", "stop_reason", "blocks", "listening_minutes", "owner_amendment")
    g1 = _object(record["g1"], "g1", keys)
    _strings(g1["cells"], "g1.cells")
    for name in ("n", "x", "margin_pts", "blocks"):
        _int(g1[name], f"g1.{name}")
    for name in ("se_bootstrap", "se_binomial", "se_used", "p_10", "p_15"):
        _number(g1[name], f"g1.{name}")
    if g1["listening_minutes"] is not None:
        _number(g1["listening_minutes"], "g1.listening_minutes")
    _string(g1["stop_reason"], "g1.stop_reason")
    if g1["owner_amendment"] is not None:
        amendment = _object(g1["owner_amendment"], "g1.owner_amendment",
                            ("date", "margin_pts", "reason"))
        _date(amendment["date"], "g1.owner_amendment.date")
        _int(amendment["margin_pts"], "g1.owner_amendment.margin_pts")
        _nonempty_string(amendment["reason"], "g1.owner_amendment.reason")


def _check_g2(record: dict) -> None:
    keys = ("n_mid_word", "margin_pts", "planning_discordant_per_100", "p_pass")
    section = _object(record["g2"], "g2", keys)
    _int(section["n_mid_word"], "g2.n_mid_word")
    _int(section["margin_pts"], "g2.margin_pts")
    _number(section["planning_discordant_per_100"], "g2.planning_discordant_per_100")
    _number(section["p_pass"], "g2.p_pass")


def _check_g3(record: dict) -> None:
    keys = ("gap_pts", "gap_basis", "se3_look", "se3", "se3_basis", "m3_pts", "p_pass",
            "gap_pts_both_graded", "m3_pts_both_graded")
    section = _object(record["g3"], "g3", keys)
    for name in ("gap_pts", "se3_look", "se3", "m3_pts", "p_pass",
                 "gap_pts_both_graded", "m3_pts_both_graded"):
        _number(section[name], f"g3.{name}")
    if section["gap_basis"] != "own_set":
        _fail("g3.gap_basis", "must be 'own_set'")
    if section["se3_basis"] != "both_graded":
        _fail("g3.se3_basis", "must be 'both_graded'")


def _check_g6(record: dict) -> None:
    keys = ("se_per_1000", "margin_per_1000")
    section = _object(record["g6"], "g6", keys)
    for name in keys:
        _number(section[name], f"g6.{name}")
    if "p_pass" in section:
        _number(section["p_pass"], "g6.p_pass")
    for name in ("items", "reciters"):
        if name in section:
            _int(section[name], f"g6.{name}")


def _check_hurdle(record: dict, bar: str) -> None:
    keys = ("se_look", "se_confirm_1", "margin", "h448_look_rate", "discordant",
            "demoted", "demotion_reason", "p_pass")
    section = _object(record[bar], bar, keys)
    for name in ("se_look", "se_confirm_1", "margin", "h448_look_rate", "p_pass"):
        _number(section[name], f"{bar}.{name}")
    _int(section["discordant"], f"{bar}.discordant")
    _bool(section["demoted"], f"{bar}.demoted")
    if section["demotion_reason"] is not None:
        _nonempty_string(section["demotion_reason"], f"{bar}.demotion_reason")


def _check_x1(record: dict) -> None:
    keys = ("discordant_base_h448", "k", "p_pass", "engine", "sites")
    section = _object(record["x1"], "x1", keys)
    _int(section["discordant_base_h448"], "x1.discordant_base_h448")
    _int(section["k"], "x1.k")
    _number(section["p_pass"], "x1.p_pass")
    _string(section["engine"], "x1.engine")
    _string(section["sites"], "x1.sites")


def _check_s1(record: dict) -> None:
    keys = ("population_n", "ceiling_items", "demoted", "engine")
    section = _object(record["s1"], "s1", keys)
    _int(section["population_n"], "s1.population_n")
    _int(section["ceiling_items"], "s1.ceiling_items")
    _bool(section["demoted"], "s1.demoted")
    _string(section["engine"], "s1.engine")


def _check_s3(record: dict) -> None:
    section = _object(record["s3"], "s3",
                      ("unseen_slots", "demoted", "basis", "look_count", "cases", "engine"))
    _int(section["unseen_slots"], "s3.unseen_slots")
    _bool(section["demoted"], "s3.demoted")
    if section["basis"] != "fresh_look_gating_scaled":
        _fail("s3.basis", "must be 'fresh_look_gating_scaled'")
    _int(section["look_count"], "s3.look_count")
    _strings(section["cases"], "s3.cases")
    _string(section["engine"], "s3.engine")


def _check_s4(record: dict) -> None:
    section = _object(record["s4"], "s4", ("n", "ceiling_sites"))
    _int(section["n"], "s4.n")
    _int(section["ceiling_sites"], "s4.ceiling_sites")


def _check_g7(record: dict) -> None:
    keys = ("seed", "sample_size", "excluded_words_from")
    section = _object(record["g7"], "g7", keys)
    _string(section["seed"], "g7.seed")
    _int(section["sample_size"], "g7.sample_size")
    _strings(section["excluded_words_from"], "g7.excluded_words_from")


def _check_flag_cause_split(record: dict) -> None:
    keys = ("other_consonant_only_share", "tashkeel_only_share", "h448_only_words",
            "h448_only_other_consonant_only")
    section = _object(record["flag_cause_split"], "flag_cause_split", keys)
    _number(section["other_consonant_only_share"],
            "flag_cause_split.other_consonant_only_share")
    _number(section["tashkeel_only_share"], "flag_cause_split.tashkeel_only_share")
    _int(section["h448_only_words"], "flag_cause_split.h448_only_words")
    _int(section["h448_only_other_consonant_only"],
          "flag_cause_split.h448_only_other_consonant_only")
    if "at_pin" in section:
        at_pin = _object(
            section["at_pin"], "flag_cause_split.at_pin",
            ("h448_flagged_words", "other_consonant_only_share", "tashkeel_only_share",
             "h448_only_words", "h448_only_other_consonant_only"))
        for name in ("other_consonant_only_share", "tashkeel_only_share"):
            _number(at_pin[name], f"flag_cause_split.at_pin.{name}")
        for name in ("h448_flagged_words", "h448_only_words",
                     "h448_only_other_consonant_only"):
            _int(at_pin[name], f"flag_cause_split.at_pin.{name}")


def _check_a8(record: dict) -> None:
    section = _object(record["a8"], "a8", ("lists", "h448_check_sites"))
    lists = _object(section["lists"], "a8.lists", tuple(A8_DIGESTS))
    for name in A8_DIGESTS:
        entry = _object(lists[name], f"a8.lists.{name}", ("sha256", "sites", "clips"))
        _digest(entry["sha256"], f"a8.lists.{name}.sha256")
        _int(entry["sites"], f"a8.lists.{name}.sites")
        _int(entry["clips"], f"a8.lists.{name}.clips")
    _int(section["h448_check_sites"], "a8.h448_check_sites")


def _check_power(record: dict) -> None:
    keys = ("per_bar", "product", "h4", "h5")
    section = _object(record["power"], "power", keys)
    per_bar = _object(section["per_bar"], "power.per_bar", BAR_NAMES)
    for name in per_bar:
        if name not in BAR_NAMES:
            _fail(f"power.per_bar.{name}", "must be a bar with a margin")
    for name, value in per_bar.items():
        _number(value, f"power.per_bar.{name}")
    for name in ("product", "h4", "h5"):
        _number(section[name], f"power.{name}")


def _check_remedies(record: dict) -> None:
    for index, item in enumerate(_list(record["remedies"], "remedies")):
        path = f"remedies.{index}"
        _object(item, path, ("kind", "commit", "date"))
        _string(item["kind"], f"{path}.kind")
        _commit(item["commit"], f"{path}.commit")
        _date(item["date"], f"{path}.date")
        if "bar" in item:
            _string(item["bar"], f"{path}.bar")


def _check_shape(record: dict) -> None:
    _require_keys(record, "", (
        "schema", "status", "frozen_on", "generator", "documents", "pins", "keepers",
        "inputs", "decode", "preconditions", "statistics", "ungradable", "tau", "tau_s",
        "h1", "g1", "g2", "g3", "g6", "g8", "g9", "x1", "s1", "s3", "s4", "g7",
        "flag_cause_split", "a8", "power", "remedies",
    ))
    if not isinstance(record["schema"], str) or record["schema"] != SCHEMA:
        _fail("schema", f"must be {SCHEMA!r}")
    if not isinstance(record["status"], str) or record["status"] != "complete":
        _fail("status", "must be 'complete'")
    _date(record["frozen_on"], "frozen_on")
    _check_generator(record)
    _check_documents(record)
    _check_pins(record)
    _check_keepers(record)
    _check_inputs(record)
    _check_decode(record)
    _check_preconditions(record)
    _check_statistics(record)
    _check_ungradable(record)
    _check_tau(record)
    _check_tau_s(record)
    _check_h1(record)
    _check_g1(record)
    _check_g2(record)
    _check_g3(record)
    _check_g6(record)
    _check_hurdle(record, "g8")
    _check_hurdle(record, "g9")
    _check_x1(record)
    _check_s1(record)
    _check_s3(record)
    _check_s4(record)
    _check_g7(record)
    _check_flag_cause_split(record)
    _check_a8(record)
    _check_power(record)
    _check_remedies(record)


# --- signed rule identities (principal r11 §4) ------------------------------------------------


def _get_path(record: dict, dotted: str):
    holder = record
    for key in dotted.split("."):
        if not isinstance(holder, dict) or key not in holder:
            _fail(dotted, "missing required key")
        holder = holder[key]
    return holder


def _constant_matches(actual, expected) -> bool:
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(_constant_matches(a, e) for a, e in zip(actual, expected)))
    if isinstance(expected, bool):
        return actual is expected
    if isinstance(expected, (int, float)):
        return (isinstance(actual, (int, float)) and not isinstance(actual, bool)
                and _close(actual, expected))
    return actual == expected


def _check_signed_constants(record: dict) -> None:
    for dotted, expected, source in SIGNED_CONSTANTS:
        if not _constant_matches(_get_path(record, dotted), expected):
            _fail(dotted, f"must equal the signed constant {expected!r} ({source})")


def _check_keeper_rules(record: dict, arm_files: dict[str, tuple[str, int, str]]) -> None:
    for arm in ARMS:
        keeper = record["keepers"][arm]
        steps = arm_files[arm][1]
        if keeper["weights"] != "ema":
            _fail(f"keepers.{arm}.weights", "must be 'ema'")
        if keeper["config_arm"] != arm:
            _fail(f"keepers.{arm}.config_arm", f"must name arm {arm!r}")
        if keeper["step"] != keeper["registered_steps"]:
            _fail(f"keepers.{arm}.step", "must equal registered_steps")
        if keeper["registered_steps"] != steps:
            _fail(f"keepers.{arm}.registered_steps",
                  f"must equal the committed arm file's steps ({steps})")
        if not _close(keeper["ema_decay"], EMA_DECAY):
            _fail(f"keepers.{arm}.ema_decay", f"must be {EMA_DECAY}")
    if record["keepers"]["control"]["step"] != record["keepers"]["labels_sukun"]["step"]:
        _fail("keepers", "both arms must register the same step")


def _check_arm_file_rules(record: dict, arm_files: dict[str, tuple[str, int, str]]) -> None:
    for arm in ARMS:
        digest, _, committed_path = arm_files[arm]
        entry = record["inputs"][f"arm_file_{arm}"]
        if entry["path"] != committed_path:
            _fail(f"inputs.arm_file_{arm}.path",
                  f"must name the committed arm file {committed_path!r}")
        if entry["sha256"] != digest:
            _fail(f"inputs.arm_file_{arm}.sha256",
                  f"must equal the committed arm file's digest {digest}")


def _check_g1_rules(record: dict) -> None:
    g1 = record["g1"]
    if not _close(g1["se_used"], max(g1["se_bootstrap"], g1["se_binomial"])):
        _fail("g1.se_used", "must equal max(se_bootstrap, se_binomial)")
    if g1["p_10"] >= 0.85:
        expected = -10
    elif g1["p_15"] >= 0.85:
        expected = -15
    else:
        expected = None
    if expected is not None:
        if g1["margin_pts"] != expected:
            _fail("g1.margin_pts", f"power gives {expected}, not {g1['margin_pts']}")
    elif g1["owner_amendment"] is None:
        _fail("g1.owner_amendment", "a margin neither power check gives needs a dated "
                                    "owner amendment")
    if g1["owner_amendment"] is not None:
        if g1["owner_amendment"]["margin_pts"] != g1["margin_pts"]:
            _fail("g1.owner_amendment.margin_pts", "must equal g1.margin_pts")
    if g1["stop_reason"] not in ("power", "cap"):
        _fail("g1.stop_reason", "must be 'power' or 'cap'")
    minutes = g1["listening_minutes"]
    if g1["stop_reason"] == "cap":
        if minutes is None or minutes < 240:
            _fail("g1.listening_minutes", "a cap stop needs a recorded number >= 240")
    elif minutes is not None and minutes > 240:
        _fail("g1.listening_minutes", "a power stop cannot record more than the 240-minute cap")
    if g1["stop_reason"] != "cap" and g1["n"] < 30:
        _fail("g1.n", "must be at least 30 unless the stop reason is 'cap'")


def _check_g2_s4_rules(record: dict) -> None:
    g2 = record["g2"]
    s4 = record["s4"]
    n = g2["n_mid_word"]
    if not 100 <= n <= 200:
        _fail("g2.n_mid_word", "must be between 100 and 200")
    expected_margin = -20 if n < 160 else -15
    if g2["margin_pts"] != expected_margin:
        _fail("g2.margin_pts", f"n={n} gives {expected_margin}")
    if s4["n"] != n:
        _fail("s4.n", "must equal g2.n_mid_word")
    expected_sites = math.floor(0.05 * n)
    if s4["ceiling_sites"] != expected_sites:
        _fail("s4.ceiling_sites", f"must equal floor(0.05 x n) = {expected_sites}")


def _check_margin_rules(record: dict) -> None:
    g3 = record["g3"]
    if not _close(g3["se3"], g3["se3_look"] * CONFIRM_1_SCALE):
        _fail("g3.se3", "must equal se3_look x sqrt(2828 / 5428)")
    if not _close(g3["m3_pts"], g3["gap_pts"] + 3.6 * g3["se3"]):
        _fail("g3.m3_pts", "must equal gap_pts + 3.6 x se3")
    g6 = record["g6"]
    if not _close(g6["margin_per_1000"], 3.0 * g6["se_per_1000"]):
        _fail("g6.margin_per_1000", "must equal 3.0 x se_per_1000")


def _check_hurdle_rules(record: dict, bar: str) -> None:
    section = record[bar]
    if not _close(section["margin"], 3.6 * section["se_confirm_1"]):
        _fail(f"{bar}.margin", "must equal 3.6 x se_confirm_1")
    demoted = section["discordant"] < 10 or section["margin"] > section["h448_look_rate"]
    if section["demoted"] != demoted:
        _fail(f"{bar}.demoted", f"the rule gives demoted={demoted}")
    if demoted and section["demotion_reason"] is None:
        _fail(f"{bar}.demotion_reason", "a demoted bar needs a reason")
    if not demoted and section["demotion_reason"] is not None:
        _fail(f"{bar}.demotion_reason", "a bar not demoted has no demotion reason")


def _check_ceiling_rules(record: dict) -> None:
    if record["x1"]["k"] < 3:
        _fail("x1.k", "must be at least 3")
    s1 = record["s1"]
    expected_ceiling = math.floor(0.10 * s1["population_n"])
    if s1["ceiling_items"] != expected_ceiling:
        _fail("s1.ceiling_items", f"must equal floor(0.10 x n) = {expected_ceiling}")
    expected_demoted = s1["population_n"] < 20
    if s1["demoted"] != expected_demoted:
        _fail("s1.demoted", f"the rule gives demoted={expected_demoted}")
    s3 = record["s3"]
    expected_s3 = s3["unseen_slots"] < 200
    if s3["demoted"] != expected_s3:
        _fail("s3.demoted", f"the rule gives demoted={expected_s3}")


def _check_tau_rules(record: dict) -> None:
    tau = record["tau"]
    if tau["replaced"]:
        if tau["owner_decision"] is None:
            _fail("tau.owner_decision", "a replaced tau needs the owner decision")
        if len(tau["values"]) != 3:
            _fail("tau.values", "must name three values")
        if tau["owner_decision"]["values"] != tau["values"]:
            _fail("tau.owner_decision.values", "must equal tau.values")
    elif tau["values"] != [2, 4, 8]:
        _fail("tau.values", "must be [2, 4, 8] unless replaced by owner decision")


def _check_power_and_a8_rules(record: dict) -> None:
    for bar, section_name in (("G2", "g2"), ("G3", "g3"), ("G8", "g8"),
                              ("G9", "g9"), ("X1", "x1")):
        if not _close(record["power"]["per_bar"][bar], record[section_name]["p_pass"]):
            _fail(f"power.per_bar.{bar}",
                  f"must equal {section_name}.p_pass (one probability per bar)")
    if "p_pass" in record["g6"] and not _close(record["power"]["per_bar"]["G6"],
                                               record["g6"]["p_pass"]):
        _fail("power.per_bar.G6", "must equal g6.p_pass when the record carries one")
    g1 = record["g1"]
    if g1["margin_pts"] == -10 and g1["p_10"] >= 0.85:
        canonical = g1["p_10"]
    elif g1["margin_pts"] == -15 and g1["p_10"] < 0.85 <= g1["p_15"]:
        canonical = g1["p_15"]
    else:
        canonical = None
    if canonical is not None and not _close(record["power"]["per_bar"]["G1"], canonical):
        _fail("power.per_bar.G1",
              f"must equal the selected margin's power ({canonical}); an explicit value is "
              "allowed only for an owner-amended margin")
    per_bar = record["power"]["per_bar"]
    demoted = {bar for bar in DEMOTABLE_BARS if record[bar.lower()]["demoted"]}
    expected_product = math.prod(p for bar, p in per_bar.items() if bar not in demoted)
    if not _close(record["power"]["product"], expected_product):
        _fail("power.product",
              "must equal the product of per_bar over the bars not demoted")
    excused = {
        remedy["bar"] for remedy in record["remedies"]
        if remedy["kind"] == "owner_amendment" and "bar" in remedy
    }
    for name, p in per_bar.items():
        if p < 0.85 and name not in excused:
            _fail(f"power.per_bar.{name}", "must be at least 0.85 unless an owner amendment "
                                           "remedy names the bar")


def _check_precondition_rules(record: dict) -> None:
    pre = record["preconditions"]
    for name in ("no_arm_decoded_on_evaluation_audio", "fresh_confirm_1_not_opened"):
        if pre[name] is not True:
            _fail(f"preconditions.{name}", "an A5 precondition that must hold is false")


def _check_identities(record: dict) -> None:
    arm_files = _committed_arm_files()
    _check_signed_constants(record)
    _check_keeper_rules(record, arm_files)
    _check_arm_file_rules(record, arm_files)
    _check_g1_rules(record)
    _check_g2_s4_rules(record)
    _check_margin_rules(record)
    _check_hurdle_rules(record, "g8")
    _check_hurdle_rules(record, "g9")
    _check_ceiling_rules(record)
    _check_tau_rules(record)
    _check_power_and_a8_rules(record)
    _check_precondition_rules(record)


def validate(record) -> None:
    """Raise ``ValueError`` naming the offending key unless ``record`` is a valid freeze."""
    if not isinstance(record, dict):
        raise ValueError("record: must be a JSON object")
    _check_finite(record)
    _check_shape(record)
    _check_identities(record)
