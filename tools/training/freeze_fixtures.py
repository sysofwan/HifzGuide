"""A complete, valid ``clean-tlog-freeze/1`` record, for the freeze tests (#348).

Test support, not production code: it spells out every key architect r24 §1 and principal r11 §3
list, with placeholder values, so ``test_freeze_record`` (the schema) and ``test_freeze_guard``
(the guard) start from one record that ``training.freeze_record.validate`` must accept and then
break one thing at a time. Every value obeys the signed rule identities of principal r11 §4
(margins from SEs, ceilings from populations, demotion thresholds); each derived field is
computed here by the same expression the identity states, so a validator comparing with
``math.isclose`` accepts it. No number is a measurement.
"""

from __future__ import annotations

import functools
import hashlib
import math
import subprocess
from pathlib import Path

#: The pinned documents (SHA-256 of the committed files; the parent is the owner-signed draft).
PREREGISTRATION_SHA256 = "b76f0b1b10128c2f87c4762a0b50ed76eaa00edba21a7e3b1203a5bc553f6615"
AMENDMENT_1_SHA256 = "52eea09a6308927cd80da2c5386791067ff3c097b72244005591eaae0faf01b6"
SIGNED_PARENT_SHA256 = "66517f716f1ef55690c5ed966a19a56e3b56d4ab029591506ee4ff710cfda63e"
H448_SHA256 = "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a"
#: Amendment 1 A8: the SHA-256 of each list's sorted site ids joined by newlines.
A8_DIGESTS = {
    "letter_swap": "0da76bdcdbb7da5fdb32252145f4b20b39f368c7c294f485c7714f19d22fc23f",
    "shaddah_not_prescribed": "691dc4ef3cf9ea596e20e0ff714c61a55b236474aee6cbe976e376de406b3328",
    "mushaf_letter": "05bc1986fae6fc54b20d30ef29085e51cd203e35222818854ae3b75498bc486d",
    "shaddah_as_prescribed": "da48d572eac3fa090e936b5fd0d822f13c18b4d60f59f4f970c82b1f197f2eb5",
}
#: A8 fixes the site counts for all four lists and the clip counts only for the first two.
A8_SITES = {"letter_swap": 45, "shaddah_not_prescribed": 22, "mushaf_letter": 364,
            "shaddah_as_prescribed": 42}
A8_CLIPS = {"letter_swap": 44, "shaddah_not_prescribed": 18, "mushaf_letter": 9,
            "shaddah_as_prescribed": 9}  # the last two clip counts are placeholders
#: Digests the signed documents fix for committed inputs (prereg §1, A4, A8).
SIGNED_INPUT_DIGESTS = {
    "label_set_manifest": "55e1d9fce4726a311b17d12c2f885e58d05af70a14308b4be58b7a9777f967ad",
    "look_mistake_draw": "4f75681819433d6c5c345dc7971d195568c04b96ada74c835057cdc9778ffde9",
    "look_mistake_key": "6821e054ab46051cdcb18180c6cb6e02dda986dce6757adbb5abc43cd422ef62",
    "truth_panel_verdicts":
        "6b682d06ce927f896230c658e64c0f0cbadbebcc020e392239db500ba468b009",
    "deliberate_sites": "a60d315c428d1f29f1a83ab10b0a32a802f618f42371d871966a427df5ac69e5",
    "ship_a_worklist": "097181fd5d56316c057c5f615812e262ab73bcf4a788d6f5e75ef67cd3576bb0",
    "listening_verdicts": "447ffc05633231f7f9d1ffcd404144445254344146fec5c856f92124d80c060d",
}
BASE_MODEL_REVISION = "01a1ef9fbe40d144ef845101e89ff924aed3fef5"
#: ``training/arms/*.json``'s ``steps``: what both keepers registered.
ARM_STEPS = 15060

REPO_ROOT = Path(__file__).resolve().parents[2]
ARM_FILE_PATHS = {"control": "tools/training/arms/control.json",
                  "labels_sukun": "tools/training/arms/labels_sukun.json"}


@functools.cache
def committed_arm_file_digests() -> dict[str, str]:
    """SHA-256 of each arm file as committed at HEAD: what ``inputs.arm_file_<arm>`` binds to."""
    return {
        arm: hashlib.sha256(subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", f"HEAD:{path}"], check=True,
            capture_output=True).stdout).hexdigest()
        for arm, path in ARM_FILE_PATHS.items()
    }


#: Every name ``inputs`` must carry, each ``{"path": ..., "sha256": ...}``.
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
    "arm_file_control", "arm_file_labels_sukun", "label_set_manifest", "x2_text_prior_references",
    "g1_power_record",
)
#: The decode fingerprints the freeze fixes, one per committed baseline decode set.
DECODE_SETS = ("fresh_look", "deliberate_takes", "qdat")
LIST_NAMES = tuple(A8_DIGESTS)
#: Every bar with a margin (prereg §6, "for every bar with a margin"); H1 has none.
BAR_NAMES = ("G1", "G2", "G3", "G6", "G8", "G9", "X1")
#: The bars an owner-signed demotion rule can take out of the power product (G8 and G9).
DEMOTABLE_BARS = {"G8": "g8", "G9": "g9"}
#: G3's SE3 is read on fresh.look and projected to confirm.1 by sqrt(2828 / 5428) (prereg §6).
CONFIRM_1_SCALE = math.sqrt(2828 / 5428)
G3_SE3_LOOK = 0.9


def reprice(record: dict) -> dict:
    """Set ``power.product`` to the product of ``per_bar`` over the bars not demoted (prereg §6).

    Tests that edit one bar's power call this so only the rule they mean to break is broken.
    """
    per_bar = record["power"]["per_bar"]
    demoted = {bar for bar, section in DEMOTABLE_BARS.items() if record[section]["demoted"]}
    record["power"]["product"] = math.prod(p for bar, p in per_bar.items() if bar not in demoted)
    return record


def _hex(char: str, length: int = 64) -> str:
    return char * length


def _keeper(sha256: str, arm: str) -> dict:
    return {"sha256": sha256, "step": ARM_STEPS, "registered_steps": ARM_STEPS, "weights": "ema",
            "ema_decay": 0.999, "config_arm": arm, "completion_sha256": _hex("6"),
            "run_config_sha256": _hex("7"), "provenance_sha256": _hex("8")}


def hurdle(*, se_confirm_1: float = 0.01, h448_look_rate: float = 0.3, discordant: int = 100,
           demoted: bool = False, demotion_reason: str | None = None) -> dict:
    """A G8/G9 entry whose margin is ``3.6 x se_confirm_1`` (prereg §5)."""
    return {"se_look": 0.01, "se_confirm_1": se_confirm_1, "margin": 3.6 * se_confirm_1,
            "h448_look_rate": h448_look_rate, "discordant": discordant, "demoted": demoted,
            "demotion_reason": demotion_reason, "p_pass": 0.9}


def g2_and_s4(n: int, margin_pts: int) -> tuple[dict, dict]:
    """The G2 and S4 entries for ``n`` mid-word sites (S4 mirrors G2's n; ceiling ``floor(0.05 n)``)."""
    g2 = {"n_mid_word": n, "margin_pts": margin_pts, "planning_discordant_per_100": 40,
          "p_pass": 0.9}
    return g2, {"n": n, "ceiling_sites": math.floor(0.05 * n)}


def valid_record(*, control_sha256: str = _hex("c"), labels_sukun_sha256: str = _hex("d")) -> dict:
    """A fresh, mutable record that passes ``freeze_record.validate`` (the keepers' SHA-256 are
    arguments because the guard compares them with the checkpoint file's)."""
    g2, s4 = g2_and_s4(100, -20)
    record = {
        "schema": "clean-tlog-freeze/1",
        "status": "complete",
        "frozen_on": "2026-12-24",
        "generator": {"module": "training.clean_tlog_freeze", "git_commit": _hex("1", 40)},
        "documents": {
            "preregistration_sha256": PREREGISTRATION_SHA256,
            "amendment_1_sha256": AMENDMENT_1_SHA256,
            "signed_parent_sha256": SIGNED_PARENT_SHA256,
        },
        "pins": {
            "muraja_commit": _hex("2", 40),
            "muraja_regression_commit": "028bc513eeb233caa7240a5c37c423da59f3d9d7",
            "harness_binary_sha256": _hex("3"),
            "quran_db_sha256": _hex("4"),
            "base_model": {"hub_id": "obadx/muaalem-model-v3_2",
                           "revision": BASE_MODEL_REVISION},
            "h448_sha256": H448_SHA256,
        },
        "keepers": {"control": _keeper(control_sha256, "control"),
                    "labels_sukun": _keeper(labels_sukun_sha256, "labels_sukun")},
        "inputs": {
            **{name: {"path": f"data/{name}.json", "sha256": _hex("a")} for name in INPUT_NAMES},
            **{name: {"path": f"data/{name}.json", "sha256": digest}
               for name, digest in SIGNED_INPUT_DIGESTS.items()},
            **{f"arm_file_{arm}": {"path": ARM_FILE_PATHS[arm], "sha256": digest}
               for arm, digest in committed_arm_file_digests().items()},
            # A directory is hashed by listing the files used.
            "exposure_registry": {"path": "tools/tadabur/exposure", "sha256": _hex("a"),
                                  "files": [{"path": "tools/tadabur/exposure/h448.json",
                                             "sha256": _hex("9")}]},
        },
        "decode": {name: {"mode": "muraja-app-checks-v2", "weights_dtype": "bf16",
                          "batch_size": 16, "device_type": "cuda", "autocast": True}
                   for name in DECODE_SETS},
        "preconditions": {
            "look_mistakes_sitting_last_commit": _hex("e", 40),
            "deliberate_takes_sitting_last_commit": _hex("f", 40),
            "no_arm_decoded_on_evaluation_audio": True,
            "fresh_confirm_1_not_opened": True,
        },
        "statistics": {
            "replicates": 10000,
            "seed": "clean-tlog-verdict-2026-12",
            "seed_int": 1234567890123456789,
            "bound": "type7 2.5/97.5",
            "undefined_replicate": "adverse_endpoint",
            "clusters": {"tlog": "surah", "deliberate_takes": "site",
                         "truth_panel": "within_ht_cell", "look_mistakes": "within_ht_cell",
                         "qdat": "reciter"},
        },
        "ungradable": {"rule": ["no_ayah", "55:17", "90:8-10", "106:1-4"]},
        "tau": {"values": [2, 4, 8], "no_dial_row": True, "replaced": False,
                "owner_decision": None},
        "tau_s": {"value": 0.5, "reported": [0.1, 0.9]},
        "h1": {"se_look": 0.01, "se_confirm_1_projected": 0.01, "bar_point": 0.80,
               "bar_upper": 1.00},
        "g1": {"cells": ["consonant", "shaddah", "skipped", "unrecorded"], "n": 100, "x": 50,
               "se_bootstrap": 0.05, "se_binomial": 0.04, "se_used": 0.05, "p_10": 0.9,
               "p_15": 0.95, "margin_pts": -10, "stop_reason": "power", "blocks": 2,
               "listening_minutes": None, "owner_amendment": None},
        "g2": g2,
        "g3": {"gap_pts": 1.0, "gap_basis": "own_set", "se3_look": G3_SE3_LOOK,
               "se3": G3_SE3_LOOK * CONFIRM_1_SCALE, "se3_basis": "both_graded",
               "m3_pts": 1.0 + 3.6 * G3_SE3_LOOK * CONFIRM_1_SCALE, "p_pass": 0.9,
               # reported beside the signed values, never gated (owner, 2026-12-24)
               "gap_pts_both_graded": -0.5,
               "m3_pts_both_graded": -0.5 + 3.6 * G3_SE3_LOOK * CONFIRM_1_SCALE},
        "g6": {"se_per_1000": 1.0, "margin_per_1000": 3.0 * 1.0},
        "g8": hurdle(),
        "g9": hurdle(),
        "x1": {"discordant_base_h448": 100, "k": 60, "p_pass": 0.9,
               "engine": "site_outcomes", "sites": "first_n_mid_word_kept_drop"},
        "s1": {"population_n": 100, "ceiling_items": math.floor(0.10 * 100), "demoted": False,
               "engine": "harness"},
        # 1,000 fresh.look unseen slots project to floor(1000 x 5428 / 2828) = 1,919 (owner,
        # 2026-12-24); that is outside the 100-400 window that needs an owner remedy.
        "s3": {"unseen_slots": 1919, "demoted": False, "basis": "fresh_look_gating_scaled",
               "look_count": 1000, "cases": ["mid_word", "wasl_final", "sakt"],
               "engine": "site_outcomes"},
        "s4": s4,
        "g7": {"seed": "clean-tlog-catch-loss-2026-12", "sample_size": 100,
               "excluded_words_from": ["truth_panel_verdicts", "look_mistake_verdicts"]},
        "flag_cause_split": {"other_consonant_only_share": 0.1, "tashkeel_only_share": 0.2,
                             "h448_only_words": 10, "h448_only_other_consonant_only": 2,
                             "at_pin": {"h448_flagged_words": 40,
                                        "other_consonant_only_share": 0.15,
                                        "tashkeel_only_share": 0.25, "h448_only_words": 12,
                                        "h448_only_other_consonant_only": 3}},
        "a8": {"lists": {name: {"sha256": digest, "sites": A8_SITES[name],
                                "clips": A8_CLIPS[name]}
                         for name, digest in A8_DIGESTS.items()},
               "h448_check_sites": 443},
        "power": {"per_bar": {name: 0.9 for name in BAR_NAMES}, "product": 0.0,
                  "h4": 0.8, "h5": 0.8},
        "remedies": [],
    }
    return reprice(record)
