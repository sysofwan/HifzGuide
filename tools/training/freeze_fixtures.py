"""A complete, valid ``clean-tlog-freeze/1`` record, for the freeze tests (#348).

Test support, not production code: it spells out every key architect r24 §1 lists, with
placeholder values, so ``test_freeze_record`` (the schema) and ``test_freeze_guard`` (the guard)
start from one record that ``training.freeze_record.validate`` must accept and then break one
thing at a time. No number here is a bar, a margin or a measurement.
"""

from __future__ import annotations

#: The pinned documents (SHA-256 of the committed files; the parent is the owner-signed draft).
PREREGISTRATION_SHA256 = "b76f0b1b10128c2f87c4762a0b50ed76eaa00edba21a7e3b1203a5bc553f6615"
AMENDMENT_1_SHA256 = "52eea09a6308927cd80da2c5386791067ff3c097b72244005591eaae0faf01b6"
SIGNED_PARENT_SHA256 = "66517f716f1ef55690c5ed966a19a56e3b56d4ab029591506ee4ff710cfda63e"
H448_SHA256 = "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a"

#: Every name ``inputs`` must carry, each ``{"path": ..., "sha256": ...}``.
INPUT_NAMES = (
    "fresh_look_manifest", "fresh_meta", "fresh_confirm_1_manifest",
    "dial_manifest_base_look", "dial_manifest_h448_look",
    "substitution_sizing_words", "substitution_sizing_json",
    "look_mistake_key", "look_mistake_draw", "look_mistake_allocation", "look_mistake_order",
    "look_mistake_verdicts", "deliberate_sites", "deliberate_take_log",
    "deliberate_takes_provenance", "deliberate_decodes_base", "deliberate_decodes_h448",
    "truth_panel_worklist", "truth_panel_draw", "truth_panel_verdicts",
    "qdat_worklist", "qdat_decodes_base", "qdat_decodes_h448",
    "ship_a_worklist", "listening_verdicts", "exclusion_verdicts",
    "exposure_registry", "plant_pairs", "arm_log_control", "arm_log_labels_sukun",
)
LIST_NAMES = ("letter_swap", "shaddah_not_prescribed", "mushaf_letter", "shaddah_as_prescribed")
BAR_NAMES = ("H1", "G1", "G2", "G3", "G6", "G8", "G9", "X1")


def _hex(char: str, length: int = 64) -> str:
    return char * length


def _keeper(sha256: str, arm: str) -> dict:
    return {"sha256": sha256, "step": 15060, "registered_steps": 15060, "weights": "ema",
            "ema_decay": 0.999, "config_arm": arm}


def valid_record(*, control_sha256: str = _hex("c"), labels_sukun_sha256: str = _hex("d")) -> dict:
    """A fresh, mutable record that passes ``freeze_record.validate`` (the keepers' SHA-256 are
    arguments because the guard compares them with the checkpoint file's)."""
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
            "harness_binary_sha256": _hex("3"),
            "quran_db_sha256": _hex("4"),
            "base_model": {"hub_id": "obadx/muaalem-model-v3_2", "revision": _hex("5", 40)},
            "h448_sha256": H448_SHA256,
        },
        "keepers": {"control": _keeper(control_sha256, "control"),
                    "labels_sukun": _keeper(labels_sukun_sha256, "labels_sukun")},
        "inputs": {name: {"path": f"data/{name}.json", "sha256": _hex("a")}
                   for name in INPUT_NAMES},
        "statistics": {
            "replicates": 10000,
            "seed": "clean-tlog-verdict-2026-12",
            "seed_int": 1234567890123456789,
            "bound": "type7 2.5/97.5",
            "undefined_replicate": "adverse_endpoint",
            "clusters": {"tlog": "surah", "deliberate_takes": "site",
                         "truth_panel": "within_ht_cell", "look_mistakes": "within_ht_cell"},
        },
        "ungradable": {"rule": ["no_ayah", "55:17", "90:8-10", "106:1-4"]},
        "tau": {"values": [2, 4, 8], "no_dial_row": True, "replaced": False,
                "owner_decision": None},
        "tau_s": {"value": 0.5, "reported": [0.1, 0.9]},
        "h1": {"se_look": 0.01, "se_confirm_1_projected": 0.01, "bar_point": 0.80,
               "bar_upper": 1.00},
        "g1": {"cells": ["consonant", "shaddah", "skipped", "unrecorded"], "n": 100, "x": 50,
               "se_bootstrap": 0.05, "se_binomial": 0.05, "se_used": 0.05, "p_10": 0.9,
               "p_15": 0.9, "margin_pts": -10, "stop_reason": "power", "blocks": 2,
               "owner_amendment": None},
        "g2": {"n_mid_word": 100, "margin_pts": -20, "planning_discordant_per_100": 40,
               "p_pass": 0.9},
        "g3": {"gap_pts": 1.0, "se3": 0.5, "m3_pts": 1.0, "p_pass": 0.9},
        "g6": {"se_per_1000": 1.0, "margin_per_1000": 2.0},
        "g8": _hurdle(),
        "g9": _hurdle(),
        "x1": {"discordant_base_h448": 100, "k": 60, "p_pass": 0.9},
        "s1": {"population_n": 100, "ceiling_items": [], "demoted": False},
        "s3": {"unseen_slots": 100, "demoted": False},
        "s4": {"n": 100, "ceiling_sites": []},
        "g7": {"seed": "clean-tlog-catch-loss-2026-12", "sample_size": 100,
               "excluded_words_from": ["truth_panel_verdicts", "look_mistake_verdicts"]},
        "flag_cause_split": {"other_consonant_only_share": 0.1, "tashkeel_only_share": 0.2,
                             "h448_only_words": 10, "h448_only_other_consonant_only": 2},
        "a8": {"lists": {name: {"sha256": _hex("b"), "sites": 10, "clips": 9}
                         for name in LIST_NAMES},
               "h448_check_sites": 443},
        "power": {"per_bar": {name: 0.9 for name in BAR_NAMES}, "product": 0.5},
        "remedies": [],
    }
    return record


def _hurdle() -> dict:
    return {"se_look": 0.01, "se_confirm_1": 0.01, "margin": 0.02, "h448_look_rate": 0.3,
            "discordant": 100, "demoted": False, "demotion_reason": None, "p_pass": 0.9}
