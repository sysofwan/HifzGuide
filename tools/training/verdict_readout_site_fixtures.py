"""Synthetic site files and the synthetic frozen inputs behind them, for the verdict readout's
site rows (#348, PR 3a). Test support, not production code; nothing here is a measurement.

The site files are the ones ``training.verdict_sites`` writes and reads (the one module of the
format, which #410 will call). ``Data`` holds, per ``(kind, model, variant)``, the rows and the
decode-manifest digest and fingerprint the file names, plus the bytes of the frozen inputs the
site rows read beside them (``look_mistake_key``, ``look_mistake_verdicts``,
``deliberate_sites``, ``truth_panel_draw``, ``truth_panel_verdicts``, ``ship_a_worklist``,
``ship_a_sites``, ``listening_verdicts``). Five of those inputs have owner-signed digests in
``freeze_record.SIGNED_CONSTANTS``; ``signed`` swaps those constants for the synthetic bytes'
digests (and the A8 list digests and counts) for the duration of a test, so the record still
validates. The real files are never opened.

Rules, by model index (base 0, h448 1, control 2, labels_sukun 3), are modular and differ by
model so every bar has something to read. ``KNOBS`` are the few dials a test turns.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import pytest

from training import freeze_fixtures as ff
from training import freeze_record
from training import verdict_readout_fixtures as fx

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS = fx.MODELS
ARMS = fx.ARMS
DIAL_MODELS = ("h448", "control", "labels_sukun")
TAUS = fx.TAUS
INDEX = {model: i for i, model in enumerate(MODELS)}
KINDS = ("look_words", "takes", "panel", "ship_a", "plants")
#: ``flag_tashkeel`` exists for the three models whose confirm.1 grades carry the cause (r30 §6).
FLAG_TASHKEEL_MODELS = ("h448", "control", "labels_sukun")
#: Kinds that also exist as labels_sukun's reported tau_s variant files.
VARIANT_KINDS = ("takes", "panel", "tau_s_words")
#: ``tau_s_words`` exists only as labels_sukun's reported-tau_s variant files.
VARIANT_ONLY_KINDS = ("tau_s_words",)
ALL_KINDS = KINDS + ("flag_tashkeel",) + VARIANT_ONLY_KINDS
VARIANTS = ("tau_s=0.1", "tau_s=0.9")
HARAKAS = ("fatha", "damma", "kasra")

FIELDS = {
    "look_words": ("key", "word", "surah", "gating", "graded", "flagged", "flagged_balanced",
                   "causes", "margin"),
    "takes": ("site_id", "intent", "stratum", "prescribed", "graded", "flagged",
              "flagged_balanced", "margin", "tashkeel_at_site", "harness_heard_at_site",
              "harness_blind", "committed", "carrier_aligned", "followed_text"),
    "panel": ("site_id", "prescribed", "committed", "carrier_aligned", "harness_heard_at_site",
              "harness_dropped"),
    "ship_a": ("site_id", "committed", "carrier_aligned", "clip_sha256"),
    "plants": ("pair_id", "role", "graded", "flagged", "margin"),
    "flag_tashkeel": ("key", "word", "tashkeel_errors"),
    "tau_s_words": ("key", "word", "surah", "graded", "flagged"),
}
#: The record's decode fingerprint each kind is bound to; ``ship_a`` has its own engine.
DECODE_OF = {"look_words": "fresh_look", "panel": "fresh_look", "takes": "deliberate_takes",
             "plants": "deliberate_takes", "flag_tashkeel": "fresh_look",
             "tau_s_words": "fresh_look"}
#: Ship A's own decode engine, apart from the model (architect r30 §4).
SHIP_A_ENGINE = {"mode": "confirmed-stream-v2-flush", "weights_dtype": "fp32",
                 "policy": "fp32-features-v1", "autocast": True, "device_type": "cuda",
                 "batch_size": 16}
#: Frozen inputs whose SHA-256 base and h448 site files must name as their decode manifest.
MANIFEST_INPUTS = {
    ("takes", "base"): "deliberate_decodes_base", ("takes", "h448"): "deliberate_decodes_h448",
    ("look_words", "base"): "dial_manifest_base_look",
    ("look_words", "h448"): "dial_manifest_h448_look",
    ("panel", "base"): "dial_manifest_base_look", ("panel", "h448"): "dial_manifest_h448_look",
}
#: The decode set a kind's manifest belongs to (one manifest per model and decode set).
MANIFEST_SET = {"look_words": "fresh_look", "panel": "fresh_look", "takes": "deliberate_takes",
                "tau_s_words": "confirm_1", "flag_tashkeel": "confirm_1", "ship_a": "ship_a",
                "plants": "plants"}
MANIFEST_DIR = "tools/tadabur/verdict_decodes"
FRAME_LIST = "tools/tadabur/verdict_decodes/confirm_1_frame.jsonl"
#: Ship A's own decode settings that the manifest, not the site file, carries (architect r30 §4).
SHIP_A_PRODUCER = {"segment_margin_s": 0.5, "block": 0}
#: Where the real freeze record keeps the inputs the A8 and #341 populations are derived from;
#: the synthetic checkout uses the same layout, so a reader may go by record name or by path.
REAL_PATHS = {
    "deliberate_sites": "tools/tadabur/deliberate_takes/sites.jsonl",
    "deliberate_take_log": "tools/tadabur/deliberate_takes/takes.jsonl",
    "deliberate_take_references": "tools/tadabur/deliberate_takes/references.jsonl",
    "ship_a_worklist": "tools/tadabur/ship_a/worklist.jsonl",
    "ship_a_sites": "tools/tadabur/ship_a/sites.jsonl",
    "ship_a_waqf_guard": "tools/tadabur/ship_a/waqf_guard.jsonl",
    "ship_a_onset_guard": "tools/tadabur/ship_a/onset_guard.jsonl",
    "listening_verdicts": "tools/tadabur/listening_session/verdicts.jsonl",
    "exclusion_verdicts": "tools/tadabur/listening_session/verdicts.jsonl",
    "staged_audio_clips": "tools/tadabur/staged_audio/clips.jsonl",
    "plant_pairs": "tools/tadabur/plant_v2/plants.jsonl",
    "x2_text_prior_references": "tools/tadabur/exposure/tlog.training.v2.rows.json",
    "label_set_seen_ayat": "tools/training/label_run/2026-12-07-full-r2/seen_ayat.json",
    "quran_db": "data/quran.db",
}
#: The one exposure-registry file the synthetic registry holds: a barred use (unseen violations).
REGISTRY_FILE = "tools/tadabur/exposure/decode_evalset.dev.jsonl"
CASES = ("mid_word", "wasl_final", "sakt", "waqf_final", "geminate")
#: The committed #379 files the plant admission is derived from (copied into the checkout).
PLANT_FILES = ("verdicts.jsonl", "blind_check.jsonl", "readout.json", "SHA256SUMS")
PLANT_DIR = "tools/tadabur/plant_v2"


KNOBS = {
    "s4_hits": 5,           # correct takes where labels_sukun's harness heard a sukun (<= 9)
    "s1_extra_hits": 0,     # S1 hits above the ceiling (0 = exactly at the ceiling)
    "panel_dense": True,    # enough dropped panel slots for a population of 20 or more
    "unaligned_every": 17,  # drop takes whose carrier is unaligned
    "world": {},            # knobs of verdict_readout_world.World (x2_correct, seen_every, cut)
    "untidy": (),           # which parts of the committed inputs' mess to add: see UNTIDY
    "panel_word_items": 0,  # set by ``untidy``: panel items with no prescribed mark
}

#: What the real committed inputs have that the tidy fixtures do not (selfcheck r1, S1.1-S1.4).
#: ``knobs["untidy"]`` names the parts to add (``ALL_UNTIDY`` for every one). Each part adds ONLY
#: rows the registered populations must leave out, so the readout of an untidy run must equal the
#: readout of the tidy run on every row the extras must not move.
UNTIDY = {
    "extension_mid_sites": 15,   # deliberate_sites lists mid-word sites past g2.n_mid_word
    "a8_foreign_verdicts": 3,    # owner verdicts on sites that are not on the worklist
    "a8_other_sites": 40,        # ship_a/sites.jsonl rows that are not A8 sites at all
    "panel_word_items": 4,       # panel draw items of kind "word" with no prescribed mark
}
#: The four ways a worklist site leaves amendment A8's lists, as extra worklist sites a8:20-23.
A8_DROPPED = {"unanswered": 20, "unclear": 21, "not_hafs": 22, "unseen": 23}
ALL_UNTIDY = (*A8_DROPPED, "foreign_verdicts", "ship_a_sites_rows", "extension", "word_items")
REMADE = ("mid_word:84:5:4", "mid_word:75:38:28")


def _sha(payload) -> str:
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _jsonl(rows) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                   for row in rows).encode("utf-8")


# --- #381 look mistakes ----------------------------------------------------------------------

LOOK_STRATA = {
    "base_flagged:consonant": (12, 20.0), "base_flagged:shaddah": (6, 10.0),
    "base_flagged:skipped": (4, 8.0), "base_flagged:unrecorded": (4, 5.0),
    "base_flagged:tashkeel": (6, 15.0), "none": (6, 3.0),
}
G1_CELLS = ("base_flagged:consonant", "base_flagged:shaddah", "base_flagged:skipped",
            "base_flagged:unrecorded")


def look_key() -> list[dict]:
    rows, i = [], 0
    for stratum, (count, weight) in LOOK_STRATA.items():
        for _ in range(count):
            rows.append({
                "id": f"lm{i:02d}", "stratum": stratum, "rank": i,
                "key": f"clean:clean-{i // 4:05d}-of-00411:{i}", "word": i % 5 + 1,
                "window_index": 0, "weight": weight, "pi": 1.0 / weight,
                "group_key": f"g{i}.flac",
                "base": {"causes": [], "flagged": True, "graded": True},
                "h448": {"causes": [], "flagged": True, "graded": True}})
            i += 1
    return rows


def look_verdicts() -> list[dict]:
    rows = []
    for i, row in enumerate(look_key()):
        if i % 10 == 9:
            continue  # not yet answered
        verdict = "unclear" if i % 7 == 3 else ("correct" if i % 3 == 1 else "mistake")
        kinds = ["haraka"] if verdict == "mistake" and i % 3 == 2 else (
            ["letter"] if verdict == "mistake" else [])
        rows.append({"id": row["id"], "kinds": kinds, "note": "", "sub_reason": None,
                     "verdict": verdict, "whole_played": False})
    return rows


def look_word_row(model: str, key_row: dict, i: int) -> dict:
    m = INDEX[model]
    graded = (i + (1 if model == "control" else m)) % 11 != 0  # control grades h448's words
    flagged = {"base": True, "h448": i % 9 != 0, "control": i % 9 != 0 or i % 4 == 0,
               "labels_sukun": i % 5 != 0}[model]
    return {"key": key_row["key"], "word": key_row["word"], "surah": 1, "gating": True,
            "graded": graded, "flagged": flagged and graded,
            "flagged_balanced": flagged and graded and i % 2 == 0, "causes": [],
            "margin": float((i * 7 + m * 3) % 13 + 3)}


# --- #341 takes ------------------------------------------------------------------------------

N_MID = 100
N_FINAL = 10


def take_sites(extension: int = 0) -> list[dict]:
    """The committed site list: ``N_MID`` mid-word sites, then ``extension`` more mid-word sites
    nobody recorded (the real file lists 200 and recording stopped at 165), then the final-wasl
    sites. The recorded sites are ``recorded_sites``."""
    mid = [f"mid_word:{3 + i % 50}:{i}:{i + 1}" for i in range(N_MID - len(REMADE))]
    mid[10:10] = list(REMADE)
    sites = [{"site_id": site_id, "stratum": "mid_word", "position": i % 2}
             for i, site_id in enumerate(mid)]
    sites += [{"site_id": f"mid_word:{60 + k}:{500 + k}:{700 + k}", "stratum": "mid_word",
               "position": k % 2} for k in range(extension)]
    sites += [{"site_id": f"final_wasl:{k}:1:1", "stratum": "final_wasl", "position": 0}
              for k in range(N_FINAL)]
    return sites


def recorded_sites(sites: list[dict]) -> list[dict]:
    """The registered #341 sites: the first ``N_MID`` mid-word sites and every final-wasl site."""
    mid = [site for site in sites if site["stratum"] == "mid_word"][:N_MID]
    return mid + [site for site in sites if site["stratum"] == "final_wasl"]


def take_log(sites: list[dict]) -> list[dict]:
    """The owner's take log of the recorded sites: a kept take per intent, and for every fifth
    site an earlier take the owner discarded (the real log has retakes)."""
    rows = []
    for i, site in enumerate(recorded_sites(sites)):
        for order, intent in enumerate(("correct", "drop"), 1):
            name = site["site_id"].replace(":", "_")
            stamp = f"2026-12-07T15:{i % 60:02d}:{order:02d}.000000+00:00"
            takes = [(1, i % 5 != 0)] if i % 5 else [(1, False), (2, True)]
            for take_n, kept in takes:
                rows.append({"site_id": site["site_id"], "intent": intent, "order": order,
                             "take_n": take_n, "device": "Synthetic mic",
                             "sha256": _sha(f"{name}:{intent}:{take_n}"), "duration": 5.0,
                             "kept": kept, "audio_filename": f"{name}_{intent}_t{take_n:02d}.wav",
                             "recorded_at": stamp})
    return rows


def take_references(sites: list[dict]) -> list[dict]:
    """The frozen reference file of the take sites: each recorded site's ``prescribed`` mark is
    the one its take rows carry (``take_row``); the reference text itself is not read."""
    prescribed = {site["site_id"]: HARAKAS[i % 3] for i, site in enumerate(recorded_sites(sites))}
    return [{"site_id": site["site_id"], "reference": "x", "word_offsets": [0, 1],
             "reference_index": 0, "prescribed": prescribed.get(site["site_id"], HARAKAS[0]),
             "rule": "plain"} for site in sites]


def take_manifest_items(sites: list[dict]) -> list[dict]:
    """The items of a take decode manifest, shaped like the committed ones (``deliberate_decodes_
    {base,h448}``): one per kept take of the log, in log order, named ``{site_id}#{intent}#
    {take_n}`` and carrying the take's wav digest (``wav_sha256``) and its decode."""
    items = []
    for row in take_log(sites):
        if not row["kept"]:
            continue
        _, surah, ayah, *_ = row["site_id"].split(":")
        items.append({
            "audio_filename": row["audio_filename"], "audio_samples": 90112, "ayah": int(ayah),
            "checks": [{"flush": False, "hop": "", "overlap": "x"}], "intent": row["intent"],
            "key": f"{row['site_id']}#{row['intent']}#{row['take_n']}",
            "site_id": row["site_id"], "surah": int(surah), "take_n": row["take_n"],
            "wav_sha256": row["sha256"], "window_end": 5, "window_start": 0})
    return items


def take_margins_path(model: str) -> str:
    return f"{MANIFEST_DIR}/{model}.take_margins.json"


def take_row(model: str, site: dict, intent: str, i: int, knobs: dict) -> dict:
    m = INDEX[model]
    prescribed = HARAKAS[i % 3]
    drop = intent == "drop"
    graded = (i + m) % 13 != 5 if drop else (i + 2 * m) % 19 != 7
    if drop:
        flagged = {"base": i % 3 != 0, "h448": (i + 1) % 3 != 0,
                   "control": (i + 1) % 3 != 0 or i % 5 == 0,
                   "labels_sukun": (i + 1) % 3 != 0 and i % 4 != 0}[model]
    else:
        flagged = (i + m) % 7 == 0
    followed = (i + m) % 4 == 0 if drop else True
    aligned = i % knobs["unaligned_every"] != 0 if drop else True
    committed = prescribed if followed else None
    if not drop and model == "labels_sukun" and i % 9 == 0:
        committed = "sukun"  # decode level, a different set from the harness's
    return {"site_id": site["site_id"], "intent": intent, "stratum": site["stratum"],
            "prescribed": prescribed, "graded": graded, "flagged": flagged and graded,
            "flagged_balanced": flagged and graded and i % 2 == 0,
            "margin": float((i * 5 + m * 4) % 13 + 3),
            "tashkeel_at_site": bool(flagged and graded and i % 5 == 0),
            "harness_heard_at_site": None, "harness_blind": i % 7 == 0 and not drop,
            "committed": committed, "carrier_aligned": aligned,
            "followed_text": bool(followed and aligned) if drop else followed}


# --- #340 panel ------------------------------------------------------------------------------

N_PANEL = 120


def panel_items(word_items: int = 0) -> list[dict]:
    """The panel draw's items. The real draw also holds ``kind == "word"`` items with no
    ``prescribed`` mark (the last ``word_items`` here) and some whose prescribed mark is a sukun."""
    names = ("random", "teacher_flagged", "teacher_passed")
    items = [{"item_id": f"p{i:03d}", "prescribed": HARAKAS[i % 3], "strata": [names[i % 3]],
              "question": "tashkeel", "kind": "site", "split": "train", "shard_file": f"s{i:03d}",
              "row": i} for i in range(N_PANEL)]
    for item in items[N_PANEL - word_items:]:
        item.update(kind="word", question="word")
        del item["prescribed"]
    return items


def panel_draw(word_items: int = 0) -> dict:
    return {"items": panel_items(word_items), "strata": {
        "random": {"drawn": 40, "population": 4000, "weight": 100.0},
        "teacher_flagged": {"drawn": 40, "population": 12000, "weight": 300.0},
        "teacher_passed": {"drawn": 40, "population": 80000, "weight": 2000.0}}}


def panel_verdicts(word_items: int = 0) -> list[dict]:
    rows = []
    for i, item in enumerate(panel_items(word_items)):
        if item["kind"] == "word":
            rows.append({"heard": "unclear" if i % 2 else "correct", "note": "",
                         "site_id": item["item_id"]})
            continue
        heard = item["prescribed"]
        if i % 5 == 0:
            heard = HARAKAS[(i + 1) % 3]
        if i % 11 == 5:
            heard = "sukun"
        if i % 13 == 12:
            heard = "unclear"
        rows.append({"heard": heard, "note": "", "site_id": item["item_id"]})
    return rows


def panel_key(i: int) -> str:
    return f"train:s{i:03d}:{i}"


def panel_worklist(word_items: int = 0) -> list[dict]:
    """The panel worklist: one word of five phonemes per item, the site on it."""
    return [{"id": item["item_id"], "word_offsets": [0, 5, 10], "reference_index": 1,
             "word_index": 0} for item in panel_items(word_items)]


def _gz(payload: bytes) -> bytes:
    import gzip
    import io

    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as out:
        out.write(payload)
    return buffer.getvalue()


def dial_base_manifest(word_items: int = 0) -> bytes:
    """The base look dial manifest, as far as the S1 derivation reads it: key and start word."""
    items = [{"key": panel_key(i), "start_word": 1} for i, _ in enumerate(panel_items(word_items))]
    return _gz(json.dumps({"items": items}, sort_keys=True).encode("utf-8"))


def sizing_words(knobs: dict) -> bytes:
    """Base's and h448's strict sizing rows: the prescribed mark dropped where the model drops it
    (``panel_dropped``), and a lenient row that must not count."""
    words = knobs["panel_word_items"]
    rows = []
    for i, item in enumerate(panel_items(words)):
        for model in ("base", "h448"):
            if item.get("prescribed") and panel_dropped(model, i, knobs):
                rows.append({"model": model, "scoring": "strict", "key": panel_key(i), "word": 1,
                             "slot_outcomes": [{"outcome": "dropped",
                                                "mark": item["prescribed"]}]})
            rows.append({"model": model, "scoring": "lenient", "key": panel_key(i), "word": 1,
                         "slot_outcomes": [{"outcome": "dropped", "mark": item.get("prescribed")}]})
    return _gz(_jsonl(rows))


def panel_dropped(model: str, i: int, knobs: dict) -> bool:
    if model == "base":
        return i % 4 == 0 if knobs["panel_dense"] else i % 40 == 0
    if model == "h448":
        return i % 6 == 0 if knobs["panel_dense"] else i % 60 == 1
    return i % 8 == 0


def panel_population(knobs: dict) -> list[str]:
    """The S1 population by the registered rule, from the synthetic inputs."""
    words = knobs["panel_word_items"]
    heard = {row["site_id"]: row["heard"] for row in panel_verdicts(words)}
    return [item["item_id"] for i, item in enumerate(panel_items(words))
            if heard[item["item_id"]] in HARAKAS
            and (panel_dropped("base", i, knobs) or panel_dropped("h448", i, knobs))]


def panel_row(model: str, i: int, item: dict, knobs: dict, hits: set) -> dict:
    sukun = model == "labels_sukun" and item["item_id"] in hits
    prescribed = item.get("prescribed")
    return {"site_id": item["item_id"], "prescribed": prescribed,
            "committed": "sukun" if sukun else (prescribed if i % 3 else None),
            "carrier_aligned": i % 10 != 9,
            "harness_heard_at_site": "sukun" if sukun else None,
            "harness_dropped": panel_dropped(model, i, knobs)}


# --- confirm.1 words -------------------------------------------------------------------------


def gating_items() -> list[dict]:
    return [item for item in fx.items(fx.CONFIRM_1) if item["gating"]]


def tau_s_word_rows(variant: str) -> list[dict]:
    """labels_sukun's strict, flag-on confirm.1 gating words decoded at a reported tau_s: the same
    (key, word) set as its grade rows, graded as there, flagged differently per variant."""
    grade_rows = fx.make_rows(fx.CONFIRM_1, "labels_sukun", "strict", "on", "checks")
    drop_every = {"tau_s=0.1": 5, "tau_s=0.9": 4}[variant]
    rows = []
    for i, row in enumerate(r for r in grade_rows if r["gating"]):
        flagged = row["flagged"] and i % drop_every != 0
        if variant == "tau_s=0.9" and row["graded"] and i % 6 == 1:
            flagged = True
        rows.append({"key": row["key"], "word": row["word"], "surah": row["cluster"],
                     "graded": row["graded"], "flagged": bool(row["graded"] and flagged)})
    return rows


# --- A8 --------------------------------------------------------------------------------------

A8_LISTS = {"letter_swap": range(0, 6), "shaddah_not_prescribed": range(6, 9),
            "mushaf_letter": range(9, 17), "shaddah_as_prescribed": range(17, 20)}
P35 = (3, 13)
BASE_ONLY = (4, 14)


def a8_site_id(i: int) -> str:
    return f"a8:{i:02d}"


def a8_list_of(i: int) -> str:
    return next(name for name, ids in A8_LISTS.items() if i in ids)


_DROPPED_WORK = {20: ("new_audit", "ship_a:h448_partner"),
                 21: ("new_audit", "new_audit:ط→ق:base_partner"),
                 22: ("p35_fixture", "p35_fixture:ط→ق"), 23: ("new_audit", "ship_a:h448_partner")}


def a8_dropped_ids(untidy) -> list[int]:
    return sorted(A8_DROPPED[name] for name in A8_DROPPED if name in untidy)


def a8_clip(i: int) -> str:
    return f"clipx{i}.wav" if i >= 20 else f"clip{i // 2}.wav"


def a8_worklist(untidy=()) -> list[dict]:
    rows = []
    for i in range(20):
        shaddah = a8_list_of(i).startswith("shaddah")
        if i in P35:
            source, stratum = "p35_fixture", "p35_fixture:ط→ق"
        elif i in BASE_ONLY:
            source, stratum = "new_audit", "new_audit:ط→ق:base_partner"
        else:
            source, stratum = "new_audit", "ship_a:h448_partner"
        rows.append({
            "site_id": a8_site_id(i), "source": source, "stratum": stratum,
            "mark": "shaddah" if shaddah else "ط↔ق",
            "prescribed": "held" if shaddah else "ط", "heard": "pending",
            "shard": i * 2, "audio_filename": a8_clip(i),
            "audio_sha256": _sha(a8_clip(i))})
    for i in a8_dropped_ids(untidy):
        source, stratum = _DROPPED_WORK[i]
        rows.append({"site_id": a8_site_id(i), "source": source, "stratum": stratum,
                     "mark": "ط↔ق", "prescribed": "ط", "heard": "pending",
                     "shard": i - 15, "audio_filename": a8_clip(i),
                     "audio_sha256": _sha(a8_clip(i))})
    return rows


def a8_verdicts(untidy=()) -> list[dict]:
    rows = []
    for i in range(20):
        name = a8_list_of(i)
        if name == "letter_swap":
            heard = "ق"
        elif name == "mushaf_letter":
            heard = "ط"
        elif name == "shaddah_not_prescribed":
            heard = "not_held"
        else:
            heard = "held"
        rows.append({"heard": heard, "note": "", "site_id": a8_site_id(i)})
    # a8:20 is unanswered (no row); the others are answered and still removed.
    if "unclear" in untidy:
        rows.append({"heard": "unclear", "note": "", "site_id": a8_site_id(21)})
    if "not_hafs" in untidy:
        rows.append({"heard": "ق", "note": "Not hafs", "site_id": a8_site_id(22)})
    if "unseen" in untidy:
        rows.append({"heard": "ق", "note": "", "site_id": a8_site_id(23)})
    if "foreign_verdicts" in untidy:
        rows += [{"heard": "ط", "note": "", "site_id": f"foreign:{k}"}
                 for k in range(UNTIDY["a8_foreign_verdicts"])]
    return rows


def a8_committed(model: str, i: int) -> str | None:
    work = a8_worklist()[i]
    verdict = a8_verdicts()[i]["heard"]
    m = INDEX[model]
    pick = (i + m) % 4
    if pick == 0 and model == "h448" and i not in P35 + BASE_ONLY:
        pick = 1  # every h448-drawn site has a committed h448 result in ship_a/sites.jsonl
    if pick == 0:
        return None
    return verdict if pick == 1 else work["prescribed"] if pick == 2 else (
        "ق" if work["mark"] != "shaddah" else "not_held")


def a8_sites_input(untidy=()) -> list[dict]:
    """``ship_a/sites.jsonl``: the kept A8 sites with an h448 result (the check sites). The
    real file has thousands more rows (every Ship A site), and a null ``h448_committed`` for
    the kept sites h448 never decoded."""
    rows = [{"site_id": a8_site_id(i), "h448_committed": a8_committed("h448", i)}
            for i in range(20) if i not in P35 + BASE_ONLY]
    if "ship_a_sites_rows" in untidy:
        rows += [{"site_id": a8_site_id(i), "h448_committed": None} for i in P35]
        rows += [{"site_id": a8_site_id(i), "h448_committed": "ط"}
                 for i in a8_dropped_ids(untidy)]
        rows += [{"site_id": f"other:{k}", "h448_committed": "ق" if k % 2 else None}
                 for k in range(UNTIDY["a8_other_sites"])]
    return rows


def staged_clips(worklist: list[dict]) -> list[dict]:
    """``staged_audio/clips.jsonl`` for the worklist's clips: one row per recording."""
    rows, seen = [], set()
    for row in worklist:
        name = row["audio_filename"]
        if name in seen:
            continue
        seen.add(name)
        index = len(rows)
        rows.append({"audio_filename": name, "audio_sha256": row["audio_sha256"],
                     "num_samples": 16000, "reciter_id": 0, "row_index": index,
                     "shard": index % 7, "surah_ayah": "1:1", "uses": ["ship_a_mining"]})
    return rows


def exposure_registry_rows(untidy) -> list[dict]:
    """The barred-use file the synthetic registry holds. Untidy runs name a8:23's clip, so the
    clip is an ``exposure.unseen_violations`` one; tidy runs name a clip nobody staged."""
    unseen = "unseen" in untidy
    name = a8_clip(23) if unseen else "elsewhere.wav"
    staged = {row["audio_filename"]: row for row in staged_clips(a8_worklist(untidy))}
    shard, row_index = ((staged[name]["shard"], staged[name]["row_index"]) if unseen
                        else (10, 1000))
    return [{"audio_filename": name, "audio_sha256": _sha(name), "end_sample": None,
             "reciter_id": 0, "row_index": row_index, "shard": shard, "start_sample": None}]


def a8_digest(ids) -> str:
    return _sha("\n".join(sorted(ids)))


def a8_signed() -> dict:
    out = {"a8.h448_check_sites": 16}
    for name, ids in A8_LISTS.items():
        out[f"a8.lists.{name}.sha256"] = a8_digest(a8_site_id(i) for i in ids)
        out[f"a8.lists.{name}.sites"] = len(ids)
    out["a8.lists.letter_swap.clips"] = len({i // 2 for i in A8_LISTS["letter_swap"]})
    out["a8.lists.shaddah_not_prescribed.clips"] = len(
        {i // 2 for i in A8_LISTS["shaddah_not_prescribed"]})
    return out


# --- plants ----------------------------------------------------------------------------------


def admitted_plant_pairs() -> list[str]:
    """The #379 pairs whose plant and decoy the owner admitted, derived from the committed files
    the way ``plant_v2.readout`` does (the 7 of the pilot's 20)."""
    from tadabur import plant_v2
    from tadabur import planted_edits_admission as admission

    directory = REPO_ROOT / PLANT_DIR
    _, judged = admission.read_admission_and_judged(
        directory / "verdicts.jsonl", directory / "blind_check.jsonl",
        directory / "plants.jsonl", "train", plant_v2.SALT)
    pairs: dict[str, list] = {}
    for item in judged:
        pairs.setdefault(item.item["pair_id"], []).append(item)
    return sorted(pair for pair, items in pairs.items()
                  if all(item.answered and item.rejection() is None for item in items))


def plant_rows(model: str) -> list[dict]:
    m = INDEX[model]
    rows = []
    for p, pair in enumerate(admitted_plant_pairs()):
        for role in ("plant", "decoy"):
            flagged = (p + m) % 3 != 0 if role == "plant" else (p + 2 * m) % 4 == 0
            rows.append({"pair_id": pair, "role": role, "graded": p != 6 or m != 3,
                         "flagged": flagged, "margin": float((p * 3 + m * 2 + (role == "plant")) % 9)})
    return rows


# --- assembling ------------------------------------------------------------------------------


class Data:
    """The site files, the frozen-input bytes and the signed-constant overrides of one run."""

    def __init__(self, knobs: dict | None = None):
        from training import verdict_readout_world as world

        self.knobs = {**KNOBS, **(knobs or {})}
        if self.knobs["untidy"] is True:
            self.knobs["untidy"] = ALL_UNTIDY
        if "word_items" in self.knobs["untidy"] and not (knobs or {}).get("panel_word_items"):
            self.knobs["panel_word_items"] = UNTIDY["panel_word_items"]
        self.world = world.World(self.knobs["world"])
        self.extra_files: dict[str, bytes] = {}  # the exposure registry (digested by the record)
        self.checkout_files: dict[str, bytes] = {}  # other committed files, before the freeze
        self.files: dict[tuple, dict] = {}
        self.inputs: dict[str, bytes] = {}
        self.signed: dict = {}
        self.record_edits: list = []
        self._build()

    def rows(self, kind: str, model: str, variant: str = "") -> list[dict]:
        return self.files[(kind, model, variant)]["rows"]

    def _file(self, kind, model, variant, rows):
        self.files[(kind, model, variant)] = {"rows": rows}

    def _build(self) -> None:
        knobs = self.knobs
        untidy = frozenset(knobs["untidy"])
        words = knobs["panel_word_items"]
        key_rows = look_key()
        sites = take_sites(UNTIDY["extension_mid_sites"] if "extension" in untidy else 0)
        recorded = recorded_sites(sites)
        correct_ids = [site["site_id"] for site in recorded if site["stratum"] == "mid_word"]
        hits_ids = set(range(0, knobs["s4_hits"] * 11, 11)) if knobs["s4_hits"] else set()
        s1_pop = panel_population(knobs)
        ceiling = (len(s1_pop) * 10) // 100
        s1_hits = set(s1_pop[:ceiling + knobs["s1_extra_hits"]])

        for model in MODELS:
            self._file("look_words", model, "",
                       [look_word_row(model, row, i) for i, row in enumerate(key_rows)]
                       + [{"key": "clean:filler:0", "word": 1, "surah": 1, "gating": True,
                           "graded": True, "flagged": True, "flagged_balanced": True,
                           "causes": [], "margin": 1.0}])
            takes = []
            for i, site in enumerate(recorded):
                for intent in ("correct", "drop"):
                    takes.append(take_row(model, site, intent, i, knobs))
            if model == "labels_sukun":
                for row in takes:
                    if row["intent"] == "correct" and row["stratum"] == "mid_word":
                        index = correct_ids.index(row["site_id"])
                        row["harness_heard_at_site"] = "sukun" if index in hits_ids else None
            self._file("takes", model, "", takes)
            self._file("panel", model, "",
                       [panel_row(model, i, item, knobs, s1_hits)
                        for i, item in enumerate(panel_items(words))])
            self._file("ship_a", model, "", [
                {"site_id": a8_site_id(i), "committed": a8_committed(model, i),
                 "carrier_aligned": True, "clip_sha256": _sha(f"clip{i // 2}.wav")}
                for i in range(20)])
            self._file("plants", model, "", plant_rows(model))
            if model in FLAG_TASHKEEL_MODELS:
                self._file("flag_tashkeel", model, "", [])
        for variant, extra in zip(VARIANTS, (2, 4)):
            takes = [dict(row) for row in self.rows("takes", "labels_sukun")]
            for row in takes:
                if row["intent"] == "correct" and row["stratum"] == "mid_word":
                    index = correct_ids.index(row["site_id"])
                    row["harness_heard_at_site"] = "sukun" if index < extra else None
            self._file("takes", "labels_sukun", variant, takes)
            panel_hits = set(s1_pop[:extra])
            self._file("panel", "labels_sukun", variant,
                       [panel_row("labels_sukun", i, item, knobs, panel_hits)
                        for i, item in enumerate(panel_items(words))])
            self._file("tau_s_words", "labels_sukun", variant, tau_s_word_rows(variant))

        worklist = a8_worklist(untidy)
        verdicts = _jsonl(a8_verdicts(untidy))
        directory = REPO_ROOT / PLANT_DIR
        self.inputs = {
            "look_mistake_key": _jsonl(key_rows),
            "look_mistake_verdicts": _jsonl(look_verdicts()),
            "deliberate_sites": _jsonl(sites),
            "deliberate_take_log": _jsonl(take_log(sites)),
            "deliberate_take_references": _jsonl(take_references(sites)),
            "truth_panel_draw": json.dumps(panel_draw(words), sort_keys=True).encode("utf-8"),
            "truth_panel_verdicts": _jsonl(panel_verdicts(words)),
            "ship_a_worklist": _jsonl(worklist),
            "listening_verdicts": verdicts,
            "exclusion_verdicts": verdicts,
            "ship_a_sites": _jsonl(a8_sites_input(untidy)),
            "ship_a_waqf_guard": b"",
            "ship_a_onset_guard": b"",
            "staged_audio_clips": _jsonl(staged_clips(worklist)),
            # R1.2/R1.11: the real committed stub and #379 files, so the real binding checks hold.
            "truth_panel_worklist": _jsonl(panel_worklist(words)),
            "dial_manifest_base_look": dial_base_manifest(words),
            # h448's look manifest: nothing reads its items, but the readout must hash its bytes.
            "dial_manifest_h448_look": dial_base_manifest(words),
            "substitution_sizing_words": sizing_words(knobs),
            "plant_pairs": (directory / "plants.jsonl").read_bytes(),
            "x2_text_prior_references": (
                REPO_ROOT / REAL_PATHS["x2_text_prior_references"]).read_bytes(),
            "label_set_seen_ayat": json.dumps({
                "label_set_manifest_sha256": fx.record()["inputs"]["label_set_manifest"]["sha256"],
                "ayat": self.world_seen()}, sort_keys=True).encode("utf-8"),
            "quran_db": b"synthetic quran.db: the readout's providers are patched\n",
        }
        # The frozen baseline take manifests: gzipped JSON whose items name each kept take's wav.
        self.take_items = take_manifest_items(sites)
        for model in ("base", "h448"):
            self.inputs[f"deliberate_decodes_{model}"] = _gz(
                json.dumps({"items": self.take_items}, sort_keys=True).encode("utf-8"))
        self.checkout_files = {f"{PLANT_DIR}/{name}": (directory / name).read_bytes()
                               for name in PLANT_FILES}
        self.extra_files = {REGISTRY_FILE: _jsonl(exposure_registry_rows(untidy))}
        signed_inputs = ("look_mistake_key", "truth_panel_verdicts", "deliberate_sites",
                         "ship_a_worklist", "listening_verdicts")
        self.signed = {f"inputs.{name}.sha256": _sha(self.inputs[name]) for name in signed_inputs}
        self.signed.update(a8_signed())
        self.s1_population = len(s1_pop)

    def world_seen(self) -> list[str]:
        from training import verdict_readout_world as world

        return world.seen_ayat(self.knobs["world"].get("seen_positions", world.SEEN_POSITIONS))


@contextlib.contextmanager
def signed(overrides: dict):
    """Swap the owner-signed constants named by dotted path for the synthetic values."""
    patched = tuple((dotted, overrides.get(dotted, value), source)
                    for dotted, value, source in freeze_record.SIGNED_CONSTANTS)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(freeze_record, "SIGNED_CONSTANTS", patched)
        yield


def record(data: Data, *, rec_edit=None) -> dict:
    rec = fx.record()
    for name, payload in data.inputs.items():
        rec["inputs"][name] = {"path": REAL_PATHS.get(name, f"data/{name}.json"),
                               "sha256": _sha(payload)}
    rec["inputs"]["exposure_registry"] = {
        "path": "tools/tadabur/exposure",
        "sha256": _sha("".join(_sha(payload) for payload in data.extra_files.values())),
        "files": [{"path": path, "sha256": _sha(payload)}
                  for path, payload in data.extra_files.items()]}
    rec["a8"] = {"lists": {name: {"sha256": data.signed[f"a8.lists.{name}.sha256"],
                                  "sites": len(ids),
                                  "clips": len({i // 2 for i in ids})}
                           for name, ids in A8_LISTS.items()},
                 "h448_check_sites": 16}
    rec["x1"] = {**rec["x1"], "k": 3}
    population = data.s1_population
    rec["s1"] = {"population_n": population, "ceiling_items": population // 10,
                 "demoted": population < 20, "engine": "harness"}
    if rec_edit is not None:
        rec_edit(rec)
    return ff.reprice(rec)


def header(rec: dict, record_sha256: str) -> dict:
    from training import verdict_sites

    identities = fx.header(rec, record_sha256)["models"]
    return {"schema": verdict_sites.SCHEMA, "freeze_record_sha256": record_sha256,
            "models": {model: {"identity": identities[model]["identity"]} for model in MODELS}}


def fingerprint(rec: dict, kind: str, model: str, variant: str) -> dict:
    if kind == "ship_a":
        return dict(SHIP_A_ENGINE)
    if kind in DECODE_OF:
        base = dict(rec["decode"][DECODE_OF[kind]])
    else:
        base = {"mode": "pool_stream", "b": 0, "dtype": "fp32"}
    if model == "labels_sukun" and kind in DECODE_OF:
        tau_s = float(variant.split("=")[1]) if variant else rec["tau_s"]["value"]
        base.update(tau_s=tau_s, reported_tau_s=list(rec["tau_s"]["reported"]))
    return base


# --- the decode manifests every site file names ------------------------------------------------


def manifest_path(rec: dict, kind: str, model: str) -> str:
    """Where the one decode manifest of (kind's decode set, model) is committed."""
    frozen = MANIFEST_INPUTS.get((kind, model))
    if frozen is not None:
        return rec["inputs"][frozen]["path"]
    return f"{MANIFEST_DIR}/{model}.{MANIFEST_SET[kind]}.json"


class Manifests:
    """Every generated decode manifest of a run: bytes by repo-relative path, the confirm.1 ones
    as dicts too (``confirm_1[model]``), the frame list and which commit each sits in."""

    def __init__(self, data: Data, rec: dict, head: dict, *, manifest_edit=None, frame_edit=None,
                 ship_a_edit=None, take_margins_edit=None, producer_edit=None):
        from training import verdict_readout_world as world

        self.sealed: dict[str, bytes] = {}  # path -> the bytes the header and site files name
        self.confirm_1: dict[str, dict] = {}
        self.ship_a: dict[str, dict] = {}
        self.take_margins: dict[str, dict] = {}
        self.bytes: dict[str, bytes] = {}
        for model in MODELS:
            identity = head["models"][model]["identity"]
            self.confirm_1[model] = data.world.manifest(
                model, identity, fingerprint(rec, "flag_tashkeel", model, ""))
            # what ``confirm_decode`` writes beside the producer: the freeze's two pins
            self.confirm_1[model]["pins"] = {
                "muraja_commit": rec["pins"]["muraja_commit"],
                "harness_binary_sha256": rec["pins"]["harness_binary_sha256"]}
            self.ship_a[model] = {"producer": ship_a_producer(model, identity)}
            margin_of = {(row["site_id"], row["intent"]): row["margin"]
                         for row in data.rows("takes", model)}
            self.take_margins[model] = {
                "wav_sha256": [item["wav_sha256"] for item in data.take_items],
                "margins": [margin_of[(item["site_id"], item["intent"])]
                            for item in data.take_items]}
        self.frame = world.frame_list()
        for edit, manifests in ((manifest_edit, self.confirm_1), (ship_a_edit, self.ship_a),
                                (take_margins_edit, self.take_margins)):
            if edit is not None:
                edit(manifests)
        if frame_edit is not None:
            frame_edit(self.frame)
        for model in MODELS:
            self.bytes[confirm_1_path(model)] = world.manifest_bytes(self.confirm_1[model])
            self.bytes[take_margins_path(model)] = world.manifest_bytes(self.take_margins[model])
        self.bytes[FRAME_LIST] = _jsonl(self.frame)
        for kind, model, variant in data.files:
            if variant:
                continue
            path = manifest_path(rec, kind, model)
            if kind in ("tau_s_words", "flag_tashkeel"):
                continue
            if (kind, model) in MANIFEST_INPUTS or path in self.bytes:
                continue
            producer = world.producer_block(model, head["models"][model]["identity"],
                                            fingerprint(rec, kind, model, ""))
            manifest = {"producer": producer}
            if kind == "takes":
                manifest["items"] = data.take_items
            if kind == "ship_a":
                manifest = self.ship_a[model]
            if producer_edit is not None:
                producer_edit(kind, model, manifest)
            self.bytes[path] = world.manifest_bytes(manifest)

    def sha(self, path: str) -> str:
        return _sha(self.sealed.get(path, self.bytes[path]))

    def reference(self, rec: dict, kind: str, model: str) -> dict:
        if kind in ("tau_s_words", "flag_tashkeel"):
            path = confirm_1_path(model)
        else:
            path = manifest_path(rec, kind, model)
        frozen = MANIFEST_INPUTS.get((kind, model))
        sha = rec["inputs"][frozen]["sha256"] if frozen else self.sha(path)
        return {"path": path, "sha256": sha}


def arm_provenance_path(model: str) -> str:
    """Where an arm's confirm.1 decode provenance sits: beside its manifest, named ``provenance.``
    plus the manifest's name (so the lineage guard's ``provenance*.json`` scan covers it)."""
    return f"{MANIFEST_DIR}/provenance.{model}.confirm_1.json"


def basename_provenance_path(model: str) -> str:
    """The sidecar a reader would look for if it derived the name from the manifest's BASENAME
    rather than from the arm: ``provenance.`` plus the basename minus ``.json.gz`` / ``.json``."""
    manifest = confirm_1_path(model)
    directory, _, name = manifest.rpartition("/")
    for suffix in (".json.gz", ".json"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    return f"{directory}/provenance.{name}.json"


def arm_provenance(manifests: "Manifests") -> dict:
    """Each arm's provenance as the arm launcher writes it: a ``lineage`` manifest whose
    ``data_slices`` hold the ``confirm_1_frame`` digests (list, base's and h448's manifests)."""
    frame = {"list_sha256": manifests.sha(FRAME_LIST),
             "base_manifest_sha256": manifests.sha(confirm_1_path("base")),
             "h448_manifest_sha256": manifests.sha(confirm_1_path("h448"))}
    return {arm: {"kind": "eval", "source": "tlog", "parents": [], "label_files": [],
                  "data_slices": [{"role": "fresh.confirm.1"},
                                  {"confirm_1_frame": dict(frame)}]}
            for arm in ARMS}


def ship_a_producer(model: str, identity: dict) -> dict:
    """The producer block of a Ship A decode manifest: the engine's fingerprint and the values
    the readout binds from the manifest (architect r30 §4), never from the site file. A hub
    model (base) has a revision, not a checkpoint digest, to name."""
    producer = {"identity": identity, "fingerprint": dict(SHIP_A_ENGINE), **SHIP_A_PRODUCER,
                "sukun_stripped": model == "labels_sukun"}
    if "sha256" in identity:
        producer["checkpoint_sha256"] = identity["sha256"]
    return producer


def confirm_1_path(model: str) -> str:
    return f"{MANIFEST_DIR}/{model}.confirm_1.json"


def site_files(data: Data, rec: dict, manifests: "Manifests") -> dict:
    from training import verdict_sites

    files = {}
    for (kind, model, variant), entry in data.files.items():
        margins = take_margins_path(model)
        extra = ({"path": margins, "sha256": manifests.sha(margins)},) if kind == "takes" else ()
        files[verdict_sites.SiteKey(kind, model, variant)] = verdict_sites.SiteFile(
            [dict(row) for row in entry["rows"]], manifests.reference(rec, kind, model),
            fingerprint(rec, kind, model, variant), *extra)
    return files


def full_header(rec: dict, sha: str, manifests: "Manifests") -> dict:
    """The site header: identities, the four confirm.1 manifests and the committed frame list."""
    head = header(rec, sha)
    head["confirm_1_manifests"] = {
        model: {"path": confirm_1_path(model), "sha256": manifests.sha(confirm_1_path(model))}
        for model in MODELS}
    head["frame_list"] = {"path": FRAME_LIST, "sha256": manifests.sha(FRAME_LIST)}
    return head


def respelled(path: str, payload: bytes) -> bytes:
    """The same content in other bytes: a JSON file indented, the frame list's rows compact."""
    if path == FRAME_LIST:
        rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
        return "".join(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                  separators=(",", ":")) + "\n" for row in rows).encode("utf-8")
    return (json.dumps(json.loads(payload), sort_keys=True, ensure_ascii=False, indent=1)
            + "\n").encode("utf-8")


def _commit(root: Path, files: dict[str, bytes], message: str) -> None:
    for path, payload in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    fx._git(root, "add", "-A")
    fx._git(root, "commit", "-qm", message)


def _merge_added(root: Path, path: str, canonical: bytes, other: bytes) -> None:
    """Add ``path`` independently on two branches from HEAD, merging to ``canonical``."""
    fx._git(root, "checkout", "-qb", "merge-other")
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(other)
    fx._git(root, "add", "-A")
    fx._git(root, "commit", "-qm", f"add {path} on another branch")
    fx._git(root, "checkout", "-q", "-")
    target.write_bytes(canonical)
    fx._git(root, "add", "-A")
    fx._git(root, "commit", "-qm", f"add {path}")
    fx._git(root, "merge", "--no-ff", "--no-commit", "-X", "ours", "merge-other")
    fx._git(root, "commit", "-qm", f"merge {path}")
    fx._git(root, "branch", "-q", "-D", "merge-other")


def readout(tmp_path, *, knobs=None, rec_edit=None, grade_edit=None, files_edit=None,
            header_edit=None, input_edit=None, signed_edit=None, sites: bool = True,
            manifest_edit=None, frame_edit=None, order: str = "base_first", tamper=(),
            remove=(), keep_installed: bool = False, ship_a_edit=None, take_margins_edit=None,
            producer_edit=None, untracked=(), resealed=(), replaced=(), checkout_edit=None,
            grade_header_edit=None, readded=(), merge_adds=(), provenance_edit=None,
            provenance_aliases: bool = False, **checkout_options):
    """Commit a freeze whose inputs are the synthetic ones, write the PR 2 grade run and the
    site files beside it, and read it out. ``files_edit(files)``, ``header_edit(header)``,
    ``input_edit(inputs)`` and ``signed_edit(signed)`` mutate the data before it is written;
    ``manifest_edit(confirm_1_manifests)`` and ``frame_edit(frame_list)`` change the confirm.1
    decode manifests and the committed frame list before they are hashed and committed;
    ``ship_a_edit(manifests)`` and ``take_margins_edit(artifacts)`` do the same for the Ship A
    decode manifests and the take-margins artifacts (dicts by model);
    ``producer_edit(kind, model, manifest)`` edits each generated non-confirm.1 manifest (the
    arms' look, panel and takes manifests, all four plants manifests) before it is hashed.

    ``order`` is where the confirm.1 manifests sit in the history: ``base_first`` (base's and
    h448's in the first commit, the arms' after the freeze), ``arms_first`` (the baselines' after
    the arms'), ``same_commit``, ``h448_late`` (h448's committed with the arms') or ``frame_late``
    (the frame list committed with the arms').
    ``tamper`` / ``remove`` append a byte to / delete the named committed files afterwards.
    For a generated file (a manifest, the frame list, a take-margins artifact) named in
    ``untracked`` the run names its digest but the file is never committed; in ``resealed`` the
    working tree holds a respelled copy (the same content, other bytes), uncommitted, and the
    header and site files name THAT copy's digest; in ``replaced`` the respelled copy is committed
    after the arms' manifests; in ``readded`` the committed file is deleted and the respelled
    copy added back at the same path in a later commit (two additions of one path), and the header
    and site files name that copy's digest; in ``merge_adds`` the path is added independently on
    two branches from the same baseline, the merge keeping the header's bytes (two reachable
    additions hidden from Git's default history simplification). ``checkout_edit(files)`` edits
    the other committed files (path -> bytes, e.g. the #379 plant directory) and
    ``grade_header_edit(header)`` the PR 2 grade header (its ``ungradable`` declarations).
    ``provenance_edit(provenances)`` edits the arms' confirm.1 decode provenance (dicts by arm;
    set one to ``None`` to leave its file out) before it is committed with the arm's manifest;
    ``provenance_aliases`` also commits each arm's provenance under the name
    ``basename_provenance_path`` gives (a no-op while the manifests carry their canonical
    names); ``checkout_options`` go to ``fx.checkout`` (the amendments, the arm logs)."""
    from training import verdict_readout, verdict_sites
    from training import verdict_readout_world as world

    data = Data(knobs)
    if input_edit is not None:
        input_edit(data.inputs)
        for name in data.inputs:
            if f"inputs.{name}.sha256" in data.signed:
                data.signed[f"inputs.{name}.sha256"] = _sha(data.inputs[name])
        data.inputs["exclusion_verdicts"] = data.inputs["listening_verdicts"]
    if signed_edit is not None:
        signed_edit(data.signed)
    rec = record(data, rec_edit=rec_edit)
    sha = hashlib.sha256(fx.record_text(rec).encode("utf-8")).hexdigest()
    head = header(rec, sha)
    manifests = Manifests(data, rec, head, manifest_edit=manifest_edit, frame_edit=frame_edit,
                          ship_a_edit=ship_a_edit, take_margins_edit=take_margins_edit,
                          producer_edit=producer_edit)
    if checkout_edit is not None:
        checkout_edit(data.checkout_files)
    arms = {confirm_1_path(arm) for arm in ARMS}
    baselines = {confirm_1_path("base"), confirm_1_path("h448")}
    # what the modes below would seal: known now, so the arms' provenance digests follow it
    for path in (*resealed, *replaced, *readded):
        manifests.sealed[path] = respelled(path, manifests.bytes[path])
    provenances = arm_provenance(manifests)
    if provenance_edit is not None:
        provenance_edit(provenances)
    for arm, provenance in provenances.items():
        if provenance is not None:
            manifests.bytes[arm_provenance_path(arm)] = _jsonl([provenance]).rstrip(b"\n") + b"\n"
    if provenance_aliases:
        for arm in ARMS:
            if arm_provenance_path(arm) in manifests.bytes:
                manifests.bytes.setdefault(
                    basename_provenance_path(arm), manifests.bytes[arm_provenance_path(arm)])
    arm_provenances = {arm_provenance_path(arm) for arm in ARMS} | (
        {basename_provenance_path(arm) for arm in ARMS} if provenance_aliases else set())
    late_paths = {"base_first": arms, "arms_first": baselines, "same_commit": set(),
                  "h448_late": arms | {confirm_1_path("h448")},
                  "frame_late": arms | {FRAME_LIST}}[order]
    late_paths = late_paths | (arm_provenances if confirm_1_path("control") in late_paths
                               else set())
    early = {**data.checkout_files, **{p: b for p, b in manifests.bytes.items()
                                       if p not in late_paths and p not in untracked}}
    late = {p: b for p, b in manifests.bytes.items()
            if p in late_paths and p not in untracked}
    inputs = {**fx.default_inputs(), **data.inputs}
    for path, payload in {**data.extra_files, **early}.items():  # before the first commit
        target = tmp_path / "checkout" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    with signed(data.signed), fx.checkout(tmp_path, rec=rec, inputs=inputs,
                                          **checkout_options) as (root, sha), \
            pytest.MonkeyPatch.context() as patch:
        world.install(patch, whole=data.world.knobs["whole_ayah"])
        merge_adds = tuple(merge_adds)
        if any(path not in late for path in merge_adds):
            raise ValueError("merge_adds must name late committed files")
        normal_late = {p: b for p, b in late.items() if p not in merge_adds}
        if normal_late:
            _commit(root, normal_late, "confirm.1 decodes")
        for path in merge_adds:
            other = respelled(path, late[path])
            if other == late[path]:
                other = late[path] + b"\n"
            _merge_added(root, path, late[path], other)
        for path in untracked:
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_bytes(manifests.bytes[path])
        for path in replaced:
            manifests.sealed[path] = respelled(path, manifests.bytes[path])
        if replaced:
            _commit(root, {path: manifests.sealed[path] for path in replaced}, "replacement")
        for path in readded:
            manifests.sealed[path] = respelled(path, manifests.bytes[path])
            (root / path).unlink()
            fx._git(root, "add", "-A")
            fx._git(root, "commit", "-qm", "delete")
            _commit(root, {path: manifests.sealed[path]}, "re-add")
        for path in resealed:
            manifests.sealed[path] = respelled(path, manifests.bytes[path])
            (root / path).write_bytes(manifests.sealed[path])
        for path in tamper:
            with (root / path).open("ab") as handle:
                handle.write(b"\n")
        for path in remove:
            (root / path).unlink()
        run_dir = fx.write(tmp_path / "run", rec, sha, edit=grade_edit,
                           header_edit=grade_header_edit)
        if sites:
            files = site_files(data, rec, manifests)
            head = full_header(rec, sha, manifests)
            if files_edit is not None:
                files_edit(files)
            if header_edit is not None:
                header_edit(head)
            verdict_sites.write_sites(run_dir, header=head, files=files)
        return verdict_readout.run(run_dir)


def written(tmp_path, *, knobs=None, files_edit=None, header_edit=None):
    """Write the site files alone (no checkout, no grade run) and return
    ``(run_dir, record, record_sha256, data)``, for the format's own tests."""
    from training import verdict_sites

    data = Data(knobs)
    rec = record(data)
    sha = hashlib.sha256(fx.record_text(rec).encode("utf-8")).hexdigest()
    manifests = Manifests(data, rec, header(rec, sha))
    files = site_files(data, rec, manifests)
    head = full_header(rec, sha, manifests)
    if files_edit is not None:
        files_edit(files)
    if header_edit is not None:
        header_edit(head)
    run_dir = tmp_path / "run"
    verdict_sites.write_sites(run_dir, header=head, files=files)
    return run_dir, rec, sha, data
