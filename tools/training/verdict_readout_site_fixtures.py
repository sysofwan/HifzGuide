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

import pytest

from training import freeze_fixtures as ff
from training import freeze_record
from training import verdict_readout_fixtures as fx

MODELS = fx.MODELS
ARMS = fx.ARMS
DIAL_MODELS = ("h448", "control", "labels_sukun")
TAUS = fx.TAUS
INDEX = {model: i for i, model in enumerate(MODELS)}
KINDS = ("look_words", "takes", "panel", "sukun_slots", "x2", "ship_a", "plants")
#: Kinds that also exist as labels_sukun's reported tau_s variant files.
VARIANT_KINDS = ("takes", "panel", "sukun_slots", "tau_s_words")
#: ``tau_s_words`` exists only as labels_sukun's reported-tau_s variant files.
VARIANT_ONLY_KINDS = ("tau_s_words",)
ALL_KINDS = KINDS + VARIANT_ONLY_KINDS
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
    "sukun_slots": ("key", "surah", "ayah", "word", "case", "base_graded", "base_aligned",
                    "base_heard", "committed", "carrier_aligned", "seen", "s3_slot"),
    "x2": ("key", "word", "surah", "skeleton", "reached", "correct", "context_prior_correct",
           "priors_sha256"),
    "ship_a": ("site_id", "committed", "carrier_aligned", "clip_sha256"),
    "plants": ("pair_id", "role", "graded", "flagged", "margin"),
    "tau_s_words": ("key", "word", "surah", "graded", "flagged"),
}
#: The record's decode fingerprint each kind is bound to; ``ship_a`` and ``plants`` use their own.
DECODE_OF = {"look_words": "fresh_look", "panel": "fresh_look", "sukun_slots": "fresh_look",
             "x2": "fresh_look", "takes": "deliberate_takes",
             "tau_s_words": "fresh_look"}
#: Frozen inputs whose SHA-256 base and h448 site files must name as their decode manifest.
MANIFEST_INPUTS = {
    ("takes", "base"): "deliberate_decodes_base", ("takes", "h448"): "deliberate_decodes_h448",
    ("look_words", "base"): "dial_manifest_base_look",
    ("look_words", "h448"): "dial_manifest_h448_look",
}
PRIORS_SHA256 = "5" * 64
#: Where the real freeze record keeps the inputs the A8 and #341 populations are derived from;
#: the synthetic checkout uses the same layout, so a reader may go by record name or by path.
REAL_PATHS = {
    "deliberate_sites": "tools/tadabur/deliberate_takes/sites.jsonl",
    "deliberate_take_log": "tools/tadabur/deliberate_takes/takes.jsonl",
    "ship_a_worklist": "tools/tadabur/ship_a/worklist.jsonl",
    "ship_a_sites": "tools/tadabur/ship_a/sites.jsonl",
    "ship_a_waqf_guard": "tools/tadabur/ship_a/waqf_guard.jsonl",
    "ship_a_onset_guard": "tools/tadabur/ship_a/onset_guard.jsonl",
    "listening_verdicts": "tools/tadabur/listening_session/verdicts.jsonl",
    "exclusion_verdicts": "tools/tadabur/listening_session/verdicts.jsonl",
    "staged_audio_clips": "tools/tadabur/staged_audio/clips.jsonl",
}
#: The one exposure-registry file the synthetic registry holds: a barred use (unseen violations).
REGISTRY_FILE = "tools/tadabur/exposure/decode_evalset.dev.jsonl"
S3_CASES = ("mid_word", "wasl_final", "sakt")
CASES = ("mid_word", "wasl_final", "sakt", "waqf_final", "geminate")

#: A word is right when ``(i * 5 + word) % 7`` exceeds the model's threshold: a lower threshold is
#: a more accurate model. Here base is more accurate than h448, so control (as accurate as base)
#: passes against base and would fail against h448; labels_sukun fails against both.
X2_THRESHOLD = {"base": 1, "h448": 2, "control": 1, "labels_sukun": 0}
#: The mirror: h448 is more accurate than base, so control passes against h448 and fails against
#: base, and h448 itself is over the +1.0 ceiling against base.
X2_H448_ABOVE_BASE = {"base": 3, "h448": 1, "control": 2, "labels_sukun": 0}


KNOBS = {
    "s4_hits": 5,           # correct takes where labels_sukun's harness heard a sukun (<= 9)
    "s1_extra_hits": 0,     # S1 hits above the ceiling (0 = exactly at the ceiling)
    "panel_dense": True,    # enough dropped panel slots for a population of 20 or more
    "seen_every": 10,       # labels_sukun commits sukun on seen slots when n % seen_every == 0
    "unaligned_every": 17,  # drop takes whose carrier is unaligned
    "x2_thresholds": X2_THRESHOLD,  # per-model X2 accuracy; see X2_THRESHOLD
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
              "question": "tashkeel", "kind": "site"} for i in range(N_PANEL)]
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


# --- confirm.1 slots and X2 ------------------------------------------------------------------


def gating_items() -> list[dict]:
    return [item for item in fx.items(fx.CONFIRM_1) if item["gating"]]


def slot_rows(model: str, knobs: dict, *, seen_every=None, unseen_every=4) -> list[dict]:
    seen_every = knobs["seen_every"] if seen_every is None else seen_every
    rows, n = [], 0
    for item in gating_items():
        for j in range(4):
            case = CASES[n % 5]
            base_aligned = n % 10 != 9
            base_graded = n % 17 != 0
            seen = item["ayah"] % 2 == 1
            base_heard = "fatha" if n % 3 == 0 and case != "geminate" else None
            aligned = n % 8 != 7
            if case == "geminate":
                committed = ("held" if n % 2 else "not_held") if model == "labels_sukun" else (
                    "held" if n % 3 else None)
            elif model == "labels_sukun":
                rule = (n % seen_every == 0) if seen else (n % unseen_every == 0)
                committed = "sukun" if aligned and rule else (None if n % 5 else "fatha")
            else:
                committed = "fatha" if n % 6 == 0 else None
            rows.append({
                "key": item["key"], "surah": item["cluster"], "ayah": item["ayah"],
                "word": j + 1, "case": case, "base_graded": base_graded,
                "base_aligned": base_aligned, "base_heard": base_heard,
                "committed": committed, "carrier_aligned": aligned, "seen": seen,
                "s3_slot": case in S3_CASES and base_graded and base_aligned})
            n += 1
    return rows


def x2_rows(model: str, thresholds: dict) -> list[dict]:
    m = INDEX[model]
    rows = []
    for i, item in enumerate(gating_items()):
        for word in (1, 2, 3):
            if (i + word) % 2:
                continue
            reached = (i * 3 + word + m) % 11 != 0
            good = (i * 5 + word) % 7 > thresholds[model]
            rows.append({"key": item["key"], "word": word, "surah": item["cluster"],
                         "skeleton": f"sk{(i + word) % 7}", "reached": reached,
                         "correct": bool(reached and good),
                         "context_prior_correct": (i + 2 * word) % 3 != 0,
                         "priors_sha256": PRIORS_SHA256})
    return rows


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


def plant_rows(model: str) -> list[dict]:
    m = INDEX[model]
    rows = []
    for p in range(7):
        for role in ("plant", "decoy"):
            flagged = (p + m) % 3 != 0 if role == "plant" else (p + 2 * m) % 4 == 0
            rows.append({"pair_id": f"plant{p}", "role": role, "graded": p != 6 or m != 3,
                         "flagged": flagged, "margin": float((p * 3 + m * 2 + (role == "plant")) % 9)})
    return rows


# --- assembling ------------------------------------------------------------------------------


class Data:
    """The site files, the frozen-input bytes and the signed-constant overrides of one run."""

    def __init__(self, knobs: dict | None = None):
        self.knobs = {**KNOBS, **(knobs or {})}
        if self.knobs["untidy"] is True:
            self.knobs["untidy"] = ALL_UNTIDY
        if "word_items" in self.knobs["untidy"] and not (knobs or {}).get("panel_word_items"):
            self.knobs["panel_word_items"] = UNTIDY["panel_word_items"]
        self.extra_files: dict[str, bytes] = {}
        self.files: dict[tuple, dict] = {}
        self.inputs: dict[str, bytes] = {}
        self.signed: dict = {}
        self.record_edits: list = []
        self._build()

    def rows(self, kind: str, model: str, variant: str = "") -> list[dict]:
        return self.files[(kind, model, variant)]["rows"]

    def _file(self, kind, model, variant, rows):
        manifest = _sha(f"manifest:{kind}:{model}:{variant}")
        self.files[(kind, model, variant)] = {"rows": rows, "decode_manifest_sha256": manifest}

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
            self._file("sukun_slots", model, "", slot_rows(model, knobs))
            self._file("x2", model, "", x2_rows(model, knobs["x2_thresholds"]))
            self._file("ship_a", model, "", [
                {"site_id": a8_site_id(i), "committed": a8_committed(model, i),
                 "carrier_aligned": True, "clip_sha256": _sha(f"clip{i // 2}.wav")}
                for i in range(20)])
            self._file("plants", model, "", plant_rows(model))
        for variant, extra in zip(VARIANTS, (2, 4)):
            v_knobs = {**knobs, "seen_every": 2 if extra == 2 else 8}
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
            self._file("sukun_slots", "labels_sukun", variant,
                       slot_rows("labels_sukun", v_knobs))
            self._file("tau_s_words", "labels_sukun", variant, tau_s_word_rows(variant))

        worklist = a8_worklist(untidy)
        verdicts = _jsonl(a8_verdicts(untidy))
        self.inputs = {
            "look_mistake_key": _jsonl(key_rows),
            "look_mistake_verdicts": _jsonl(look_verdicts()),
            "deliberate_sites": _jsonl(sites),
            "deliberate_take_log": _jsonl(take_log(sites)),
            "truth_panel_draw": json.dumps(panel_draw(words), sort_keys=True).encode("utf-8"),
            "truth_panel_verdicts": _jsonl(panel_verdicts(words)),
            "ship_a_worklist": _jsonl(worklist),
            "listening_verdicts": verdicts,
            "exclusion_verdicts": verdicts,
            "ship_a_sites": _jsonl(a8_sites_input(untidy)),
            "ship_a_waqf_guard": b"",
            "ship_a_onset_guard": b"",
            "staged_audio_clips": _jsonl(staged_clips(worklist)),
        }
        self.extra_files = {REGISTRY_FILE: _jsonl(exposure_registry_rows(untidy))}
        signed_inputs = ("look_mistake_key", "truth_panel_verdicts", "deliberate_sites",
                         "ship_a_worklist", "listening_verdicts")
        self.signed = {f"inputs.{name}.sha256": _sha(self.inputs[name]) for name in signed_inputs}
        self.signed.update(a8_signed())
        self.s1_population = len(s1_pop)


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
    if kind in DECODE_OF:
        base = dict(rec["decode"][DECODE_OF[kind]])
    else:
        base = {"mode": "pool_stream", "b": 0, "dtype": "fp32"}
    if model == "labels_sukun" and kind in DECODE_OF:
        tau_s = float(variant.split("=")[1]) if variant else rec["tau_s"]["value"]
        base.update(tau_s=tau_s, reported_tau_s=list(rec["tau_s"]["reported"]))
    return base


def site_files(data: Data, rec: dict) -> dict:
    from training import verdict_sites

    files = {}
    for (kind, model, variant), entry in data.files.items():
        manifest = entry["decode_manifest_sha256"]
        name = MANIFEST_INPUTS.get((kind, model))
        if name is not None:
            manifest = rec["inputs"][name]["sha256"]
        files[verdict_sites.SiteKey(kind, model, variant)] = verdict_sites.SiteFile(
            [dict(row) for row in entry["rows"]], manifest,
            fingerprint(rec, kind, model, variant))
    return files


def readout(tmp_path, *, knobs=None, rec_edit=None, grade_edit=None, files_edit=None,
            header_edit=None, input_edit=None, signed_edit=None, sites: bool = True):
    """Commit a freeze whose inputs are the synthetic ones, write the PR 2 grade run and the
    site files beside it, and read it out. ``files_edit(files)``, ``header_edit(header)``,
    ``input_edit(inputs)`` and ``signed_edit(signed)`` mutate the data before it is written."""
    from training import verdict_readout, verdict_sites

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
    inputs = {**fx.default_inputs(), **data.inputs}
    for path, payload in data.extra_files.items():  # the exposure registry, before the commit
        target = tmp_path / "checkout" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    with signed(data.signed), fx.checkout(tmp_path, rec=rec, inputs=inputs) as (root, sha):
        run_dir = fx.write(tmp_path / "run", rec, sha, edit=grade_edit)
        if sites:
            files = site_files(data, rec)
            head = header(rec, sha)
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
    files = site_files(data, rec)
    head = header(rec, sha)
    if files_edit is not None:
        files_edit(files)
    if header_edit is not None:
        header_edit(head)
    run_dir = tmp_path / "run"
    verdict_sites.write_sites(run_dir, header=head, files=files)
    return run_dir, rec, sha, data
