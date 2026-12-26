"""The pure section calculators of the clean-tlog freeze record (#409, round 1).

Each function computes one section of ``clean-tlog-freeze/1`` from plain rows or dicts, cites
the owner-signed text it follows (``docs/clean-tlog-preregistration.md`` §5-§7 and
``docs/clean-tlog-preregistration-amendment-1.md`` A3-A8), and reuses the implementation that
already owns the computation where one exists:

* G1: :func:`tadabur.look_mistake_power.power_check`'s report, as amendment A3 requires;
* G8/G9 and H4/H5: read from ``docs/substitution-sizing.json`` (prereg §5.2, §6), never
  recomputed;
* G2/S4, X1, the flag-cause split, S1, the statistics block, the power table, the H1 and G6
  bootstraps, the A5 preconditions, the pinned documents and the generator section;
* G3 and the S3 projection (round 2, owner approval 2026-12-24): the own-set gap, the
  both-graded paired surah bootstrap SE, the 100-400 window floor scaling, the labelled
  sukun-site count and the seen-ayat list reader;
* pins: :func:`collect_pins`, hashing the harness binary and database the generator opens.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from bisect import bisect_right
from dataclasses import replace
from datetime import date
from pathlib import Path
from statistics import NormalDist

import numpy as np

from tadabur import deliberate_takes
from tadabur.look_mistake_power import SEED as VERDICT_SEED
from tadabur.look_mistake_power import _seed_int as _verdict_seed_int
from tadabur.substitution_sizing import HARAKAS as HARAKA_MARKS
from tadabur.substitution_sizing import MARGIN_FACTOR as SIZING_MARGIN_FACTOR
from tadabur.substitution_sizing import MIN_DISCORDANT as SIZING_MIN_DISCORDANT
from tadabur.substitution_sizing import REPLICATES as SIZING_REPLICATES
from tadabur.substitution_sizing import SEED as SIZING_SEED
from tadabur.tlog_index import require_committed, sha256_file
from tadabur.truth_sites import HARAKA_CHARS as _HARAKA_CHARS
from training import freeze_record
from training import muraja_policy as mp
from training.acceptance_stats import Resample

#: Amendment A6: m3 = gap + 3.6 x SE3 (independent of the G8/G9 sizing factor).
G3_MARGIN_FACTOR = 3.6

VERDICT_SEED_INT = _verdict_seed_int(VERDICT_SEED)
NORMAL = NormalDist()
#: The planning-power normal quantile (prereg §5.2, r26 §5): z_0.975 + z_0.80 = 2.8016.
PLANNING_Z = 1.96 + NORMAL.inv_cdf(0.80)
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_COMMIT_HEX = re.compile(r"^[0-9a-f]{7,40}$")
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


def is_iso_date(value) -> bool:
    """True when ``value`` is a real calendar date written ``YYYY-MM-DD``."""
    if not isinstance(value, str) or not _ISO_DATE.match(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _is_valid_remedy(remedy, *, bar: str | None = None) -> bool:
    if not isinstance(remedy, dict):
        return False
    if remedy.get("kind") != "owner_amendment":
        return False
    if bar is not None and remedy.get("bar") != bar:
        return False
    commit = remedy.get("commit")
    if not isinstance(commit, str) or not _COMMIT_HEX.fullmatch(commit):
        return False
    return is_iso_date(remedy.get("date"))

_SIGNED = {dotted: value for dotted, value, _ in freeze_record.SIGNED_CONSTANTS}


def _signed(dotted: str):
    """A literal the owner-signed documents fix, from ``freeze_record.SIGNED_CONSTANTS``."""
    return _SIGNED[dotted]


def _cluster_positions(keys: list) -> list[int]:
    """Map each cluster key to its position in the deterministic sorted cluster order."""
    ordered = sorted(set(keys))
    position = {key: index for index, key in enumerate(ordered)}
    return [position[key] for key in keys]


def _resample(keys: list) -> Resample:
    """One shared clustered bootstrap draw at the verdict seed (prereg §7)."""
    return Resample.by_cluster(
        _cluster_positions(keys),
        replicates=int(_signed("statistics.replicates")),
        seed=VERDICT_SEED_INT,
    )


def _replicates(nums: np.ndarray, dens: np.ndarray, keys: list) -> np.ndarray:
    return _resample(keys).ratios(nums, dens)


# --- G2 and S4 (amendment A4; prereg §5.3) ---------------------------------------------------


def g2_s4(n_mid_word: int) -> tuple[dict, dict]:
    """G2's margin and power, and S4's mirrored ceiling, for ``n_mid_word`` sites (A4).

    Amendment A4: ``100 <= n <= 200``; margin -20 pts for ``100 <= n < 160`` and -15 pts from
    160; planning SE ``sqrt(0.40 / n)``; ``p_pass = Phi(|margin| / 100 / SE - 1.96)``.
    Prereg §5.3: S4's ceiling is ``floor(0.05 * n)``.
    """
    if isinstance(n_mid_word, bool) or not isinstance(n_mid_word, int):
        raise ValueError("g2 n_mid_word must be an integer")
    if not 100 <= n_mid_word <= 200:
        raise ValueError(
            f"g2 n_mid_word must be between 100 and 200, not {n_mid_word}")
    margin_pts = -20 if n_mid_word < 160 else -15
    se = math.sqrt(0.40 / n_mid_word)
    p_pass = NORMAL.cdf(abs(margin_pts) / 100 / se - 1.96)
    g2 = {
        "n_mid_word": n_mid_word,
        "margin_pts": margin_pts,
        "planning_discordant_per_100": _signed("g2.planning_discordant_per_100"),
        "p_pass": p_pass,
    }
    s4 = {"n": n_mid_word, "ceiling_sites": math.floor(0.05 * n_mid_word)}
    return g2, s4


def kept_take_intents(rows) -> dict[str, set[str]]:
    """Each site's kept intents, refusing two kept takes of one intent."""
    kept: dict[str, set[str]] = {}
    for row in rows:
        if not row.get("kept"):
            continue
        site = row["site_id"]
        intent = row["intent"]
        intents = kept.setdefault(site, set())
        if intent in intents:
            raise ValueError(
                f"the take log has two kept {intent!r} takes for site {site}")
        intents.add(intent)
    return kept


def g2_site_count(rows) -> int:
    """The mid-word sites with both a kept correct and a kept drop take (amendment A4)."""
    kept = kept_take_intents(rows)
    return sum(
        1 for site, intents in kept.items()
        if site.split(":", 1)[0] == "mid_word" and {"correct", "drop"} <= intents
    )


def read_take_log(path) -> list[dict]:
    """Read ``takes.jsonl`` and validate every row with the take-log schema."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except ValueError as error:
                raise ValueError(f"{path}:{lineno}: {error}") from error
            deliberate_takes.validate_row(row)
            rows.append(row)
    return rows


def g2_site_count_from_log(path) -> int:
    """Read ``takes.jsonl``, validate every row, and count whole mid-word sites (A4)."""
    return g2_site_count(read_take_log(path))


def g2_n(rows, site_ids) -> int:
    """The longest prefix of the committed mid-word list recorded whole, in file order (A4)."""
    listed = list(site_ids)
    listed_set = set(listed)
    kept = kept_take_intents(rows)
    for site in kept:
        if site.split(":", 1)[0] == "mid_word" and site not in listed_set:
            raise ValueError(f"a kept mid-word take is not on the committed site list: {site}")
    whole = {
        site for site, intents in kept.items()
        if site.split(":", 1)[0] == "mid_word" and {"correct", "drop"} <= intents
    }
    for index, site in enumerate(listed):
        if site in whole:
            continue
        if any(later in whole for later in listed[index + 1:]):
            raise ValueError(
                f"the take log breaks file order: whole site(s) after unrecorded site {site}")
        return index
    return len(listed)


# --- X1 (prereg §5.3, §6) --------------------------------------------------------------------


def x1_section(discordant: int) -> dict:
    """X1's k and exact sign-test power for the base-vs-h448 discordant count (prereg §5.3).

    k is the smallest integer >= 3 with
    ``P(Bin(d, 1/2) <= floor((d + k) / 2)) >= 0.85`` (prereg §6).
    """
    if isinstance(discordant, bool) or not isinstance(discordant, int):
        raise ValueError("x1 discordant count must be an integer")
    if discordant < 0:
        raise ValueError(f"x1 discordant count cannot be negative: {discordant}")

    def p_pass(k: int) -> float:
        limit = (discordant + k) // 2
        favorable = sum(math.comb(discordant, i) for i in range(limit + 1))
        return favorable / 2 ** discordant

    k = 3
    while p_pass(k) < 0.85:
        k += 1
    return {
        "discordant_base_h448": discordant,
        "k": k,
        "p_pass": p_pass(k),
    }


def read_take_decodes(manifest, *, model, kept_takes, sites, references,
                      take_log_sha256, references_sha256, site_list_sha256=None):
    """Validate one model's deliberate-take decode manifest and return its items (r28 §2, r13 §3)."""
    if model not in ("base", "h448"):
        raise ValueError(f"a take decode manifest names base or h448, not {model!r}")
    producer = manifest.get("producer") if isinstance(manifest, dict) else None
    if not isinstance(producer, dict):
        raise ValueError(f"{model} take decode manifest has no producer")
    if producer.get("model") != model:
        raise ValueError(
            f"the take decode manifest's producer.model is {producer.get('model')!r}, not {model!r}")
    identity = producer.get("identity")
    if not isinstance(identity, dict):
        raise ValueError(f"{model} take decode manifest has no producer.identity")
    if model == "base":
        if identity.get("hub_revision") != _signed("pins.base_model.revision"):
            raise ValueError(
                "the base take decode manifest's producer.identity hub_revision is not the pin")
    elif identity.get("checkpoint_sha256") != _signed("pins.h448_sha256"):
        raise ValueError(
            "the h448 take decode manifest's producer.identity checkpoint_sha256 is not the pin")
    frame = manifest.get("frame")
    if not isinstance(frame, dict):
        raise ValueError(f"{model} take decode manifest has no frame")
    if frame.get("source") != "deliberate_takes":
        raise ValueError(f"{model} take decode manifest frame.source is not 'deliberate_takes'")
    if frame.get("take_log_sha256") != take_log_sha256:
        raise ValueError(
            f"{model} take decode manifest frame.take_log_sha256 is not the loaded log's digest")
    declared_sites = frame.get("site_list_sha256")
    if not isinstance(declared_sites, str) or not _SHA256_HEX.fullmatch(declared_sites):
        raise ValueError(
            f"{model} take decode manifest frame.site_list_sha256 is missing or not a sha256")
    if site_list_sha256 is not None and declared_sites != site_list_sha256:
        raise ValueError(
            f"{model} take decode manifest frame.site_list_sha256 is not the loaded sites' digest")
    if frame.get("references_sha256") != references_sha256:
        raise ValueError(
            f"{model} take decode manifest frame.references_sha256 is not the loaded file's digest")
    items = manifest.get("items")
    if not isinstance(items, list):
        raise ValueError(f"{model} take decode manifest has no items list")

    kept_by_key = {}
    for row in kept_takes:
        key = f"{row['site_id']}#{row['intent']}#{row['take_n']}"
        if key in kept_by_key:
            raise ValueError(f"the take log repeats a kept take: {key}")
        kept_by_key[key] = row
    items_by_key = {}
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("key"), str):
            raise ValueError(f"{model} take decode manifest has an item without a key")
        key = item["key"]
        if key in items_by_key:
            raise ValueError(f"{model} take decode manifest repeats key {key}")
        items_by_key[key] = item
    missing = sorted(set(kept_by_key) - set(items_by_key))
    if missing:
        raise ValueError(f"{model} take decode manifest is missing kept take {missing[0]}")
    extra = sorted(set(items_by_key) - set(kept_by_key))
    if extra:
        raise ValueError(f"{model} take decode manifest has an unlogged take {extra[0]}")
    for key, item in items_by_key.items():
        row = kept_by_key[key]
        for field in ("site_id", "intent", "take_n"):
            if item.get(field) != row[field]:
                raise ValueError(f"{key}: item {field} does not match the take log")
        if item.get("wav_sha256") != row["sha256"]:
            raise ValueError(f"{key}: wav_sha256 is not the take log's sha256")
    if frame.get("takes") != len(items):
        raise ValueError(
            f"{model} take decode manifest frame.takes is {frame.get('takes')!r}, not {len(items)}")
    validate_take_references(sites, references)
    return items


def validate_take_references(sites, references) -> dict:
    """Validate the site list and take references as one exact set; returns ``site_by_id``."""
    site_by_id = {}
    for site in sites:
        site_id = site.get("site_id")
        if site_id in site_by_id:
            raise ValueError(f"the site list repeats site {site_id}")
        site_by_id[site_id] = site
    seen_references: set = set()
    for reference in references:
        site_id = reference.get("site_id")
        if site_id in seen_references:
            raise ValueError(f"the take references repeat site {site_id}")
        seen_references.add(site_id)
        if site_id not in site_by_id:
            raise ValueError(
                f"the take references name a site not in the site list: {site_id}")
    for site_id in site_by_id:
        if site_id not in seen_references:
            raise ValueError(f"the site list has no take reference for {site_id}")
    for reference in references:
        site_id = reference.get("site_id")
        if reference.get("rule") not in ("plain", "next_word_cut"):
            raise ValueError(
                f"{site_id}: reference rule is {reference.get('rule')!r}, "
                "not 'plain' or 'next_word_cut'")
        site = site_by_id[site_id]
        text = reference.get("reference")
        index = reference.get("reference_index")
        prescribed = reference.get("prescribed")
        site_word, site_index = site["site_word"], site["site_index"]
        word_index, window_start = site.get("word_index"), site.get("window_start")
        if (isinstance(word_index, bool) or not isinstance(word_index, int)
                or isinstance(window_start, bool) or not isinstance(window_start, int)):
            raise ValueError(
                f"{site_id}: site row needs integer word_index and window_start")
        if not isinstance(text, str) or not isinstance(site_index, int):
            raise ValueError(f"{site_id}: reference and site_index must be present")
        offsets = reference.get("word_offsets")
        if not isinstance(offsets, list) or not offsets:
            raise ValueError(
                f"{site_id}: word_offsets is missing or not a non-empty list")
        if any(isinstance(offset, bool) or not isinstance(offset, int) for offset in offsets):
            raise ValueError(f"{site_id}: word_offsets must be integers")
        if any(offset < 0 or offset >= len(text) for offset in offsets):
            raise ValueError(f"{site_id}: word_offsets must be in range of the reference")
        if any(later <= earlier for earlier, later in zip(offsets, offsets[1:])):
            raise ValueError(f"{site_id}: word_offsets must be increasing")
        expected_words = None
        if isinstance(site.get("words"), list):
            expected_words = len(site["words"])
        elif (isinstance(site.get("window_end"), int)
              and not isinstance(site.get("window_end"), bool)):
            expected_words = site["window_end"] - window_start
        if expected_words is not None and len(offsets) != expected_words:
            raise ValueError(
                f"{site_id}: word_offsets has {len(offsets)} starts, not one per "
                f"{expected_words} window word(s)")
        position = word_index - window_start
        if not 0 <= position < len(offsets):
            raise ValueError(
                f"{site_id}: word_index {word_index} minus window_start {window_start} "
                f"is outside the reference window")
        start = offsets[position]
        end = offsets[position + 1] if position + 1 < len(offsets) else len(text)
        target_word = text[start:end].rstrip(" ")
        if target_word != site_word:
            raise ValueError(
                f"{site_id}: reference word {target_word!r} at window position {position} "
                f"is not the site_word {site_word!r}")
        if not 0 <= site_index < len(site_word):
            raise ValueError(
                f"{site_id}: site_index {site_index} is outside the site_word {site_word!r}")
        expected_index = start + site_index
        if index != expected_index:
            raise ValueError(
                f"{site_id}: reference_index {index!r} is not the target word's carrier "
                f"at {expected_index}")
        if text[index] != site_word[site_index]:
            raise ValueError(
                f"{site_id}: reference[{index!r}] is not the site's carrier "
                f"{site_word[site_index:site_index + 1]!r}")
        char = _HARAKA_CHARS.get(prescribed)
        if char is None or index + 1 >= len(text) or text[index + 1] != char:
            raise ValueError(
                f"{site_id}: prescribed {prescribed!r} is not the next character after the carrier")
    return site_by_id


def _x1_drop_items(items) -> dict:
    drops = {}
    for item in items:
        if item.get("intent") != "drop":
            continue
        site_id = item["site_id"]
        if site_id in drops:
            raise ValueError(f"two kept drop takes for {site_id}")
        drops[site_id] = item
    return drops


def x1_discordant(base_items, h448_items, references, site_ids) -> int:
    """The base-vs-h448 discordant count over the kept drop takes of ``site_ids`` (r28 §2)."""
    from tadabur.truth_sites import TruthSite
    from training import decoding as decoding_module
    from training import site_outcomes as outcome_engine

    refs = references if isinstance(references, dict) else {
        row["site_id"]: row for row in references}
    base_drops = _x1_drop_items(base_items)
    h448_drops = _x1_drop_items(h448_items)
    discordant = 0
    for site_id in site_ids:
        reference = refs[site_id]
        prescribed = reference["prescribed"]
        truth_site = TruthSite(
            site_id=site_id, source="deliberate_takes", assumes_competent_reciter=True,
            audio_filename="", shard=None, start_sample=0, end_sample=None, audio_sha256=None,
            surah_ayah="", reference=reference["reference"],
            reference_index=reference["reference_index"], mark=prescribed,
            prescribed=prescribed, heard=prescribed, stratum="", stratum_population=1)
        followed = []
        for drops in (base_drops, h448_drops):
            item = drops.get(site_id)
            if item is None:
                raise ValueError(f"no kept drop take for {site_id}")
            text = decoding_module.committed_text(item["checks"])
            outcome = outcome_engine.item_outcomes([truth_site], text)[site_id]
            followed.append(outcome.committed == prescribed)
        if followed[0] != followed[1]:
            discordant += 1
    return discordant


# --- G3 (prereg §5.2, §6; amendment A6; owner 2026-12-24) ----------------------------------


def g3_words_from_sizing(rows) -> list[dict]:
    """Map the sizing words rows to G3's strict fresh.look gating words (one per key, word)."""
    words: dict[tuple, dict] = {}
    for row in rows:
        if row.get("scoring") != "strict" or not row.get("gating"):
            continue
        if row.get("model") not in ("base", "h448"):
            continue
        key = (row["key"], row["word"])
        word = words.setdefault(
            key, {"surah": row["surah"], "base": None, "h448": None})
        if row.get("graded"):
            drops = len(row["drops"])
            slots = sum(row["drop_slots"].values())
            word[row["model"]] = (drops, slots)
    return [words[key] for key in sorted(words)]


def g3_section(words, *, look_gating: int, confirm_1_gating: int) -> dict:
    """G3's own-set gap, both-graded paired SE, projection, margin and power (A6)."""
    if look_gating <= 0 or confirm_1_gating <= 0:
        raise ValueError("g3 projection needs positive fresh gating counts")
    base_drops = base_slots = h448_drops = h448_slots = 0
    both: dict[int, list[int]] = {}
    for word in words:
        base, h448 = word.get("base"), word.get("h448")
        if base is None and h448 is None:
            continue
        if base is not None:
            base_drops += base[0]
            base_slots += base[1]
        if h448 is not None:
            h448_drops += h448[0]
            h448_slots += h448[1]
        if base is not None and h448 is not None:
            acc = both.setdefault(word["surah"], [0, 0, 0, 0])
            acc[0] += base[0]
            acc[1] += base[1]
            acc[2] += h448[0]
            acc[3] += h448[1]
    if base_slots <= 0 or h448_slots <= 0:
        raise ValueError("g3's own-set gap needs positive graded slots")
    if len(both) < 2:
        raise ValueError(f"g3 needs at least two both-graded surah clusters, got {len(both)}")
    gap_pts = 100.0 * (base_drops / base_slots - h448_drops / h448_slots)
    both_base_drops = sum(v[0] for v in both.values())
    both_base_slots = sum(v[1] for v in both.values())
    both_h448_drops = sum(v[2] for v in both.values())
    both_h448_slots = sum(v[3] for v in both.values())
    if both_base_slots <= 0 or both_h448_slots <= 0:
        raise ValueError("g3's both-graded gap needs positive graded slots")
    gap_pts_both = 100.0 * (both_base_drops / both_base_slots
                            - both_h448_drops / both_h448_slots)
    surahs = sorted(both)
    bd = np.array([both[s][0] for s in surahs], dtype=float)
    bs = np.array([both[s][1] for s in surahs], dtype=float)
    hd = np.array([both[s][2] for s in surahs], dtype=float)
    hs = np.array([both[s][3] for s in surahs], dtype=float)
    resample = _resample(surahs)
    base_rates = resample.ratios(bd, bs)
    h448_rates = resample.ratios(hd, hs)
    differences = 100.0 * (base_rates - h448_rates)
    if np.isnan(differences).any():
        raise ValueError("g3's bootstrap has an undefined replicate")
    se3_look = float(np.std(differences, ddof=1))
    if not math.isfinite(se3_look) or se3_look <= 0:
        raise ValueError(f"g3's paired SE is not positive: {se3_look}")
    se3 = se3_look * math.sqrt(look_gating / confirm_1_gating)
    m3_pts = gap_pts + G3_MARGIN_FACTOR * se3
    return {
        "gap_pts": gap_pts,
        "gap_basis": "own_set",
        "se3_look": se3_look,
        "se3": se3,
        "se3_basis": "both_graded",
        "m3_pts": m3_pts,
        "p_pass": NORMAL.cdf(m3_pts / se3 - 1.96),
        "gap_pts_both_graded": gap_pts_both,
        "m3_pts_both_graded": gap_pts_both + G3_MARGIN_FACTOR * se3,
    }


# --- G1 (amendment A3; prereg §5.2) ----------------------------------------------------------


def g1_section(report: dict, *, blocks: int, listening_minutes=None, owner_amendment=None) -> dict:
    """G1 from :func:`tadabur.look_mistake_power.power_check`'s report (amendment A3).

    The margin is -10 when P(10) >= 0.85, else -15 when P(15) >= 0.85, else a dated owner
    amendment is required. Both checks use the larger of the two SEs (A3). A stop that is not
    the power stop is the 240-minute cap and records the minutes listened.
    """
    se_bootstrap = report.get("se_bootstrap")
    se_binomial = report.get("se_binomial")
    if se_bootstrap is None or se_binomial is None:
        raise ValueError(
            "g1 needs both standard errors (se_bootstrap and se_binomial) from the power check")
    se_used = max(float(se_bootstrap), float(se_binomial))
    p_10 = float(report["p10"])
    p_15 = float(report["p15"])

    if p_10 >= 0.85:
        margin_pts = -10
    elif p_15 >= 0.85:
        margin_pts = -15
    else:
        margin_pts = None
    if margin_pts is None:
        if owner_amendment is None:
            raise ValueError(
                "g1's power check supports no margin (-15 fails); a dated owner amendment "
                "is required")
        if "margin_pts" not in owner_amendment:
            raise ValueError("g1 owner amendment must name its margin_pts")
        margin_pts = int(owner_amendment["margin_pts"])

    stop = bool(report["stop"])
    if stop:
        stop_reason = "power"
    else:
        stop_reason = "cap"
        if listening_minutes is None:
            raise ValueError("a g1 cap stop needs listening_minutes")

    return {
        "cells": list(_signed("g1.cells")),
        "n": int(report["n"]),
        "x": int(report["x"]),
        "se_bootstrap": float(se_bootstrap),
        "se_binomial": float(se_binomial),
        "se_used": se_used,
        "p_10": p_10,
        "p_15": p_15,
        "margin_pts": margin_pts,
        "stop_reason": stop_reason,
        "blocks": int(blocks),
        "listening_minutes": listening_minutes,
        "owner_amendment": owner_amendment,
    }


def g1_blocks(pilot_ids, extension_ids, verdict_ids) -> int:
    """Extensions with a verdict on an id new in that allocation (r13 §5)."""
    previous = set(pilot_ids)
    verdicts = set(verdict_ids)
    blocks = 0
    for extension in extension_ids:
        ids = set(extension)
        if (ids - previous) & verdicts:
            blocks += 1
        previous = ids
    return blocks


def g1_pin_report(key, verdicts, sizing_rows) -> dict:
    """Re-run G1's power check with the key regraded from the sizing at the pin (r28 §4)."""
    from tadabur import look_mistake_power as power_module

    by_word = {}
    for row in sizing_rows:
        if row.get("scoring") != "strict" or row.get("model") not in ("base", "h448"):
            continue
        by_word[(row["model"], row["key"], row["word"])] = row
    regraded = []
    for row in key:
        new_row = dict(row)
        for model in ("base", "h448"):
            grade = by_word.get((model, row["key"], row["word"]))
            if grade is None:
                raise ValueError(
                    f"no {model} sizing row at the pin for key {row['key']} word {row['word']}")
            new_row[model] = {"graded": bool(grade["graded"]),
                              "flagged": bool(grade["flagged"]),
                              "causes": list(grade["causes"])}
        regraded.append(new_row)
    return power_module.power_check(regraded, verdicts)


def g1_checked(power, pin_report, *, verdict_rows, blocks, owner_amendment=None) -> dict:
    """Refuse a stale or pin-divergent power check, then build the ``g1`` section (r28 §4, §5)."""
    if power.get("answered") != verdict_rows:
        raise ValueError(
            f"g1 power answered {power.get('answered')!r} of {power.get('drawn')!r} rows, "
            f"not the {verdict_rows} committed verdict rows")
    if owner_amendment is None and (
            not power.get("stop") or not power.get("block_boundary")):
        raise ValueError(
            "g1 has not stopped at a block boundary by power (stop/block_boundary false); "
            "an owner amendment is required")
    for field in ("n", "x", "p10", "p15"):
        left, right = power.get(field), pin_report.get(field)
        if left is None or right is None:
            if left != right:
                raise ValueError(f"g1 pin report {field} is {right!r}, not the power record's {left!r}")
        elif isinstance(left, int) and not isinstance(left, bool) and isinstance(right, int):
            if left != right:
                raise ValueError(f"g1 pin report {field} is {right!r}, not the power record's {left!r}")
        elif not math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"g1 pin report {field} is {right!r}, not the power record's {left!r}")

    def se_used(report):
        return max(float(report["se_bootstrap"]), float(report["se_binomial"]))

    if not math.isclose(se_used(power), se_used(pin_report), rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f"g1 pin report se_used is {se_used(pin_report)!r}, not the power record's "
            f"{se_used(power)!r}")
    return g1_section(power, blocks=blocks, owner_amendment=owner_amendment)


# --- G8 and G9 from the committed sizing (prereg §5.2, §6) ----------------------------------

def _fresh_meta() -> dict:
    path = Path(__file__).resolve().parents[1] / "tadabur" / "tlog" / "fresh" / "meta.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_sizing(sizing: dict, fresh_meta=None) -> None:
    for key, expected in (
        ("seed", SIZING_SEED),
        ("replicates", SIZING_REPLICATES),
        ("pin_commit", mp.SUKUN_COMMIT),
        ("regression_commit", mp.CURRENT_COMMIT),
        ("margin_factor", SIZING_MARGIN_FACTOR),
        ("min_discordant", SIZING_MIN_DISCORDANT),
    ):
        actual = sizing.get(key)
        if isinstance(expected, float):
            ok = (isinstance(actual, (int, float)) and not isinstance(actual, bool)
                  and math.isclose(float(actual), expected, rel_tol=1e-9, abs_tol=0.0))
        else:
            ok = actual == expected
        if not ok:
            raise ValueError(
                f"sizing.{key} is {actual!r}, not the signed {expected!r}")
    look_gating, confirm_gating = fresh_gating_counts(
        _fresh_meta() if fresh_meta is None else fresh_meta)
    expected_scale = math.sqrt(look_gating / confirm_gating)
    scale = sizing.get("confirm_scale")
    if (not isinstance(scale, (int, float)) or isinstance(scale, bool)
            or not math.isclose(float(scale), expected_scale, rel_tol=1e-9, abs_tol=0.0)):
        raise ValueError(
            f"sizing.confirm_scale is {scale!r}, not sqrt({look_gating}/{confirm_gating}) "
            f"= {expected_scale}")


def hurdle_section(sizing: dict, bar: str, *, fresh_meta=None) -> dict:
    """G8 or G9's margin and demotion, read from ``docs/substitution-sizing.json`` (§5.2, §6)."""
    if bar not in ("G8", "G9"):
        raise ValueError(f"hurdle_section reads G8 or G9, not {bar}")
    _validate_sizing(sizing, fresh_meta)
    guard = sizing["populations"]["gating"]["guards"][bar]
    se_look = float(guard["se_look"])
    se_confirm = float(guard["se_confirm"])
    margin = float(guard["m"])
    h448_rate = float(guard["h448_rate"])
    discordant = int(guard["discordant"])
    factor = float(sizing["margin_factor"])
    if not math.isclose(se_confirm, se_look * float(sizing["confirm_scale"]),
                        rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"{bar}.se_confirm is not se_look x confirm_scale")
    if not math.isclose(margin, factor * se_confirm, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"{bar}.m is not {factor} x se_confirm")
    difference = guard.get("difference", {})
    if "discordant" in difference and difference["discordant"] != discordant:
        raise ValueError(f"{bar}.discordant disagrees with difference.discordant")
    if "se" in difference and not math.isclose(
            float(difference["se"]), se_look, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"{bar}.se_look disagrees with difference.se")
    if se_confirm <= 0:
        raise ValueError(f"{bar}.se_confirm must be positive")

    demoted = discordant < int(sizing["min_discordant"]) or margin > h448_rate
    if bool(guard["demoted"]) != demoted:
        raise ValueError(
            f"{bar}.demoted is {guard['demoted']!r}, but the signed rule gives {demoted}")
    if demoted:
        reasons = []
        if discordant < int(sizing["min_discordant"]):
            reasons.append(
                f"fewer than {sizing['min_discordant']} discordant words/slots ({discordant})")
        if margin > h448_rate:
            reasons.append(
                f"margin {margin:g} exceeds h448's fresh.look gating rate {h448_rate:g} per 1,000")
        demotion_reason = "; ".join(reasons)
    else:
        demotion_reason = None
    p_pass = NORMAL.cdf(margin / se_confirm - 1.96)
    return {
        "se_look": se_look,
        "se_confirm_1": se_confirm,
        "margin": margin,
        "h448_look_rate": h448_rate,
        "discordant": discordant,
        "demoted": demoted,
        "demotion_reason": demotion_reason,
        "p_pass": p_pass,
    }


def planning_closures(sizing: dict, *, fresh_meta=None) -> dict:
    """H4/H5's gap closure for 80% power (prereg §5.2, r26 §5, amendment A6)."""
    _validate_sizing(sizing, fresh_meta)
    gating = sizing["populations"]["gating"]
    se9 = float(gating["guards"]["G9"]["se_confirm"])
    se8 = float(gating["guards"]["G8"]["se_confirm"])
    models = gating["models"]
    base_swaps = float(models["base"]["strict"]["pooled_swaps"]["per_1000"])
    h448_swaps = float(models["h448"]["strict"]["pooled_swaps"]["per_1000"])
    base_pair = float(models["base"]["strict"]["pairs"]["ط→ق"]["per_1000"])
    h448_pair = float(models["h448"]["strict"]["pairs"]["ط→ق"]["per_1000"])
    gap9 = h448_swaps - base_swaps
    gap8 = h448_pair - base_pair
    if gap9 <= 0 or gap8 <= 0:
        raise ValueError(
            f"planning closures need a positive base-h448 gap, got {gap8} (H5) and {gap9} (H4)")
    return {
        "h4": PLANNING_Z * se9 / gap9,
        "h5": PLANNING_Z * se8 / gap8,
    }


# --- the power table (prereg §6) -------------------------------------------------------------


def power_section(per_bar: dict, *, demoted, h4: float, h5: float) -> dict:
    """Prereg §6: each bar's probability and the product over the bars not demoted."""
    missing = [bar for bar in freeze_record.BAR_NAMES if bar not in per_bar]
    if missing:
        raise ValueError(f"power.per_bar is missing {', '.join(missing)}")
    extra = sorted(set(per_bar) - set(freeze_record.BAR_NAMES))
    if extra:
        raise ValueError(f"power.per_bar has bars outside the margin bars: {extra}")
    demoted_set = set(demoted)
    for bar in sorted(demoted_set):
        if bar not in freeze_record.DEMOTABLE_BARS:
            raise ValueError(
                f"{bar} cannot be demoted out of the power product; only "
                f"{freeze_record.DEMOTABLE_BARS} can")
    product = math.prod(
        float(value) for bar, value in per_bar.items() if bar not in demoted_set)
    return {
        "per_bar": dict(per_bar),
        "product": product,
        "h4": h4,
        "h5": h5,
    }


# --- the flag-cause split (prereg §6, disclosure 5) -----------------------------------------


def _cause_split(flagged) -> dict:
    """The four flag-cause keys over ``(base_flagged, h448_causes)`` pairs of h448-flagged words."""
    if not flagged:
        raise ValueError("no h448 flagged word to split")

    def only(causes, cause: str) -> bool:
        return set(causes) == {cause}

    h448_only = [causes for base_flagged, causes in flagged if not base_flagged]
    return {
        "other_consonant_only_share":
            sum(only(causes, "other_consonant") for _, causes in flagged) / len(flagged),
        "tashkeel_only_share":
            sum(only(causes, "tashkeel") for _, causes in flagged) / len(flagged),
        "h448_only_words": len(h448_only),
        "h448_only_other_consonant_only":
            sum(only(causes, "other_consonant") for causes in h448_only),
    }


def flag_cause_split(rows) -> dict:
    """The h448 flag-cause split re-derived from the committed look frame (prereg §6)."""
    return _cause_split([
        (row["base"]["flagged"], row["h448"]["causes"])
        for row in rows if row["h448"]["flagged"]])


def flag_cause_at_pin(rows) -> dict:
    """The h448 flag-cause split over the committed sizing words graded at the pin (18d300b4).

    The sizing rows are joined by ``(key, word)`` on their strict grades only; the
    ``shipped_default`` rows are not read.
    """
    by_word: dict[tuple, dict[str, dict]] = {}
    for row in rows:
        if row.get("scoring") != "strict" or row.get("model") not in ("base", "h448"):
            continue
        by_word.setdefault((row["key"], row["word"]), {})[row["model"]] = row
    flagged = []
    for identity, models in by_word.items():
        if set(models) != {"base", "h448"}:
            missing = ", ".join(sorted({"base", "h448"} - set(models)))
            raise ValueError(f"the sizing words at {identity} have no {missing} row")
        if models["h448"]["flagged"]:
            flagged.append((models["base"]["flagged"], models["h448"]["causes"]))
    return {**_cause_split(flagged), "h448_flagged_words": len(flagged)}


# --- S1: the harness engine (prereg line 248, principal r12 §5) -----------------------------

def s1_population(sites, rows) -> int:
    """S1's population: panel sites where base or h448's strict grade drops the prescribed mark."""
    haraka = set(HARAKA_MARKS)
    dropped = set()
    for row in rows:
        if row.get("model") not in ("base", "h448") or row.get("scoring") != "strict":
            continue
        key, word = row.get("key"), row.get("word")
        for slot in row.get("slot_outcomes", []):
            if slot.get("outcome") == "dropped":
                dropped.add((key, word, slot.get("mark")))
    return sum(
        1 for site in sites
        if site.get("prescribed") in haraka
        and site.get("heard") in haraka
        and (site.get("key"), site.get("word"), site.get("prescribed")) in dropped
    )


def s1_section(population_n: int) -> dict:
    """Prereg §5.3: S1's ceiling floor(0.10 n), demoted below 20 items, harness engine."""
    if isinstance(population_n, bool) or not isinstance(population_n, int) or population_n < 0:
        raise ValueError(f"s1 population must be a non-negative integer, not {population_n}")
    return {
        "population_n": population_n,
        "ceiling_items": math.floor(0.10 * population_n),
        "demoted": population_n < 20,
        "engine": _signed("s1.engine"),
    }


# --- statistics (prereg §7) ------------------------------------------------------------------

def statistics_section() -> dict:
    """Prereg §7: B = 10,000, the verdict seed and its integer, bounds and clusters."""
    clusters = {
        name: _signed(f"statistics.clusters.{name}")
        for name in ("tlog", "deliberate_takes", "truth_panel", "look_mistakes", "qdat")
    }
    return {
        "replicates": _signed("statistics.replicates"),
        "seed": VERDICT_SEED,
        "seed_int": VERDICT_SEED_INT,
        "bound": _signed("statistics.bound"),
        "undefined_replicate": _signed("statistics.undefined_replicate"),
        "clusters": clusters,
    }


# --- H1 (prereg §6 line 281; fresh-slices amendment §6) -------------------------------------


def fresh_gating_counts(meta: dict) -> tuple[int, int]:
    """The fresh.look and fresh.confirm.1 gating counts from ``tlog/fresh/meta.json``."""
    try:
        roles = meta["roles"]
        look = roles["fresh.look"]["gating"]
        confirm_1 = roles["fresh.confirm.1"]["gating"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            "fresh meta has no gating counts for fresh.look and fresh.confirm.1") from error
    for name, value in (("fresh.look", look), ("fresh.confirm.1", confirm_1)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"fresh meta {name} gating count is not a positive integer: {value!r}")
    return look, confirm_1


def h1_section(items, *, look_gating: int, confirm_1_gating: int) -> dict:
    """H1's paired SE on fresh.look gating, projected to confirm.1 (prereg §6)."""
    if look_gating <= 0 or confirm_1_gating <= 0:
        raise ValueError("h1 projection needs positive fresh gating counts")
    by_surah: dict = {}
    for item in items:
        surah = item["surah"]
        base, h448 = by_surah.get(surah, (0.0, 0.0))
        by_surah[surah] = (base + float(item["base_flags"]),
                           h448 + float(item["h448_flags"]))
    if len(by_surah) < 2:
        raise ValueError(
            f"h1 needs at least two surah clusters, got {len(by_surah)}")
    surahs = sorted(by_surah)
    base_flags = np.array([by_surah[s][0] for s in surahs], dtype=float)
    h448_flags = np.array([by_surah[s][1] for s in surahs], dtype=float)
    if h448_flags.sum() <= 0:
        raise ValueError('h1 needs a positive pooled h448_flags count to divide by')
    ratios = _replicates(base_flags, h448_flags, surahs)
    if np.isnan(ratios).any():
        raise ValueError("h1's bootstrap has a draw with a zero denominator")
    se_look = float(np.std(ratios, ddof=1))
    if not math.isfinite(se_look):
        raise ValueError("h1's bootstrap SE is not finite")
    scale = math.sqrt(look_gating / confirm_1_gating)
    return {
        "se_look": se_look,
        "se_confirm_1_projected": se_look * scale,
        "bar_point": _signed("h1.bar_point"),
        "bar_upper": _signed("h1.bar_upper"),
    }


def h1_feasibility(se_confirm_1: float, *, bar_point=None, bar_upper=None) -> dict:
    """H1's reported feasibility lines from the projected SE (prereg §5.1; r26 §5)."""
    if se_confirm_1 <= 0:
        raise ValueError("h1 feasibility needs a positive projected SE")
    point = float(_signed("h1.bar_point") if bar_point is None else bar_point)
    upper = float(_signed("h1.bar_upper") if bar_upper is None else bar_upper)
    margin = upper - point
    return {
        "p_upper_below_1_at_0_80":
            NORMAL.cdf(margin / se_confirm_1 - 1.96),
        "ratio_at_85pct_point":
            point - NORMAL.inv_cdf(0.85) * se_confirm_1,
    }


# --- S3 (prereg §5.3; owner 2026-12-24) -----------------------------------------------------


def s3_unseen_count(slots, seen_ayat) -> int:
    """Prescribed sukun slots where base heard no mark and the ayah is not seen (prereg §5.3)."""
    seen = set(seen_ayat)
    return sum(
        1 for slot in slots
        if slot.get("prescribed") == "sukun"
        and slot.get("heard") is None
        and (slot.get("surah"), slot.get("ayah")) not in seen
    )


def s3_section(look_count: int, *, look_gating: int, confirm_1_gating: int,
               owner_remedy=None) -> dict:
    """S3's unseen-slot projection to confirm.1, with the 100-400 window rule (prereg §5.3)."""
    if (isinstance(look_count, bool) or not isinstance(look_count, int) or look_count < 0):
        raise ValueError(f"s3 look_count must be a non-negative integer, not {look_count!r}")
    if look_gating <= 0 or confirm_1_gating <= 0:
        raise ValueError("s3 projection needs positive fresh gating counts")
    unseen_slots = (look_count * confirm_1_gating) // look_gating
    if 100 <= unseen_slots <= 400 and not _is_valid_remedy(owner_remedy, bar="S3"):
        raise ValueError(
            f"s3 projection of {unseen_slots} unseen slots is in the 100-400 window and "
            "needs a dated owner remedy for S3")
    return {
        "unseen_slots": unseen_slots,
        "demoted": unseen_slots < 200,
        "look_count": look_count,
        "basis": "fresh_look_gating_scaled",
    }


def labelled_sukun_sites(statistics: dict) -> int:
    """The label manifest's labelled sukun sites: mid_word + waqf_final + wasl_final."""
    sites = statistics["sites"]
    return sum(int(sites[name]["labelled"])
               for name in ("mid_word", "waqf_final", "wasl_final"))


_SEEN_AYAH = re.compile(r"^(\d+):(\d+)$")


def read_seen_ayat(path, *, label_set_manifest_sha256: str) -> frozenset:
    """Read the committed seen-ayat list, refusing a list from another label set."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("label_set_manifest_sha256", "ayat"):
        if key not in payload:
            raise ValueError(f"the seen-ayat list is missing {key}")
    if payload["label_set_manifest_sha256"] != label_set_manifest_sha256:
        raise ValueError(
            "the seen-ayat list's label_set_manifest_sha256 does not match the committed "
            f"label set manifest ({label_set_manifest_sha256})")
    seen = set()
    for entry in payload["ayat"]:
        if not isinstance(entry, str):
            raise ValueError(f"a seen ayah is not '<surah>:<ayah>': {entry!r}")
        match = _SEEN_AYAH.fullmatch(entry)
        if match is None:
            raise ValueError(f"a seen ayah is not '<surah>:<ayah>': {entry!r}")
        seen.add((int(match.group(1)), int(match.group(2))))
    return frozenset(seen)


def require_reference_db(path, provenance) -> None:
    """Refuse a reference database whose grading data is not the sizing provenance's pin."""
    from tadabur import substitution_sizing as sizing_module

    expected = None
    for entry in provenance.get("data_slices", []) if isinstance(provenance, dict) else []:
        if isinstance(entry, dict) and entry.get("kind") == "grader_database":
            expected = entry.get("grading_sha256")
            break
    if not isinstance(expected, str):
        raise ValueError("the sizing provenance has no grader_database grading_sha256")
    actual = sizing_module._grading_digest(Path(path))
    if actual != expected:
        raise ValueError(
            f"{path}: grading_sha256 {actual} differs from the sizing provenance's {expected}")


def _sukun_truth_site(site_id: str, reference: str, index: int):
    from tadabur.truth_sites import TruthSite

    return TruthSite(
        site_id=site_id, source="fresh_look", assumes_competent_reciter=True,
        audio_filename="", shard=None, start_sample=0, end_sample=None, audio_sha256=None,
        surah_ayah="", reference=reference, reference_index=index, mark="sukun",
        prescribed="sukun", heard="sukun", stratum="", stratum_population=1)


def word_offsets(phonemes: str) -> list[int]:
    """The per-word character offsets of a space-bearing phonetizer reference."""
    offsets = [0]
    for word in phonemes.split(" ")[:-1]:
        offsets.append(offsets[-1] + len(word) + 1)
    offsets.append(len(phonemes))
    return offsets


def s3_slot_records(item, decode, phonemes, *, graded_words, waqf_words, marks_from=None,
                    offsets=None):
    """Like :func:`s3_slots`, keeping each slot's carrier ``ref_index`` in the ayah phonemes.

    The readout keys its slots ``(key, ref_index)`` (architect r30 §1). Both functions share
    this loop; ``s3_slots`` strips ``ref_index`` down to the freeze's four-field slot.
    """
    from tadabur import sukun_reference
    from training import site_outcomes as outcome_engine

    if not item.get("gating"):
        return []
    if offsets is None:
        offsets = word_offsets(phonemes)
    offsets = list(offsets)
    graded = set(graded_words)
    waqf = set(waqf_words)
    candidates = []
    for site in sukun_reference.sukun_sites(phonemes, offsets):
        if site.case not in sukun_reference.GRADED_CASES:
            continue
        word_number = bisect_right(offsets, site.index)
        if word_number not in graded:
            continue
        if site.case == sukun_reference.WASL_FINAL and word_number in waqf:
            continue
        truth_site = _sukun_truth_site(f"{item.get('key', '')}#{site.index}", phonemes, site.index)
        candidates.append(truth_site)
    if not candidates:
        return []
    base_outcomes = outcome_engine.item_outcomes(candidates, decode)
    aligned = [site for site in candidates if base_outcomes[site.site_id].carrier_aligned]
    if not aligned:
        return []
    if marks_from is None:
        kept = aligned
        heard_by_site = {site.site_id: base_outcomes[site.site_id].committed for site in kept}
    else:
        kept = [site for site in aligned if base_outcomes[site.site_id].committed is None]
        if not kept:
            return []
        candidate_outcomes = outcome_engine.item_outcomes(kept, marks_from)
        heard_by_site = {site.site_id: candidate_outcomes[site.site_id].committed for site in kept}
    return [{"ref_index": site.reference_index, "surah": item["surah"], "ayah": item["ayah"],
             "prescribed": "sukun", "heard": heard_by_site[site.site_id]} for site in kept]


def s3_slots(item, decode, phonemes, *, graded_words, waqf_words, marks_from=None,
             offsets=None):
    """The mushaf-sukun slots of one fresh.look item, built from base alone (r28 §7, r13 §1)."""
    return [
        {name: value for name, value in record.items() if name != "ref_index"}
        for record in s3_slot_records(
            item, decode, phonemes, graded_words=graded_words, waqf_words=waqf_words,
            marks_from=marks_from, offsets=offsets)
    ]


# --- pins (prereg §1, §3, §6; architect r27 B1) ---------------------------------------------


def pins_section(sizing: dict, *, harness_binary_sha256: str, quran_db_sha256: str) -> dict:
    """Prereg §3/§6 pins: the sizing's commits, the signed models, and the two digests."""
    for key in ("pin_commit", "regression_commit"):
        if key not in sizing:
            raise ValueError(f"sizing.{key} is missing")
    regression = sizing["regression_commit"]
    if regression != _signed("pins.muraja_regression_commit"):
        raise ValueError(
            f"the sizing's regression commit {regression!r} is not the signed regression commit")
    for argument, digest in (("harness_binary_sha256", harness_binary_sha256),
                             ("quran_db_sha256", quran_db_sha256)):
        if not isinstance(digest, str) or not freeze_record._SHA256_HEX.fullmatch(digest):
            raise ValueError(f"{argument} must be 64 lowercase hex digits, not {digest!r}")
    return {
        "muraja_commit": sizing["pin_commit"],
        "muraja_regression_commit": regression,
        "harness_binary_sha256": harness_binary_sha256,
        "quran_db_sha256": quran_db_sha256,
        "base_model": {
            "hub_id": _signed("pins.base_model.hub_id"),
            "revision": _signed("pins.base_model.revision"),
        },
        "h448_sha256": _signed("pins.h448_sha256"),
    }


def grader_database_sha256(provenance: dict) -> str:
    """The byte digest of the grader database the sizing harness opened (r27 B1)."""
    for entry in provenance.get("data_slices", []):
        if entry.get("kind") == "grader_database" and isinstance(entry.get("sha256"), str):
            return entry["sha256"]
    raise ValueError("the sizing provenance has no grader_database data slice")


def collect_pins(sizing: dict, provenance: dict, *, harness_root,
                 expected_binary_sha256: str | None = None) -> dict:
    """Find the harness binary and grader database digests and build the pins section."""
    commit = sizing.get("pin_commit")
    harness = mp.Harness.locate(root=Path(harness_root), commit=commit) if commit else None
    if harness is None:
        raise ValueError(
            f"no usable harness for commit {commit!r} under {harness_root!r} "
            f"(build it with `bash {mp.BUILD_SCRIPT} {commit}`)")
    quran_db_sha256 = grader_database_sha256(provenance)
    actual_db = sha256_file(harness.quran_db)
    if actual_db != quran_db_sha256:
        raise ValueError(
            f"the harness's quran_db does not hash to the sizing provenance's grader_database "
            f"digest ({actual_db} != {quran_db_sha256})")
    binary_sha256 = sha256_file(harness.binary)
    if expected_binary_sha256 is not None and binary_sha256 != expected_binary_sha256:
        raise ValueError(
            f"harness_binary_sha256 cross-check failed: {binary_sha256} != "
            f"{expected_binary_sha256}")
    return pins_section(sizing, harness_binary_sha256=binary_sha256,
                        quran_db_sha256=quran_db_sha256)


# --- G6 (prereg §5.2 G6, §6 line 289; principal r12 §4) -------------------------------------


def g6_section(items) -> dict:
    """G6's base-minus-h448 qdat difference per 1,000, clustered by reciter (prereg §5.2, §6)."""
    if not items:
        raise ValueError("g6 needs at least two reciters")
    reciters = [item["reciter"] for item in items]
    if len(set(reciters)) < 2:
        raise ValueError("g6 needs at least two reciter clusters")
    base_flags = np.array([float(item["base"][0]) for item in items], dtype=float)
    base_graded = np.array([float(item["base"][1]) for item in items], dtype=float)
    h448_flags = np.array([float(item["h448"][0]) for item in items], dtype=float)
    h448_graded = np.array([float(item["h448"][1]) for item in items], dtype=float)
    if base_graded.sum() <= 0 or h448_graded.sum() <= 0:
        raise ValueError("g6 needs positive pooled graded counts for both models")
    positions = _cluster_positions(reciters)
    resample = Resample.by_cluster(
        positions,
        replicates=int(_signed("statistics.replicates")),
        seed=VERDICT_SEED_INT,
    )
    base_rates = 1000.0 * resample.ratios(base_flags, base_graded)
    h448_rates = 1000.0 * resample.ratios(h448_flags, h448_graded)
    differences = base_rates - h448_rates
    if np.isnan(differences).any():
        raise ValueError("g6's bootstrap has an undefined replicate")
    se_per_1000 = float(np.std(differences, ddof=1))
    if not math.isfinite(se_per_1000) or se_per_1000 <= 0:
        raise ValueError(
            f"g6's bootstrap SE is not positive ({se_per_1000}); the models do not differ")
    margin_per_1000 = 3.0 * se_per_1000
    return {
        "se_per_1000": se_per_1000,
        "margin_per_1000": margin_per_1000,
        "p_pass": NORMAL.cdf(margin_per_1000 / se_per_1000 - 1.96),
    }


#: The signed qdat population: all 1,505 items (P:174, r13 §2).
QDAT_ITEMS = 1505


def model_hears_sukun(classes) -> bool:
    """Whether a head of ``classes`` classes hears the sukun flag (P:118-119)."""
    if isinstance(classes, bool) or not isinstance(classes, int):
        raise ValueError(f"a phoneme head has an integer class count, not {classes!r}")
    if classes == 43:
        return False
    if classes == 44:
        return True
    raise ValueError(f"a phoneme head has 43 or 44 classes, not {classes}")


def g6_scoring(classes):
    """The shipped-default qdat scoring with the sukun flag set from the model's head width."""
    return replace(mp.SHIPPED_DEFAULT, model_hears_sukun=model_hears_sukun(classes))


def _qdat_model_classes(model: str, rows) -> int:
    from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES, NUM_STUDENT_CLASSES
    from training import tlog_labels

    for row in rows.values():
        for field in ("classes", "num_classes", "head_classes"):
            if isinstance(row, dict) and field in row:
                return row[field]
    if model in ("base", "h448"):
        return NUM_PHONEME_CLASSES
    if model in tlog_labels.ARM_TERMS:
        return (NUM_STUDENT_CLASSES if "sukun" in tlog_labels.ARM_TERMS[model]
                else NUM_PHONEME_CLASSES)
    raise ValueError(f"g6 cannot tell the phoneme head width of model {model!r}")


def g6_word_grades(decodes, harness) -> dict:
    """Grade every qdat item of every model at the pin with its head's scoring (r28 §1, r13 §2)."""
    from tadabur.nonpro_sources import QDAT
    from tadabur.waqf_segments import hafs_segment_reference
    from training import external_corpus
    from training.nonpro_eval import build_items

    muraja_commit = getattr(harness, "muraja_commit", None)
    build = getattr(harness, "build", None)
    build_commit = build.get("muraja_commit") if isinstance(build, dict) else None
    if muraja_commit != mp.SUKUN_COMMIT or build_commit != mp.SUKUN_COMMIT:
        raise ValueError(
            f"g6_word_grades needs a harness built at the pin commit {mp.SUKUN_COMMIT}; "
            f"got muraja_commit {muraja_commit!r} and build record commit {build_commit!r}")
    if not decodes:
        raise ValueError("g6_word_grades needs at least one model's decodes")
    reference_model = "base" if "base" in decodes else sorted(decodes)[0]
    base_reference = hafs_segment_reference()
    memo: dict[tuple[str, ...], tuple[str, list[int]]] = {}

    def reference_of(words):
        key = tuple(words)
        if key not in memo:
            memo[key] = base_reference(list(key))
        return memo[key]

    items, unsupported = build_items(
        QDAT, list(decodes[reference_model].values()), reference_of)
    if unsupported:
        raise ValueError(
            f"g6 qdat items the phonetizer cannot handle: {', '.join(unsupported[:3])}")
    groups: dict[mp.Scoring, list[str]] = {}
    for model in sorted(decodes):
        scoring = g6_scoring(_qdat_model_classes(model, decodes[model]))
        groups.setdefault(scoring, []).append(model)
    out = {}
    for scoring, group in groups.items():
        _, grades = external_corpus.word_grades(
            items, {model: decodes[model] for model in group}, harness,
            models=group, scorings=[scoring])
        counts = {model: {item.key: [0, 0] for item in items} for model in group}
        for grade in grades:
            if grade.model not in counts or grade.scoring != scoring.name:
                continue
            entry = counts[grade.model][grade.item.key]
            if grade.graded:
                entry[1] += 1
            if grade.flagged:
                entry[0] += 1
        for model in group:
            out[model] = {key: (flagged, graded)
                          for key, (flagged, graded) in counts[model].items()}
    return out


def g6_from_decodes(decodes, *, grade, harness) -> dict:
    """Validate the paired qdat decodes, grade them once, and build the ``g6`` section."""
    models = ("base", "h448")
    for model in models:
        if model not in decodes:
            raise ValueError(f"g6 needs the {model} qdat decodes")
    base, h448 = decodes["base"], decodes["h448"]
    if set(base) != set(h448):
        only_base = sorted(set(base) - set(h448))
        only_h448 = sorted(set(h448) - set(base))
        example = (only_base or only_h448)[0]
        raise ValueError(f"g6 base and h448 decode key sets differ, e.g. {example}")
    for model, rows in (("base", base), ("h448", h448)):
        if len(rows) != QDAT_ITEMS:
            raise ValueError(
                f"g6 needs exactly {QDAT_ITEMS} qdat items for {model}, got {len(rows)}")
    for key in sorted(base):
        if base[key].get("audio_sha256") != h448[key].get("audio_sha256"):
            raise ValueError(f"g6 audio_sha256 differs between base and h448 for {key}")
    graded = grade(decodes, harness)
    for model in models:
        if model not in graded:
            raise ValueError(f"the qdat grader returned no {model} grades")
        missing = sorted(set(base) - set(graded[model]))
        if missing:
            raise ValueError(f"the qdat grader skipped {missing[0]}")
    keys = sorted(base)
    items = [{"reciter": base[key]["reciter"],
              "base": graded["base"][key], "h448": graded["h448"][key]} for key in keys]
    section = g6_section(items)
    section["items"] = len(keys)
    section["reciters"] = len({base[key]["reciter"] for key in keys})
    return section


# --- keepers and decode fingerprints (r28 §3, r27 §6) ---------------------------------------


def keeper_entry(arm, *, completion, run_config, arm_file, digests) -> dict:
    """One keeper's record entry, every value read from its committed evidence files."""
    checkpoint = completion.get("checkpoint_sha256")
    if not isinstance(checkpoint, str) or not freeze_record._SHA256_HEX.fullmatch(checkpoint):
        raise ValueError(
            f"keepers.{arm}.checkpoint_sha256 is not 64 lowercase hex digits: {checkpoint!r}")
    step = completion.get("step")
    if isinstance(step, bool) or not isinstance(step, int):
        raise ValueError(f"keepers.{arm}.step is not an integer: {step!r}")
    if step != arm_file.get("steps"):
        raise ValueError(
            f"keepers.{arm}.step {step} is not the arm file's registered steps "
            f"{arm_file.get('steps')!r}")
    if run_config.get("arm") != arm:
        raise ValueError(
            f"keepers.{arm}.config_arm is {run_config.get('arm')!r}, not {arm!r}")
    if arm_file.get("arm") is not None and arm_file.get("arm") != arm:
        raise ValueError(f"keepers.{arm}.arm file names another arm: {arm_file.get('arm')!r}")
    return {
        "sha256": checkpoint,
        "step": step,
        "registered_steps": arm_file["steps"],
        "weights": "ema",
        "ema_decay": run_config["ema_decay"],
        "config_arm": run_config["arm"],
        "completion_sha256": digests["completion"],
        "run_config_sha256": digests["run_config"],
        "provenance_sha256": digests["provenance"],
    }


def decode_section(fingerprints) -> dict:
    """The five schema fields per decode set after base/h448 and fresh.look equality checks."""
    sets = ("fresh_look", "qdat", "deliberate_takes")
    fields = ("mode", "weights_dtype", "batch_size", "device_type", "autocast")
    for name in sets:
        if name not in fingerprints:
            raise ValueError(f"decode.{name} fingerprints are missing")
        pair = fingerprints[name]
        if not isinstance(pair, dict) or "base" not in pair or "h448" not in pair:
            raise ValueError(f"decode.{name} needs both base and h448 fingerprints")
        for field in (*fields, "policy"):
            base, h448 = pair["base"], pair["h448"]
            if field not in base or field not in h448:
                raise ValueError(f"decode.{name}.{field} is missing from a fingerprint")
            if base[field] != h448[field]:
                raise ValueError(
                    f"decode.{name}.{field} differs between base and h448: "
                    f"{base[field]!r} != {h448[field]!r}")
    for field in (*fields, "policy"):
        for model in ("base", "h448"):
            left = fingerprints["deliberate_takes"][model][field]
            right = fingerprints["fresh_look"][model][field]
            if left != right:
                raise ValueError(
                    f"decode.deliberate_takes.{field} differs from fresh_look for {model}: "
                    f"{left!r} != {right!r}")
    return {name: {field: fingerprints[name]["base"][field] for field in fields}
            for name in sets}


# --- A5 preconditions (amendment A5; architect r26 §8) --------------------------------------


def _sitting_commit(repo: Path, relative: str) -> str:
    path = repo / relative
    try:
        require_committed([path], repo=repo)
    except RuntimeError as error:
        raise ValueError(f"{relative}: the sitting file is not committed and clean ({error})") from error
    result = subprocess.run(
        ["git", "-C", str(repo), "log", "-1", "--format=%H", "--", relative],
        capture_output=True, text=True,
    )
    commit = result.stdout.strip()
    if result.returncode != 0 or not commit:
        raise ValueError(f"{relative}: no commit touched this sitting file")
    return commit


def preconditions_section(repo, *, look_mistakes_sitting_file: str,
                          deliberate_takes_sitting_file: str,
                          attest_no_arm_decoded: bool,
                          attest_confirm_1_sealed: bool) -> dict:
    """A5's preconditions: the two sittings' last commits and the operator's attestations."""
    if attest_no_arm_decoded is not True:
        raise ValueError(
            "preconditions.no_arm_decoded_on_evaluation_audio: the operator did not attest "
            "that no arm has been decoded on evaluation audio")
    if attest_confirm_1_sealed is not True:
        raise ValueError(
            "preconditions.fresh_confirm_1_not_opened: the operator did not attest that "
            "fresh.confirm.1 has not been opened")
    root = Path(repo)
    for relative in (look_mistakes_sitting_file, deliberate_takes_sitting_file):
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"{relative}: sitting file must be repo-relative")
    return {
        "look_mistakes_sitting_last_commit":
            _sitting_commit(root, look_mistakes_sitting_file),
        "deliberate_takes_sitting_last_commit":
            _sitting_commit(root, deliberate_takes_sitting_file),
        "no_arm_decoded_on_evaluation_audio": True,
        "fresh_confirm_1_not_opened": True,
    }


# --- pinned documents and generator (prereg §1, §6) -----------------------------------------


def documents_section(root) -> dict:
    """The pinned signed documents' SHA-256, re-hashed and refused on any mismatch."""
    root = Path(root)
    expected = freeze_record.DOCUMENT_SHA256
    files = (
        ("preregistration", root / "docs" / "clean-tlog-preregistration.md",
         expected["preregistration_sha256"]),
        ("amendment", root / "docs" / "clean-tlog-preregistration-amendment-1.md",
         expected["amendment_1_sha256"]),
    )
    for name, path, digest in files:
        if not path.is_file():
            raise ValueError(f"the {name} document is missing: {path}")
        actual = sha256_file(path)
        if actual != digest:
            raise ValueError(
                f"the {name} document has SHA-256 {actual}, not the pinned {digest}")
    return dict(expected)


def generator_section(repo) -> dict:
    """The generator module and the checkout's HEAD commit (prereg §6)."""
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise ValueError(f"cannot read HEAD of {repo}: {result.stderr.strip()}")
    return {"module": "training.clean_tlog_freeze", "git_commit": result.stdout.strip()}
