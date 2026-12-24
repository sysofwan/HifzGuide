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


def _kept_takes(rows) -> dict[str, set[str]]:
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
    kept = _kept_takes(rows)
    return sum(
        1 for site, intents in kept.items()
        if site.split(":", 1)[0] == "mid_word" and {"correct", "drop"} <= intents
    )


def g2_site_count_from_log(path) -> int:
    """Read ``takes.jsonl``, validate every row, and count whole mid-word sites (A4)."""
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
    return g2_site_count(rows)


def g2_n(rows, site_ids) -> int:
    """The longest prefix of the committed mid-word list recorded whole, in file order (A4)."""
    listed = list(site_ids)
    listed_set = set(listed)
    kept = _kept_takes(rows)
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


def flag_cause_split(rows) -> dict:
    """The h448 flag-cause split re-derived from the committed look frame (prereg §6)."""
    flagged = [row for row in rows if row["h448"]["flagged"]]
    if not flagged:
        raise ValueError("the frame has no h448 flagged word to split")

    def only(entry: dict, cause: str) -> bool:
        return set(entry["causes"]) == {cause}

    h448_only = [row for row in flagged if not row["base"]["flagged"]]
    return {
        "other_consonant_only_share":
            sum(only(row["h448"], "other_consonant") for row in flagged) / len(flagged),
        "tashkeel_only_share":
            sum(only(row["h448"], "tashkeel") for row in flagged) / len(flagged),
        "h448_only_words": len(h448_only),
        "h448_only_other_consonant_only":
            sum(only(row["h448"], "other_consonant") for row in h448_only),
    }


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
