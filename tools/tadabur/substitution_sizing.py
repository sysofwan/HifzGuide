"""Substitution sizing on fresh.look (#345 input): ط→ق and haraka swaps for base and h448.

The committed fresh.look manifests are replayed through Muraja at :data:`PIN_COMMIT`
(18d300b4, ``modelHearsSukun`` off) under strict and shipped-default scoring, and at
:data:`REGRESSION_COMMIT` only to check the strict grades against the frozen #380 frame::

  python -m tadabur.substitution_sizing build
  python -m tadabur.substitution_sizing report

``build`` writes ``tools/tadabur/substitution_sizing/words.jsonl.gz`` and its
``provenance.json``. ``report`` reads the words and writes
``docs/substitution-sizing.{json,md}``. Only base and h448 are read; no confirm set is opened.

Each word row holds the kept grade's directed consonant mismatches (``pairs``), its tashkeel
errors split into the six haraka swaps and drops, and the eligible mushaf fatha/damma/kasra
slots (the final consonant's row leaves ayah-final words, waqf words and the item's last graded
word; و ا ء ي rows stay). Rates and the paired surah-clustered difference are the #348 readout's
shared functions.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from tadabur import look_mistake_frame as lmf
from tadabur.tlog_index import read_jsonl, repo_relative, sha256_file, write_json
from tadabur.truth_sites import CONSONANTS, HARAKA_CHARS, TARGET_PAIRS
from training import lineage, word_flags
from training import muraja_policy as mp
from training.acceptance_stats import Resample, lower_bound, upper_bound
from training.confidence_dial_fresh import LOOK_PATH, QURAN_DB, read_manifest
from training.site_outcomes import MARK_NAMES

ROOT = Path(__file__).resolve().parents[2]
DIAL = Path(__file__).resolve().parent / "confidence_dial"
MANIFEST_PATHS = {model: DIAL / model / "manifest.json.gz" for model in ("base", "h448")}

MANIFEST_SHA256 = {
    "base": "99667a7d6b3046f98ef7250e45b5044338308cce69f36740f5023bcd9627b906",
    "h448": "5c4dcd4379fbe468b99f1c6ff35aaa434b7e40cc4eeb6fc24158cea95b167ddb",
}
QURAN_DB_SHA256 = "5ce204f349deb4484a9fd04fa35ac020965a7af77705ecad8de7b2514c357c56"
REGRESSION_COMMIT = mp.CURRENT_COMMIT
PIN_COMMIT = mp.SUKUN_COMMIT
SEED = "clean-tlog-substitution-sizing-2026-12"
REPLICATES = 10_000
CONFIRM_SCALE = math.sqrt(2828 / 5428)
MARGIN_FACTOR = 3.6
MIN_DISCORDANT = 10
BASE_REVISION = "01a1ef9fbe40d144ef845101e89ff924aed3fef5"

OUT_DIR = Path(__file__).resolve().parent / "substitution_sizing"
WORDS_PATH = OUT_DIR / "words.jsonl.gz"
REPORT_JSON_PATH = ROOT / "docs" / "substitution-sizing.json"
REPORT_MD_PATH = ROOT / "docs" / "substitution-sizing.md"

SCORINGS = (mp.STRICT, mp.SHIPPED_DEFAULT)
HARAKAS = ("fatha", "damma", "kasra")
HARAKA_BY_CHAR = {HARAKA_CHARS[name]: name for name in HARAKAS}
#: Rows a word's final consonant is looked for before: only madd or ghunna markers.
MADD_GHUNNA_MARKERS = frozenset("اۥۦں۾")
CONSONANT_CAUSES = frozenset({
    word_flags.SOFT_PAIR, word_flags.TARGET_PAIR, word_flags.OTHER_CONSONANT,
    word_flags.SHADDAH_CAUSE,
})
CHUNK = 400


def _directed_pairs() -> tuple[tuple[str, str], ...]:
    pairs = set()
    for label in TARGET_PAIRS:
        first, second = label.split("↔")
        pairs.add((first, second))
        pairs.add((second, first))
    return tuple(sorted(pairs))


DIRECTED_PAIRS = _directed_pairs()
SWAPS = tuple((a, b) for a in HARAKAS for b in HARAKAS if a != b)


def require_inputs(manifests: Mapping[str, Path], quran_db: Path = QURAN_DB) -> None:
    """Refuse any manifest or database other than the committed, allowlisted files."""
    if set(manifests) != set(MANIFEST_PATHS):
        raise ValueError(f"inputs must be base and h448 only: got {sorted(manifests)}")
    for model, path in manifests.items():
        expected = MANIFEST_PATHS[model]
        if Path(path).resolve() != expected.resolve():
            raise ValueError(f"{model} manifest must be {expected}, got {path}")
        digest = sha256_file(Path(path))
        if digest != MANIFEST_SHA256[model]:
            raise ValueError(f"{path} has sha256 {digest}, not the pinned {MANIFEST_SHA256[model]}")
    database = Path(quran_db)
    if database.resolve() != Path(QURAN_DB).resolve():
        raise ValueError(f"quran.db must be {QURAN_DB}, got {database}")
    digest = sha256_file(database)
    if digest != QURAN_DB_SHA256:
        raise ValueError(f"{database} has sha256 {digest}, not the pinned {QURAN_DB_SHA256}")


def require_commit(commit: str) -> str:
    """Accept only the frame regression commit or the grading pin."""
    if commit not in (REGRESSION_COMMIT, PIN_COMMIT):
        raise ValueError(f"Muraja commit {commit!r} is not the regression or pin commit")
    return commit


# --- one word's row -----------------------------------------------------------------------------
def _mark_name(value: str | None) -> str | None:
    return None if value is None else MARK_NAMES.get(value, value)


def _letters_of(word: str) -> dict[str, int]:
    counts = Counter(char for char in word if char in CONSONANTS)
    return {char: int(count) for char, count in counts.items()}


def _final_consonant_row(rows: Sequence[str]) -> int | None:
    """The last row that is not only madd or ghunna markers."""
    for index in range(len(rows) - 1, -1, -1):
        row = rows[index]
        if row and any(char not in MADD_GHUNNA_MARKERS for char in row):
            return index
    return None


def _slots(rows: Sequence[str], *, exempt_final: bool) -> dict[str, int]:
    slots = {mark: 0 for mark in HARAKAS}
    for row in rows:
        if row and row[-1] in HARAKA_BY_CHAR:
            slots[HARAKA_BY_CHAR[row[-1]]] += 1
    if exempt_final:
        final = _final_consonant_row(rows)
        if final is not None and rows[final][-1] in HARAKA_BY_CHAR:
            slots[HARAKA_BY_CHAR[rows[final][-1]]] -= 1
    return slots


def _has_waqf_sign(printed: str) -> bool:
    return any("\u06d6" <= char <= "\u06db" for char in printed)


def _pairs(errors: Sequence[Mapping]) -> list[list[str]]:
    found = {
        (error["kind"]["expected"], error["kind"]["heard"])
        for error in errors if error["kind"]["type"] == "mismatch"
    }
    return [[expected, heard] for expected, heard in sorted(found)]


def _tashkeel_parts(errors: Sequence[Mapping]) -> tuple[int, list[list], list[list]]:
    count = 0
    swaps: dict[int, tuple[str, str]] = {}
    drops: dict[int, str] = {}
    for error in errors:
        kind = error["kind"]
        if kind["type"] != "tashkeel":
            continue
        count += 1
        expected = _mark_name(kind.get("expected"))
        if expected not in HARAKAS:
            continue
        group = int(error["group_index"])
        heard = kind.get("heard")
        if heard is None:
            drops[group] = expected
            continue
        heard_name = _mark_name(heard)
        if heard_name in HARAKAS and heard_name != expected:
            swaps[group] = (expected, heard_name)
    return (count,
            [[expected, heard, group] for group, (expected, heard) in sorted(swaps.items())],
            [[expected, group] for group, expected in sorted(drops.items())])


def item_rows(item: Mapping, result: Mapping, scoring: mp.Scoring, *,
              phonemes: Sequence[str], rows_of: Callable[[int], Sequence[str]],
              printed_of: Callable[[int], str]) -> list[dict]:
    """One row per margin word, ascending, for one item under one scoring."""
    kept = {grade["word"]: grade for grade in result["final"]}
    words = sorted(int(raw) for raw in item["margins"])
    last_graded = max(
        (word for word in words
         if word in kept and kept[word]["quality"] != mp.PENDING), default=None)
    rows = []
    for word in words:
        grade = kept.get(word)
        graded = grade is not None and grade["quality"] != mp.PENDING
        reference = phonemes[word - 1]
        row = {
            "key": str(item["key"]), "surah": int(item["surah"]), "word": word,
            "gating": bool(item.get("gating")), "graded": graded,
            "flagged": False, "causes": [], "pairs": [],
            "letters": _letters_of(reference), "tashkeel": 0,
            "swaps": [], "drops": [],
            "slots": {mark: 0 for mark in HARAKAS},
        }
        if graded:
            shown = mp.displayed(grade["quality"], scoring)
            flagged = shown != mp.CORRECT
            rows_for_word = list(rows_of(word))
            causes: list[str] = []
            if flagged:
                flag = word_flags.flag(
                    mp.SiteGrade(mp.FLAGGED, shown, tuple(grade["errors"])),
                    reference, rows=rows_for_word)
                causes = list(flag.causes)
            errors = grade["errors"]
            tashkeel_count, swaps, drops = _tashkeel_parts(errors)
            exempt_final = (
                word == len(phonemes)
                or _has_waqf_sign(printed_of(word))
                or word == last_graded
            )
            row.update({
                "flagged": flagged,
                "causes": causes,
                "pairs": _pairs(errors),
                "tashkeel": tashkeel_count,
                "swaps": swaps,
                "drops": drops,
                "slots": _slots(rows_for_word, exempt_final=exempt_final),
            })
        rows.append(row)
    return rows


def lists_tashkeel_on_consonant_flagged(rows: Sequence[Mapping]) -> bool:
    """Whether some consonant-flagged word lists a tashkeel error."""
    return any(
        row.get("tashkeel", 0) > 0
        and any(cause in CONSONANT_CAUSES for cause in row.get("causes", ()))
        for row in rows
    )


# --- replay -------------------------------------------------------------------------------------
def _replay(manifest: Mapping, *, harness: mp.Harness, text: mp.MurajaText,
            workers: int) -> dict[str, list[dict]]:
    entries = manifest["items"]
    out: dict[str, list[dict]] = {scoring.name: [] for scoring in SCORINGS}
    phoneme_cache: dict[tuple[int, int], list[str]] = {}
    for offset in range(0, len(entries), CHUNK):
        chunk = entries[offset:offset + CHUNK]
        requests = lmf._requests({"items": chunk}, scorings=SCORINGS)
        _, results = harness.run(requests, workers=workers)
        if len(results) != len(SCORINGS) * len(requests):
            raise ValueError(
                f"the harness gave {len(results)} results for "
                f"{len(SCORINGS) * len(requests)} item/scoring runs")
        by_engine = {(result["item"], result["scoring"]): result for result in results}
        for entry in chunk:
            key = str(entry["key"])
            surah, ayah = int(entry["surah"]), int(entry["ayah"])
            if (surah, ayah) not in phoneme_cache:
                phoneme_cache[(surah, ayah)] = text.phonemes(surah, ayah).split(" ")
            phonemes = phoneme_cache[(surah, ayah)]
            rows_of = partial(text.word_rows, surah, ayah)
            printed_of = partial(text.printed, surah, ayah)
            for scoring in SCORINGS:
                result = by_engine.get((key, scoring.engine_name))
                if result is None:
                    raise ValueError(f"no harness result for {key} under {scoring.name}")
                out[scoring.name].extend(item_rows(
                    entry, result, scoring, phonemes=phonemes,
                    rows_of=rows_of, printed_of=printed_of))
    return out


def replay(manifest: Mapping, *, harness: mp.Harness,
           text: mp.MurajaText) -> dict[str, list[dict]]:
    """Every margin word of ``manifest`` under strict and shipped_default, from one replay."""
    return _replay(manifest, harness=harness, text=text, workers=mp.HARNESS_WORKERS)


def check_against_frame(rows: Sequence[Mapping], frame: Sequence[Mapping], model: str) -> None:
    """Refuse unless ``rows`` give their items the frame's strict grades for ``model``."""
    if model not in ("base", "h448"):
        raise ValueError(f"no frame column for model {model!r}")
    items = {str(row["key"]) for row in rows}
    in_frame = {(str(row["key"]), int(row["word"])): row[model]
                for row in frame if str(row["key"]) in items}
    in_rows = {(str(row["key"]), int(row["word"])): row for row in rows}
    if set(in_frame) != set(in_rows):
        missing = sorted(set(in_frame) - set(in_rows))[:3]
        extra = sorted(set(in_rows) - set(in_frame))[:3]
        raise ValueError(f"frame/rows word sets differ for {model}: "
                         f"frame-only {missing}, rows-only {extra}")
    for key, row in in_rows.items():
        expected = in_frame[key]
        got = (bool(row["graded"]), bool(row["flagged"]), list(row["causes"]))
        want = (bool(expected["graded"]), bool(expected["flagged"]),
                list(expected["causes"]))
        if got != want:
            raise ValueError(f"{key} differs from the frame for {model}: "
                             f"rows {got}, frame {want}")


# --- words file ---------------------------------------------------------------------------------
def write_words(rows: Sequence[Mapping], path: Path = WORDS_PATH) -> Path:
    """Write the words as deterministic gzip JSONL (UTF-8, sorted keys, ``mtime=0``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0, compresslevel=9) as out:
        out.write(body.encode("utf-8"))
    path.write_bytes(buffer.getvalue())
    return path


def read_words(path: Path = WORDS_PATH) -> list[dict]:
    """The committed per-word rows, sorted by ``(key, word)`` within model and scoring."""
    with gzip.open(Path(path), "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# --- rates and units ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Unit:
    """One rate's event and denominator rule over word rows."""

    kind: str
    expected: str | None = None
    heard: str | None = None
    shown: bool = False


def pair_unit(expected: str, heard: str, *, shown: bool = False) -> Unit:
    """Directed consonant pair, per graded word holding ``expected``."""
    return Unit("pair", expected, heard, shown)


def swap_unit(expected: str, heard: str) -> Unit:
    """One haraka swap, per slot of ``expected``."""
    return Unit("swap", expected, heard)


POOLED_SWAPS = Unit("pooled_swaps")


def _drop_unit(expected: str) -> Unit:
    return Unit("drop", expected)


def _row_contributions(row: Mapping, unit: Unit) -> tuple[int, int, tuple]:
    """(events, denominator, event identities) for one row under ``unit``."""
    if not row.get("graded"):
        return 0, 0, ()
    if unit.kind == "pair":
        denominator = int(bool(row.get("letters", {}).get(unit.expected, 0)))
        if unit.shown and not row.get("flagged"):
            return 0, denominator, ()
        hit = any(pair[0] == unit.expected and pair[1] == unit.heard
                  for pair in row.get("pairs", ()))
        identity = ((row["key"], int(row["word"])),) if hit else ()
        return int(hit), denominator, identity
    slots = row.get("slots", {})
    if unit.kind == "swap":
        denominator = int(slots.get(unit.expected, 0))
        groups = {int(swap[2]) for swap in row.get("swaps", ())
                  if swap[0] == unit.expected and swap[1] == unit.heard}
    elif unit.kind == "pooled_swaps":
        denominator = sum(int(slots.get(mark, 0)) for mark in HARAKAS)
        groups = {int(swap[2]) for swap in row.get("swaps", ())}
    elif unit.kind == "drop":
        denominator = int(slots.get(unit.expected, 0))
        groups = {int(drop[1]) for drop in row.get("drops", ())
                  if drop[0] == unit.expected}
    else:
        raise ValueError(f"unknown unit kind {unit.kind!r}")
    identities = tuple((row["key"], int(row["word"]), group) for group in groups)
    return len(groups), denominator, identities


def rate(rows: Sequence[Mapping], unit: Unit) -> dict:
    """Events per 1,000 opportunities, with ``None`` (not zero) without a denominator."""
    events: set = set()
    denominator = 0
    for row in rows:
        _, denom, identities = _row_contributions(row, unit)
        denominator += denom
        events.update(identities)
    per_1000 = None if denominator == 0 else len(events) / denominator * 1000
    return {"events": len(events), "denominator": denominator, "per_1000": per_1000}


SEED_INT = int.from_bytes(hashlib.sha256(SEED.encode("utf-8")).digest()[:8], "big")


def _event_set(rows: Sequence[Mapping], unit: Unit) -> set:
    events: set = set()
    for row in rows:
        _, _, identities = _row_contributions(row, unit)
        events.update(identities)
    return events


def paired_difference(base: Sequence[Mapping], h448: Sequence[Mapping], unit: Unit, *,
                      replicates: int = REPLICATES) -> dict:
    """h448 − base per 1,000, each over its own graded rows, one shared surah bootstrap draw."""
    base_rate = rate(base, unit)
    h448_rate = rate(h448, unit)
    if base_rate["denominator"] == 0 or h448_rate["denominator"] == 0:
        return {"point": None, "lower": None, "upper": None, "se": None, "discordant": 0}
    discordant = len(_event_set(base, unit) ^ _event_set(h448, unit))
    point = float(h448_rate["per_1000"] - base_rate["per_1000"])

    def indexed(rows: Sequence[Mapping]) -> dict[tuple[str, int], Mapping]:
        return {(str(row["key"]), int(row["word"])): row for row in rows}

    left, right = indexed(base), indexed(h448)
    keys = sorted(set(left) | set(right))
    clusters: list[int] = []
    base_num, base_den, h448_num, h448_den = [], [], [], []
    for key in keys:
        base_row, h448_row = left.get(key), right.get(key)
        anchor = base_row if base_row is not None else h448_row
        clusters.append(int(anchor["surah"]))
        for row, num, den in ((base_row, base_num, base_den),
                              (h448_row, h448_num, h448_den)):
            if row is None:
                num.append(0.0)
                den.append(0.0)
            else:
                count, denom, _ = _row_contributions(row, unit)
                num.append(float(count))
                den.append(float(denom))
    resample = Resample.by_cluster(clusters, replicates=replicates, seed=SEED_INT)
    gap = 1000 * (resample.ratios(np.array(h448_num), np.array(h448_den))
                  - resample.ratios(np.array(base_num), np.array(base_den)))
    return {
        "point": point,
        "lower": float(lower_bound(gap)),
        "upper": float(upper_bound(gap)),
        "se": float(np.std(gap, ddof=1)),
        "discordant": discordant,
    }


def project_se(se: float | None) -> float | None:
    """The paired look SE scaled to confirm.1 by the gating-row ratio."""
    return None if se is None else se * CONFIRM_SCALE


def margin(se_confirm: float | None) -> float | None:
    """The guard margin: 3.6 paired SEs."""
    return None if se_confirm is None else MARGIN_FACTOR * se_confirm


def is_demoted(m: float | None, h448_rate: float | None, discordant: int) -> bool:
    """Reported-only when the margin exceeds h448's rate or fewer than ten units differ."""
    if m is None or h448_rate is None:
        return True
    return bool(m > h448_rate or discordant < MIN_DISCORDANT)


# --- build and report ---------------------------------------------------------------------------
def _write_provenance(out_dir: Path) -> Path:
    h448 = json.loads((DIAL / "h448" / "provenance.json").read_text(encoding="utf-8"))
    h448_parent = h448["parents"][0]
    slices = [
        {"role": "fresh.look", "rows": len(read_jsonl(LOOK_PATH))},
        {"path": repo_relative(LOOK_PATH, ROOT), "sha256": sha256_file(LOOK_PATH)},
    ]
    return lineage.write_provenance(
        out_dir, kind="label",
        parents=[lineage.base_parent(BASE_REVISION), h448_parent],
        data_slices=slices,
        label_files=[MANIFEST_PATHS["base"], MANIFEST_PATHS["h448"]],
        source="tlog", repo=ROOT,
    )


def build(out_dir: Path = OUT_DIR, quran_db: Path = QURAN_DB) -> Path:
    """Replay both manifests at the pin and write words.jsonl.gz and provenance.json."""
    require_inputs(MANIFEST_PATHS, quran_db)
    require_commit(PIN_COMMIT)
    manifests = {model: read_manifest(path) for model, path in MANIFEST_PATHS.items()}
    harness = mp.require_harness(PIN_COMMIT)
    workers = max(1, mp.HARNESS_WORKERS // 2)

    def one_model(model: str) -> tuple[str, dict[str, list[dict]]]:
        return model, _replay(manifests[model], harness=harness,
                              text=mp.MurajaText(quran_db), workers=workers)

    with ThreadPoolExecutor(2) as pool:
        replayed = dict(pool.map(one_model, ("base", "h448")))
    rows = []
    for model in ("base", "h448"):
        for scoring in SCORINGS:
            for row in replayed[model][scoring.name]:
                rows.append({**row, "model": model, "scoring": scoring.name})
    rows.sort(key=lambda row: (row["model"], row["scoring"], row["key"], row["word"]))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_words(rows, out_dir / "words.jsonl.gz")
    _write_provenance(out_dir)
    return out_dir / "words.jsonl.gz"


def _select(words: Sequence[Mapping], model: str, scoring: str, population: str) -> list[dict]:
    return [row for row in words
            if row["model"] == model and row["scoring"] == scoring
            and (population == "frame" or row["gating"])]


def _cell(rows: Sequence[Mapping]) -> dict:
    return {
        "word_level": {
            "words": len(rows),
            "graded": sum(bool(row["graded"]) for row in rows),
            "shown_not_correct": sum(bool(row["flagged"]) for row in rows),
        },
        "pairs": {f"{a}→{b}": rate(rows, pair_unit(a, b)) for a, b in DIRECTED_PAIRS},
        "pairs_shown": {f"{a}→{b}": rate(rows, pair_unit(a, b, shown=True))
                        for a, b in DIRECTED_PAIRS},
        "swaps": {f"{a}→{b}": rate(rows, swap_unit(a, b)) for a, b in SWAPS},
        "pooled_swaps": rate(rows, POOLED_SWAPS),
        "drops": {mark: rate(rows, _drop_unit(mark)) for mark in HARAKAS},
    }


def _guard(words: Sequence[Mapping], population: str, name: str, unit: Unit) -> dict:
    base = _select(words, "base", "strict", population)
    h448 = _select(words, "h448", "strict", population)
    difference = paired_difference(base, h448, unit)
    h448_rate = rate(h448, unit)["per_1000"]
    se_look = difference["se"]
    se_confirm = project_se(se_look)
    m = margin(se_confirm)
    return {
        "difference": difference,
        "h448_rate": h448_rate,
        "discordant": difference["discordant"],
        "se_look": se_look,
        "se_confirm": se_confirm,
        "m": m,
        "demoted": is_demoted(m, h448_rate, difference["discordant"]),
    }


def _tashkeel_at_regression() -> bool:
    manifest = read_manifest(MANIFEST_PATHS["base"])
    sliced = {**manifest, "items": manifest["items"][::160]}
    rows = replay(sliced, harness=mp.require_harness(REGRESSION_COMMIT),
                  text=mp.MurajaText(QURAN_DB))["strict"]
    return lists_tashkeel_on_consonant_flagged(rows)


def report(words_path: Path = WORDS_PATH, json_path: Path = REPORT_JSON_PATH,
           md_path: Path = REPORT_MD_PATH) -> dict:
    """Read the words and write the machine-readable and Markdown reports."""
    require_inputs(MANIFEST_PATHS, QURAN_DB)
    require_commit(PIN_COMMIT)
    require_commit(REGRESSION_COMMIT)
    words = read_words(words_path)
    pin_listed = lists_tashkeel_on_consonant_flagged(
        [row for row in words if row["model"] == "base" and row["scoring"] == "strict"])
    regression_listed = _tashkeel_at_regression()
    populations = {}
    for population in ("gating", "frame"):
        populations[population] = {
            "models": {
                model: {
                    scoring.name: _cell(_select(words, model, scoring.name, population))
                    for scoring in SCORINGS
                }
                for model in ("base", "h448")
            },
            "guards": {
                "G8": _guard(words, population, "G8", pair_unit("ط", "ق")),
                "G9": _guard(words, population, "G9", POOLED_SWAPS),
            },
        }
    record = {
        "seed": SEED,
        "replicates": REPLICATES,
        "pin_commit": PIN_COMMIT,
        "regression_commit": REGRESSION_COMMIT,
        "confirm_scale": CONFIRM_SCALE,
        "margin_factor": MARGIN_FACTOR,
        "min_discordant": MIN_DISCORDANT,
        "tashkeel_listed_on_consonant_flagged": {
            PIN_COMMIT: pin_listed, REGRESSION_COMMIT: regression_listed,
        },
        "populations": populations,
    }
    write_json(record, Path(json_path))
    Path(md_path).write_text(_markdown(record), encoding="utf-8")
    return record


def _number(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _interval(difference: Mapping) -> str:
    if difference["point"] is None:
        return "n/a"
    return (f"{_number(difference['point'])} "
            f"[{_number(difference['lower'])}, {_number(difference['upper'])}]")


def _markdown(record: Mapping) -> str:
    lines = [
        "# Substitution sizing on fresh.look (#345 input)",
        "",
        "Generated by `python -m tadabur.substitution_sizing report`; do not edit by hand. "
        "The machine-readable report is [`substitution-sizing.json`](substitution-sizing.json).",
        "",
        "Base and h448 only, on the committed fresh.look manifests, replayed through Muraja at "
        f"the pin `{record['pin_commit']}` (model sukun off) under strict and shipped_default. "
        f"The frame regression commit is `{record['regression_commit']}`. "
        f"Paired surah-clustered bootstrap: B = {record['replicates']}, seed `{record['seed']}`.",
        "",
        f"Tashkeel errors on consonant-flagged words are listed by the kept grade at both "
        f"commits: {record['tashkeel_listed_on_consonant_flagged']}. Slots count every "
        "phoneme_groups row ending in fatha/damma/kasra; the final consonant row leaves "
        "ayah-final words, words with a waqf sign and each item's last graded word; و ا ء ي "
        "rows stay. A heard sukun and a mushaf-sukun expected mark are neither swaps nor drops.",
        "",
        "## Guards",
        "",
        "| population | guard | unit | h448 rate /1k | h448 − base [95%] | SE look | "
        "SE confirm.1 | margin m | discordant | demoted |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---|",
    ]
    units = {"G8": "ط→ق per 1k graded words holding ط",
             "G9": "six swaps per 1k eligible slots"}
    for population in ("gating", "frame"):
        for guard in ("G8", "G9"):
            entry = record["populations"][population]["guards"][guard]
            lines.append(
                f"| {population} | {guard} | {units[guard]} | "
                f"{_number(entry['h448_rate'])} | {_interval(entry['difference'])} | "
                f"{_number(entry['se_look'])} | {_number(entry['se_confirm'])} | "
                f"{_number(entry['m'])} | {entry['discordant']} | "
                f"{'yes' if entry['demoted'] else 'no'} |")
    lines += [
        "",
        "## Directed consonant pairs (per 1,000 graded words holding the mushaf letter)",
        "",
        "| population | model | scoring | pair | events | denominator | per 1k | shown events | shown per 1k |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for population in ("gating", "frame"):
        for model in ("base", "h448"):
            for scoring in ("strict", "shipped_default"):
                cell = record["populations"][population]["models"][model][scoring]
                for a, b in DIRECTED_PAIRS:
                    key = f"{a}→{b}"
                    plain, shown = cell["pairs"][key], cell["pairs_shown"][key]
                    lines.append(
                        f"| {population} | {model} | {scoring} | {key} | {plain['events']} | "
                        f"{plain['denominator']} | {_number(plain['per_1000'])} | "
                        f"{shown['events']} | {_number(shown['per_1000'])} |")
    lines += [
        "",
        "## Haraka swaps and drops (per 1,000 slots of the expected mark)",
        "",
        "| population | model | scoring | swap | events | denominator | per 1k |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for population in ("gating", "frame"):
        for model in ("base", "h448"):
            for scoring in ("strict", "shipped_default"):
                cell = record["populations"][population]["models"][model][scoring]
                for a, b in SWAPS:
                    key = f"{a}→{b}"
                    stats = cell["swaps"][key]
                    lines.append(
                        f"| {population} | {model} | {scoring} | {key} | {stats['events']} | "
                        f"{stats['denominator']} | {_number(stats['per_1000'])} |")
                pooled = cell["pooled_swaps"]
                lines.append(
                    f"| {population} | {model} | {scoring} | pooled six | {pooled['events']} | "
                    f"{pooled['denominator']} | {_number(pooled['per_1000'])} |")
                for mark in HARAKAS:
                    stats = cell["drops"][mark]
                    lines.append(
                        f"| {population} | {model} | {scoring} | dropped {mark} | "
                        f"{stats['events']} | {stats['denominator']} | {_number(stats['per_1000'])} |")
    lines += [
        "",
        "## Word-level shown counts",
        "",
        "| population | model | scoring | margin words | graded | shown not correct |",
        "|---|---|---|---:|---:|---:|",
    ]
    for population in ("gating", "frame"):
        for model in ("base", "h448"):
            for scoring in ("strict", "shipped_default"):
                cell = record["populations"][population]["models"][model][scoring]
                counts = cell["word_level"]
                lines.append(
                    f"| {population} | {model} | {scoring} | {counts['words']} | "
                    f"{counts['graded']} | {counts['shown_not_correct']} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tadabur.substitution_sizing",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="replay both manifests at the pin and write the words")
    commands.add_parser("report", help="write docs/substitution-sizing.{json,md}")
    args = parser.parse_args(argv)
    if args.command == "build":
        path = build()
        print(f"words -> {path}", flush=True)
    else:
        record = report()
        print(f"report -> {REPORT_JSON_PATH}, {REPORT_MD_PATH} "
              f"({sum(1 for _ in record['populations'])} populations)", flush=True)


if __name__ == "__main__":
    main()
