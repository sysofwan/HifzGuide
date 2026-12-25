"""Sizing X2's base − h448 gap on fresh.look gating (#348).

Only base and h448 are read, from their committed fresh.look dial manifests. The text prior
is :mod:`training.x2_text_prior`'s committed artifact. No arm output and no sealed
fresh.confirm slice is opened; fresh.confirm.1 contributes only its registered gating-row
count from ``tools/tadabur/tlog/fresh/meta.json``.

The rule is :mod:`training.minimal_pairs`'s own: every vowel-bearing reference word of an
ambiguous-skeleton item is one word for every model, and an unreached word scores as wrong.
Both-reached and own-reached accuracies and coverage are reported beside it.

Usage (from ``tools/``)::

    python -m training.x2_sizing report
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import NormalDist

import numpy as np

from tadabur.tlog_index import repo_relative, sha256_file
from tadabur.truth_panel import UnphraseableRow
from training import verdict_stats, x2_text_prior
from training.confidence_dial_fresh import QURAN_DB, read_manifest
from training.decoding import committed_text
from training.minimal_pairs import TextPriors, decoded_words, reference_sites

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools"
MANIFEST_PATHS = {
    model: TOOLS / "tadabur" / "confidence_dial" / model / "manifest.json.gz"
    for model in ("base", "h448")
}
FRESH_META = TOOLS / "tadabur" / "tlog" / "fresh" / "meta.json"
FREEZE = REPO / "docs" / "clean-tlog-freeze.json"
REPORT_JSON = REPO / "docs" / "x2-sizing.json"
REPORT_MD = REPO / "docs" / "x2-sizing.md"

FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
CEILING_PTS = 1.0

ASSUMPTIONS = [
    "A candidate closing a share f of the gap has a mean candidate-minus-h448 gap on "
    "fresh.confirm.1 of f * look_gap: the teacher's base-h448 gap transfers from "
    "fresh.look to fresh.confirm.1, and the plug-in column uses that mean with no "
    "look-gap sampling uncertainty.",
    "The with_look_uncertainty column adds f^2 * SE_look^2 to SE_confirm^2, assuming the "
    "look gap's sampling error and the confirm.1 candidate-minus-h448 sampling error are "
    "independent.",
    "One candidate-minus-h448 paired SE is used for every closure share f: the base-h448 "
    "paired SE, scaled from fresh.look's registered gating rows to fresh.confirm.1's by "
    "sqrt(look / confirm). A closure share fixes a mean, not the paired variance, so this "
    "scaled teacher SE is a common proxy, not a bound: it need not be conservative below "
    "full closure or exact at it.",
    "X2 breaches when candidate - h448 exceeds +1.0 pt on the point (pre-registration "
    "5.3).",
    "The ratio statistic is approximated by a normal distribution; the bootstrap check "
    "at full closure re-centres the look replicates and shrinks them by the SE scale.",
    "fresh.confirm.1's own file is sealed and never read; only its registered gating-row "
    "count in tools/tadabur/tlog/fresh/meta.json enters the projection.",
    "The text prior is built from the whole-ayah references of the labelled "
    "tlog.training.v2 rows; ayah labels are not the trained windows' word spans, and "
    "unlabelled rows and unphraseable ayat add nothing.",
]


# --- rebuilding the look references -----------------------------------------------------------


def _connect_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)


def quran_window_reference(quran_db: Path = QURAN_DB
                           ) -> Callable[[Mapping], tuple[str, list[int]]]:
    """A reference provider for a look item from ``quran.db``'s committed word map.

    An item records its first phoneme word and its printed-word count (the margins' length),
    not the ident window. The window is the unique consecutive span of that many printed
    words whose phoneme words start at ``start_word`` and span that many words -- the
    parity the carve required. A non-unique or absent window refuses the item.
    """
    from tadabur.truth_panel import reference_from_ident

    connection = _connect_ro(quran_db)
    cache: dict[tuple[int, int], dict[int, list[int]]] = {}

    def word_map(surah: int, ayah: int) -> dict[int, list[int]]:
        key = (surah, ayah)
        if key not in cache:
            mapping: dict[int, list[int]] = defaultdict(list)
            for text_word, phoneme_word in connection.execute(
                "SELECT text_word, phoneme_word FROM word_map "
                "WHERE surah=? AND ayah=? ORDER BY text_word",
                key,
            ):
                mapping[int(text_word)].append(int(phoneme_word))
            cache[key] = dict(mapping)
        return cache[key]

    def window_reference(item: Mapping) -> tuple[str, list[int]]:
        surah, ayah = int(item["surah"]), int(item["ayah"])
        start_word = int(item["start_word"])
        count = len(item["margins"])
        mapping = word_map(surah, ayah)
        last = max(mapping) if mapping else 0
        candidates = []
        for word_from in range(1, last - count + 2):
            phonemes = [
                phoneme_word
                for text_word in range(word_from, word_from + count)
                for phoneme_word in mapping.get(text_word, ())
            ]
            if not phonemes:
                continue
            if (min(phonemes) == start_word
                    and max(phonemes) - min(phonemes) + 1 == count):
                candidates.append(word_from)
        if len(candidates) != 1:
            raise ValueError(
                f"item {item['key']}: {len(candidates)} printed-word windows of {count} "
                f"words fit start word {start_word}"
            )
        word_from = candidates[0]
        reference, offsets, _tanween = reference_from_ident({
            "assigned_label": f"{surah}:{ayah}",
            "word_from": word_from,
            "word_to": word_from + count - 1,
            "straddles": False,
        })
        return reference, offsets

    return window_reference


def look_references(
    items: Sequence[Mapping],
    window_reference: Callable[[Mapping], tuple[str, list[int]]],
) -> dict[str, tuple[str, list[int]]]:
    """Each gating item's rebuilt reference and offsets, refusing any word-count mismatch."""
    references: dict[str, tuple[str, list[int]]] = {}
    for item in items:
        if not item.get("gating"):
            continue
        reference, offsets = window_reference(item)
        if len(offsets) - 1 != len(item["margins"]):
            raise ValueError(
                f"item {item['key']}: rebuilt reference has {len(offsets) - 1} words, "
                f"margins have {len(item['margins'])}"
            )
        references[item["key"]] = (reference, offsets)
    return references


def mushaf_ambiguous_skeletons(quran_db: Path = QURAN_DB) -> set[str]:
    """Skeletons with more than one vowelization across the whole mushaf's ayah references."""
    connection = _connect_ro(quran_db)
    ayahat = connection.execute(
        "SELECT surah, ayah FROM ayahs ORDER BY surah, ayah"
    ).fetchall()
    vowelizations: dict[str, set[str]] = defaultdict(set)
    for surah, ayah in ayahat:
        label = f"{surah}:{ayah}"
        try:
            reference, offsets = x2_text_prior.whole_ayah_reference(label)
        except UnphraseableRow:
            continue
        for _, _, site in reference_sites(reference, offsets):
            vowelizations[site.skeleton].add(site.reference_vowels)
    return {sk for sk, vowels in vowelizations.items() if len(vowels) > 1}


# --- scoring ----------------------------------------------------------------------------------


def word_rows(
    manifests: Mapping[str, Sequence[Mapping]],
    references: Mapping[str, tuple[str, list[int]]],
    priors: TextPriors,
) -> list[dict]:
    """One row per vowel-bearing gating reference word, for both models' committed decodes."""
    base = {item["key"]: item for item in manifests["base"] if item.get("gating")}
    h448 = {item["key"]: item for item in manifests["h448"] if item.get("gating")}
    if set(base) != set(h448):
        only_base = sorted(set(base) - set(h448))
        only_h448 = sorted(set(h448) - set(base))
        raise ValueError(
            "base and h448 gating keys differ: "
            f"base-only {only_base[:3]}, h448-only {only_h448[:3]}"
        )
    rows: list[dict] = []
    for key in sorted(base):
        reference, offsets = references[key]
        base_pairs = decoded_words(committed_text(base[key]["checks"]), reference, offsets)
        h448_pairs = decoded_words(committed_text(h448[key]["checks"]), reference, offsets)
        if len(base_pairs) != len(h448_pairs):
            raise ValueError(f"item {key}: models decoded a different number of sites")
        for (site, base_vowels), (other, h448_vowels) in zip(
            base_pairs, h448_pairs, strict=True
        ):
            if site != other:
                raise ValueError(f"item {key}: models' site pairs disagree")
            rows.append({
                "key": key,
                "surah": int(base[key]["surah"]),
                "ayah": int(base[key].get("ayah", 0)),
                "start_word": int(base[key].get("start_word", 0)),
                "skeleton": site.skeleton,
                "reference_vowels": site.reference_vowels,
                "decoded": {"base": base_vowels, "h448": h448_vowels},
                "unigram_guess": priors.guess_unigram(site),
                "context_guess": priors.guess_context(site),
            })
    return rows


def _correct(row: Mapping, model: str) -> bool:
    return row["decoded"][model] == row["reference_vowels"]


def gap_replicates(rows: Sequence[Mapping], ambiguous: set[str]) -> np.ndarray:
    """Base − h448 in points on the ambiguous slice, one shared draw over all rows' surahs."""
    universe = sorted({row["surah"] for row in rows})
    draw = verdict_stats.SetDraw(universe)
    num_base: Counter = Counter()
    num_h448: Counter = Counter()
    den: Counter = Counter()
    for row in rows:
        if row["skeleton"] not in ambiguous:
            continue
        cluster = row["surah"]
        den[cluster] += 1
        num_base[cluster] += _correct(row, "base")
        num_h448[cluster] += _correct(row, "h448")
    return 100 * (draw.ratios(num_base, den) - draw.ratios(num_h448, den))


def _accuracy(rows: Sequence[Mapping], model: str) -> float:
    return sum(_correct(row, model) for row in rows) / len(rows)


def gap_report(rows: Sequence[Mapping], ambiguous: set[str]) -> dict:
    """The point, surah-clustered interval, SE and companion accuracies on the ambiguous set."""
    kept = [row for row in rows if row["skeleton"] in ambiguous]
    if not kept:
        raise ValueError("no ambiguous-skeleton rows to score")
    words = len(kept)
    base_accuracy = _accuracy(kept, "base")
    h448_accuracy = _accuracy(kept, "h448")

    base_reached = [row for row in kept if row["decoded"]["base"]]
    h448_reached = [row for row in kept if row["decoded"]["h448"]]
    both = [row for row in kept
            if row["decoded"]["base"] and row["decoded"]["h448"]]

    both_base = _accuracy(both, "base") if both else None
    both_h448 = _accuracy(both, "h448") if both else None
    own_base = _accuracy(base_reached, "base") if base_reached else None
    own_h448 = _accuracy(h448_reached, "h448") if h448_reached else None

    unigram_accuracy = sum(
        row["unigram_guess"] == row["reference_vowels"] for row in kept
    ) / words
    context_accuracy = sum(
        row["context_guess"] == row["reference_vowels"] for row in kept
    ) / words

    replicates = gap_replicates(rows, ambiguous)
    lower, upper = verdict_stats.bounds(replicates)
    return {
        "words": words,
        "base_accuracy": base_accuracy,
        "h448_accuracy": h448_accuracy,
        "gap_pts": 100 * (base_accuracy - h448_accuracy),
        "lower_pts": float(lower),
        "upper_pts": float(upper),
        "se_pts": float(np.std(replicates, ddof=1)),
        "coverage": {
            "base": len(base_reached) / words,
            "h448": len(h448_reached) / words,
            "both": len(both) / words,
        },
        "both_reached": {
            "words": len(both),
            "base_accuracy": both_base,
            "h448_accuracy": both_h448,
            "gap_pts": (
                None if both_base is None or both_h448 is None
                else 100 * (both_base - both_h448)
            ),
        },
        "own_reached": {
            "base_words": len(base_reached),
            "h448_words": len(h448_reached),
            "base_accuracy": own_base,
            "h448_accuracy": own_h448,
            "gap_pts": (
                None if own_base is None or own_h448 is None
                else 100 * (own_base - own_h448)
            ),
        },
        "text_prior": {
            "unigram_accuracy": unigram_accuracy,
            "context_accuracy": context_accuracy,
            "strongest_accuracy": max(unigram_accuracy, context_accuracy),
        },
    }


# --- projection onto fresh.confirm.1 ----------------------------------------------------------


def breach_chances(
    gap_pts: float,
    se_look_pts: float,
    *,
    look_gating_rows: int,
    confirm_gating_rows: int,
    ceiling_pts: float = CEILING_PTS,
) -> dict:
    """P(candidate - h448 > ceiling) for each closure share, plug-in and with look uncertainty."""
    scale = math.sqrt(look_gating_rows / confirm_gating_rows)
    se_confirm = se_look_pts * scale
    normal = NormalDist()
    chances = []
    for fraction in FRACTIONS:
        shared = fraction * gap_pts
        plug_in = 1 - normal.cdf((ceiling_pts - shared) / se_confirm)
        spread = math.sqrt(se_confirm**2 + fraction**2 * se_look_pts**2)
        with_look_uncertainty = 1 - normal.cdf((ceiling_pts - shared) / spread)
        chances.append({
            "fraction": fraction,
            "plug_in": plug_in,
            "with_look_uncertainty": with_look_uncertainty,
        })
    return {"scale": scale, "se_confirm_pts": se_confirm, "chances": chances}


def bootstrap_breach_chance(
    replicates_pts,
    gap_pts: float,
    scale: float,
    ceiling_pts: float = CEILING_PTS,
) -> float:
    """Share of look replicates, re-centred on ``gap_pts`` and shrunk by ``scale``, over ceiling."""
    values = gap_pts + (np.asarray(replicates_pts, dtype=float) - gap_pts) * scale
    return float(np.mean(values > ceiling_pts))


# --- report and readout -----------------------------------------------------------------------


def _input_record(path: Path) -> dict:
    return {
        "path": repo_relative(Path(path), REPO),
        "sha256": sha256_file(Path(path)),
    }


def require_quran_db(path: Path = QURAN_DB, freeze: Path = FREEZE) -> str:
    """Refuse ``path`` unless it is the freeze-pinned reference database; return its digest."""
    inputs = json.loads(Path(freeze).read_text(encoding="utf-8"))["inputs"]
    expected = inputs["quran_db"]["sha256"]
    digest = sha256_file(Path(path))
    if digest != expected:
        raise ValueError(f"{path} has sha256 {digest}, not the freeze's {expected}")
    return digest


def build_report() -> dict:
    """The committed sizing: exact inputs, both ambiguity sets, and the confirm.1 projection."""
    quran_db_sha256 = require_quran_db()
    base_manifest = read_manifest(MANIFEST_PATHS["base"])
    h448_manifest = read_manifest(MANIFEST_PATHS["h448"])
    artifact = x2_text_prior.read_artifact(x2_text_prior.ARTIFACT_PATH)
    prior = x2_text_prior.priors(artifact)

    references = look_references(base_manifest["items"], quran_window_reference())
    rows = word_rows(
        {"base": base_manifest["items"], "h448": h448_manifest["items"]},
        references,
        prior,
    )

    artifact_set = gap_report(rows, prior.ambiguous_skeletons)
    replicates = gap_replicates(rows, prior.ambiguous_skeletons)
    mushaf_ambiguous = mushaf_ambiguous_skeletons()
    mushaf_set = gap_report(rows, mushaf_ambiguous)

    meta = json.loads(FRESH_META.read_text(encoding="utf-8"))
    roles = meta["roles"]
    look_gating_rows = int(roles["fresh.look"]["gating"])
    confirm_gating_rows = int(roles["fresh.confirm.1"]["gating"])
    breach = breach_chances(
        artifact_set["gap_pts"],
        artifact_set["se_pts"],
        look_gating_rows=look_gating_rows,
        confirm_gating_rows=confirm_gating_rows,
    )
    projection = {
        "look_gating_rows": look_gating_rows,
        "confirm_gating_rows": confirm_gating_rows,
        "ceiling_pts": CEILING_PTS,
        "scale": breach["scale"],
        "se_confirm_pts": breach["se_confirm_pts"],
        "chances": breach["chances"],
        "bootstrap_at_full": bootstrap_breach_chance(
            replicates, artifact_set["gap_pts"], breach["scale"]
        ),
        "assumptions": list(ASSUMPTIONS),
    }

    return {
        "inputs": {
            "dial_manifest_base_look": _input_record(MANIFEST_PATHS["base"]),
            "dial_manifest_h448_look": _input_record(MANIFEST_PATHS["h448"]),
            "fresh_meta": _input_record(FRESH_META),
            "quran_db": {
                "path": repo_relative(QURAN_DB, REPO),
                "sha256": quran_db_sha256,
            },
            "text_prior_artifact": {
                **_input_record(x2_text_prior.ARTIFACT_PATH),
                "rows_sha256": artifact["rows_sha256"],
            },
        },
        "artifact": {
            "rows": artifact["rows"],
            "labelled_rows": artifact["labelled_rows"],
            "unlabelled_rows": artifact["unlabelled_rows"],
            "unphraseable_ayat": artifact["unphraseable_ayat"],
            "ambiguous_skeletons": len(artifact["ambiguous_skeletons"]),
            "mushaf_ambiguous_skeletons": len(mushaf_ambiguous),
        },
        "gap": {
            "artifact_set": artifact_set,
            "mushaf_set": mushaf_set,
        },
        "projection": projection,
    }


def _percent(fraction: float) -> str:
    return f"{100 * fraction:.0f}%"


def _gap_row(name: str, gap: Mapping) -> str:
    return (
        f"| {name} | {gap['words']:,} | {100 * gap['base_accuracy']:.2f}% | "
        f"{100 * gap['h448_accuracy']:.2f}% | {gap['gap_pts']:+.2f} | "
        f"[{gap['lower_pts']:+.2f}, {gap['upper_pts']:+.2f}] | {gap['se_pts']:.2f} |"
    )


def _reached_lines(gap: Mapping) -> list[str]:
    both, own = gap["both_reached"], gap["own_reached"]
    if both["gap_pts"] is None:
        both_line = (
            f"- Artifact set, both reached ({both['words']:,} words): "
            "gap undefined (fewer than two models reached a word)."
        )
    else:
        both_line = (
            f"- Artifact set, both reached ({both['words']:,} words): "
            f"base {100 * both['base_accuracy']:.2f}%, "
            f"h448 {100 * both['h448_accuracy']:.2f}%, "
            f"gap {both['gap_pts']:+.2f} pt."
        )
    if own["gap_pts"] is None:
        own_line = (
            f"- Artifact set, each model's own reached words: base "
            f"{own['base_words']:,} words, h448 {own['h448_words']:,}; "
            "gap undefined (one model reached no words)."
        )
    else:
        own_line = (
            f"- Artifact set, each model's own reached words: base "
            f"{own['base_words']:,} words at "
            f"{100 * own['base_accuracy']:.2f}%, h448 "
            f"{own['h448_words']:,} at "
            f"{100 * own['h448_accuracy']:.2f}%, gap "
            f"{own['gap_pts']:+.2f} pt."
        )
    return [both_line, own_line]


def render_markdown(report: Mapping) -> str:
    """The short plain-language readout of ``report``."""
    artifact = report["artifact"]
    gap = report["gap"]
    art, mush = gap["artifact_set"], gap["mushaf_set"]
    projection = report["projection"]
    unphraseable = ", ".join(artifact["unphraseable_ayat"]) or "none"
    lines = [
        "# X2 sizing: base − h448 on fresh.look gating",
        "",
        "This sizes the base teacher's gap over h448 on X2's own measure, from their committed "
        "fresh.look gating decodes and the committed text-prior artifact. No arm output was "
        "read and fresh.confirm.1's file stays sealed. It recommends no ceiling: the owner "
        "decides the ceiling.",
        "",
        "## Text-prior artifact",
        "",
        f"- tlog.training.v2 rows: {artifact['rows']:,} "
        f"({artifact['labelled_rows']:,} labelled, {artifact['unlabelled_rows']:,} unlabelled; "
        "unlabelled rows add nothing).",
        f"- Ambiguous skeletons: {artifact['ambiguous_skeletons']:,} from the training "
        f"references, {artifact['mushaf_ambiguous_skeletons']:,} across the whole mushaf.",
        f"- Unphraseable ayat (listed, add nothing): {unphraseable}.",
        "",
        "## base − h448 on fresh.look gating",
        "",
        "Unreached words score as wrong; both models are scored on the same words.",
        "",
        "| word set | words | base | h448 | gap (pt) | 95% interval | SE (pt) |",
        "|---|---:|---:|---:|---:|---|---:|",
        _gap_row("artifact ambiguous set", art),
        _gap_row("whole-mushaf ambiguous set", mush),
        f"- The two ambiguity sets select {art['words']:,} and {mush['words']:,} look "
        f"words; the gap moves by {mush['gap_pts'] - art['gap_pts']:+.2f} pt.",
        "",
        *_reached_lines(art),
        f"- Coverage on the artifact set: base {_percent(art['coverage']['base'])}, "
        f"h448 {_percent(art['coverage']['h448'])}, both {_percent(art['coverage']['both'])}.",
        f"- Text-only prior on the same artifact-set words: unigram "
        f"{100 * art['text_prior']['unigram_accuracy']:.2f}%, context "
        f"{100 * art['text_prior']['context_accuracy']:.2f}%, strongest "
        f"{100 * art['text_prior']['strongest_accuracy']:.2f}%.",
        "",
        "## Projection onto fresh.confirm.1 (X2 ceiling candidate − h448 ≤ +1.0 pt)",
        "",
        f"The confirm.1 SE is the look SE scaled by sqrt({projection['look_gating_rows']:,} / "
        f"{projection['confirm_gating_rows']:,}) = {projection['scale']:.4f}: "
        f"{projection['se_confirm_pts']:.2f} pt.",
        "",
        "| share of gap closed | breach chance (plug-in) | with look-gap uncertainty |",
        "|---|---:|---:|",
    ]
    for row in projection["chances"]:
        lines.append(
            f"| {_percent(row['fraction'])} | {100 * row['plug_in']:.1f}% | "
            f"{100 * row['with_look_uncertainty']:.1f}% |"
        )
    lines += [
        "",
        f"At 100% closure the look bootstrap gives "
        f"{100 * projection['bootstrap_at_full']:.1f}% against the plug-in "
        f"{100 * projection['chances'][-1]['plug_in']:.1f}%.",
        "",
        "## Assumptions",
        "",
    ]
    lines += [f"- {line}" for line in projection["assumptions"]]
    lines += [
        "",
        "## Recommendation",
        "",
        "No ceiling is recommended here; the owner decides.",
        "",
    ]
    return "\n".join(lines)


def write_report(report: Mapping, json_path: Path = REPORT_JSON,
                 md_path: Path = REPORT_MD) -> None:
    """Write the JSON report and the Markdown readout."""
    Path(json_path).write_text(
        json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    Path(md_path).write_text(render_markdown(report), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=["report"], default="report",
                        help="write the committed sizing JSON and readout")
    parser.add_argument("--json", type=Path, default=REPORT_JSON)
    parser.add_argument("--md", type=Path, default=REPORT_MD)
    args = parser.parse_args(argv)
    report = build_report()
    write_report(report, args.json, args.md)
    print(f"report -> {args.json}, {args.md}", flush=True)


if __name__ == "__main__":
    main()
