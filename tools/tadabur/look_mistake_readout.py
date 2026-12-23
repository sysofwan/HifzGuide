"""The look-mistake yield readout and confirmed-mistake rows (#381).

Reads the committed pilot draw and the owner's verdicts and writes the deterministic readout
(``readout.json`` and ``readout.md``) plus the confirmed mistakes as
``truth_sites/tlog_mistakes.jsonl`` rows. The five base-flagged strata form the headline; the
``none`` stratum is a miss bound reported apart. The readout records the A3 scale-up decision
from the committed power check and never performs or claims the freeze.

Usage (from ``tools/``)::

  python -m tadabur.look_mistake_readout
  python -m tadabur.look_mistake_readout --out-dir DIR --mistakes PATH --sitting-minutes 50
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from tadabur.followalong_audit.atomic import write_text_atomically
from tadabur.followalong_audit.s5_score import read_verdicts
from tadabur.look_mistake_draw import HEADLINE_STRATA
from tadabur.look_mistake_frame import DIR, NONE
from tadabur.look_mistake_power import STOP_N, STOP_P15
from tadabur.look_mistake_ui import MISTAKE_KINDS, VOCABULARY
from tadabur.nonpro_sources import TLOG
from tadabur.tlog_index import read_jsonl
from training.counterfactual_eval import wilson_interval

HARAKA_LABEL = "wrong or dropped vowel, not separable from the verdicts"
DEFAULT_MISTAKES = Path(__file__).resolve().parent / "truth_sites" / "tlog_mistakes.jsonl"
LICENSE = "CC-BY-4.0"


def _empty_cell() -> dict:
    return {"answered": 0, "correct": 0, "mistake": 0, "unclear": 0, "different_text": 0,
            "kinds": {kind: 0 for kind in MISTAKE_KINDS}}


def _count(cell: dict, answer: Mapping) -> None:
    cell["answered"] += 1
    verdict = answer["verdict"]
    if verdict == "mistake":
        cell["mistake"] += 1
        for kind in answer["kinds"]:
            if kind not in cell["kinds"]:
                raise ValueError(f"{answer['id']}: unknown mistake kind {kind!r}")
            cell["kinds"][kind] += 1
    elif verdict == "correct":
        cell["correct"] += 1
    elif verdict == "unclear":
        cell["unclear"] += 1
    elif verdict == "different text":
        cell["different_text"] += 1
    else:
        raise ValueError(f"{answer['id']}: unknown verdict {verdict!r}")


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def scale_up_decision(power: Mapping) -> dict:
    """A3's scale-up decision from the power report's numbers. Never freezes anything."""
    n = power["n"]
    p10 = power.get("p10")
    p15 = power.get("p15")
    stop = bool(power["stop"]) and n >= STOP_N and p15 is not None and p15 >= STOP_P15
    check_10 = stop and p10 is not None and p10 >= STOP_P15
    check_15 = stop and p15 is not None and p15 >= STOP_P15
    margin = 10 if check_10 else 15 if check_15 else None
    return {
        "n": n,
        "stop": stop,
        "p10": p10,
        "p15": p15,
        "bar": STOP_P15,
        "minimum_n": STOP_N,
        "check_10_passes": check_10,
        "check_15_passes": check_15,
        "g1_margin_pts": margin,
        "rule": "clean-tlog-preregistration amendment 1 A3: stop at the first block boundary "
                f"with P(15 pts) >= {STOP_P15} and n >= {STOP_N}",
        "replaces": 'the issue\'s "~60 confirmed mistakes" target',
        "extension_1_served": False,
        "extension_1_needed": not stop,
        "freeze_performed": False,
    }


def build_readout(key: Sequence[Mapping], verdicts: Mapping[str, Mapping], power: Mapping, *,
                  sitting_minutes: float | None = None) -> dict:
    """The pilot's counts, per-stratum yield, miss bound, timing, power and decision."""
    if sitting_minutes is not None and sitting_minutes <= 0:
        raise ValueError(f"sitting_minutes must be positive, not {sitting_minutes}")
    strata = {stratum: _empty_cell() for stratum in HEADLINE_STRATA}
    none_cell = {"answered": 0, "mistakes": 0}
    answered_total = 0
    for row in key:
        stratum = row["stratum"]
        if stratum not in strata and stratum != NONE:
            raise ValueError(f"{row['id']}: unknown stratum {stratum!r}")
        answer = verdicts.get(row["id"])
        if answer is None:
            continue
        answered_total += 1
        if stratum == NONE:
            none_cell["answered"] += 1
            if answer["verdict"] == "mistake":
                none_cell["mistakes"] += 1
        else:
            _count(strata[stratum], answer)

    for cell in strata.values():
        cell["yield"] = {
            "mistakes": cell["mistake"],
            "answered": cell["answered"],
            "rate": _ratio(cell["mistake"], cell["answered"]),
            "wilson95": list(wilson_interval(cell["mistake"], cell["answered"])),
        }

    headline = _empty_cell()
    for cell in strata.values():
        for field in ("answered", "correct", "mistake", "unclear", "different_text"):
            headline[field] += cell[field]
        for kind, count in cell["kinds"].items():
            headline["kinds"][kind] += count
    headline["unclear_rate"] = {
        "unclear": _ratio(headline["unclear"], headline["answered"]),
        "with_different_text": _ratio(headline["unclear"] + headline["different_text"],
                                      headline["answered"]),
    }
    haraka_by_stratum = {stratum: cell["kinds"]["haraka"] for stratum, cell in strata.items()}
    headline["haraka"] = {
        "label": HARAKA_LABEL,
        "mistakes": sum(haraka_by_stratum.values()),
        "by_stratum": haraka_by_stratum,
    }

    timing = {"sitting_minutes": sitting_minutes, "seconds_per_snip": None,
              "mistakes_per_owner_hour": None}
    if sitting_minutes is not None:
        timing["seconds_per_snip"] = (
            sitting_minutes * 60 / answered_total if answered_total else None)
        timing["mistakes_per_owner_hour"] = headline["mistake"] * 60 / sitting_minutes

    return {
        "answered": answered_total,
        "headline": headline,
        "strata": strata,
        "none": {**none_cell,
                 "wilson95": list(wilson_interval(none_cell["mistakes"], none_cell["answered"]))},
        "timing": timing,
        "power": power,
        "decision": scale_up_decision(power),
    }


def _number(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_markdown(readout: Mapping) -> str:
    """The committed readout as markdown, a pure function of the readout dict."""
    headline = readout["headline"]
    power = readout["power"]
    decision = readout["decision"]
    timing = readout["timing"]
    lines = [
        "# Look-mistake pilot readout (#381)",
        "",
        f"Answered snips: {readout['answered']}",
        "",
        "## Headline: the five base-flagged strata (none excluded)",
        "",
        f"- answered: {headline['answered']}, correct: {headline['correct']}, "
        f"mistake: {headline['mistake']}, unclear: {headline['unclear']}, "
        f"different text: {headline['different_text']}",
        "- confirmed mistakes by kind (not additive; a mistake may carry several kinds): "
        + ", ".join(f"{kind}={headline['kinds'][kind]}" for kind in MISTAKE_KINDS),
        f"- unclear rate: {_number(headline['unclear_rate']['unclear'])} "
        f"(with different text: {_number(headline['unclear_rate']['with_different_text'])})",
        "",
        "### Wrong or dropped vowels, apart",
        "",
        f"- {headline['haraka']['label']}: {headline['haraka']['mistakes']} confirmed mistakes",
        "- by stratum: " + ", ".join(
            f"{stratum}={headline['haraka']['by_stratum'][stratum]}"
            for stratum in HEADLINE_STRATA),
        "",
        "## Per-stratum yield",
        "",
        "| stratum | answered | correct | mistake | unclear | different text | yield | Wilson 95% |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for stratum in HEADLINE_STRATA:
        cell = readout["strata"][stratum]
        low, high = cell["yield"]["wilson95"]
        lines.append(
            f"| {stratum} | {cell['answered']} | {cell['correct']} | {cell['mistake']} | "
            f"{cell['unclear']} | {cell['different_text']} | {_number(cell['yield']['rate'])} | "
            f"[{low:.4f}, {high:.4f}] |")
    none = readout["none"]
    lines += [
        "",
        "## none: miss bound, outside the headline",
        "",
        f"- answered: {none['answered']}, mistakes: {none['mistakes']}, "
        f"Wilson 95% upper bound: {none['wilson95'][1]:.4f}",
        "",
        "## Timing",
        "",
    ]
    if timing["sitting_minutes"] is None:
        lines.append("Sitting time: not measured (the listening page recorded no times).")
    else:
        lines.append(
            f"Sitting time: {timing['sitting_minutes']:.1f} minutes, "
            f"{timing['seconds_per_snip']:.1f} seconds per snip, "
            f"{timing['mistakes_per_owner_hour']:.1f} mistakes per owner-hour.")
    lines += [
        "",
        "## G1 power check",
        "",
        f"- n={power['n']}, x={power['x']}, stop={'yes' if power['stop'] else 'no'}",
        f"- P(10 pts) = {_number(power.get('p10'))}, "
        f"P(15 pts) = {_number(power.get('p15'))}, bar = {decision['bar']:.2f}",
        "",
        "## Scale-up decision",
        "",
        f"- rule: {decision['rule']}",
        f"- replaces: {decision['replaces']}",
        f"- minimum n: {decision['minimum_n']}",
        f"- -10 check: {'passes' if decision['check_10_passes'] else 'fails'}",
        f"- -15 check: {'passes' if decision['check_15_passes'] else 'fails'}",
        f"- G1 margin: "
        f"{str(decision['g1_margin_pts']) + ' points' if decision['g1_margin_pts'] is not None else 'none'}",
        f"- extension_1: {'served' if decision['extension_1_served'] else 'not served'}; "
        f"{'needed' if decision['extension_1_needed'] else 'not needed'}",
    ]
    if decision["g1_margin_pts"] is not None:
        lines.append(
            f"- The freeze takes G1's -{decision['g1_margin_pts']} margin; this readout does "
            "not perform or claim the freeze.")
    else:
        lines.append("- No G1 margin is taken; this readout does not perform or claim the freeze.")
    return "\n".join(lines) + "\n"


def tlog_mistake_rows(key: Sequence[Mapping], verdicts: Mapping[str, Mapping],
                      worklist: Sequence[Mapping], snips: Sequence[Mapping]) -> list[dict]:
    """One row per confirmed mistake, sorted by id, carrying §9's provenance and no grades."""
    work_by_id = {row["id"]: row for row in worklist}
    snip_by_id = {row["id"]: row for row in snips}
    rows = []
    for key_row in sorted(key, key=lambda row: row["id"]):
        identity = key_row["id"]
        owner = verdicts.get(identity)
        if owner is None or owner["verdict"] != "mistake":
            continue
        clip = work_by_id[identity]
        snip = snip_by_id[identity]
        if snip.get("snip_source") == "whole_clip" or snip["start_sample"] is None:
            start_sample, end_sample = clip["start_sample"], clip["end_sample"]
        else:
            start_sample, end_sample = snip["start_sample"], snip["end_sample"]
        surah, ayah = (int(part) for part in clip["surah_ayah"].split(":"))
        rows.append({
            "id": identity,
            "stratum": key_row["stratum"],
            "group_key": key_row["group_key"],
            "verdict": owner["verdict"],
            "kinds": list(owner["kinds"]),
            "whole_played": owner["whole_played"],
            "audio_path": clip["audio_filename"],
            "audio_sha256": clip["audio_sha256"],
            "split": clip["split"],
            "shard_file": clip["shard_file"],
            "row": clip["row"],
            "start_sample": start_sample,
            "end_sample": end_sample,
            "surah": surah,
            "ayah": ayah,
            "word_index": clip["word_index"],
            "dataset_revision": TLOG.revision,
            "license": LICENSE,
        })
    return rows


def merge_mistake_rows(existing: Sequence[Mapping], rows: Sequence[Mapping]) -> list[dict]:
    """Merge confirmed-mistake rows by id, preserving unrelated rows and refusing conflicts."""
    merged: dict[str, dict] = {}
    for row in [*existing, *rows]:
        identity = row["id"]
        current = merged.get(identity)
        if current is not None and current != row:
            raise ValueError(f"{identity}: conflicting tlog_mistakes rows")
        merged[identity] = dict(row)
    return [merged[identity] for identity in sorted(merged)]


def _read_mistake_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tadabur.look_mistake_readout",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=DIR,
                        help="where to write readout.json and readout.md (default: the pilot dir)")
    parser.add_argument("--mistakes", type=Path, default=DEFAULT_MISTAKES,
                        help="where to write the confirmed-mistake rows")
    parser.add_argument("--sitting-minutes", type=float, default=None,
                        help="the owner's recorded sitting minutes; omit when not recorded")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    key = read_jsonl(DIR / "key.jsonl")
    verdicts = read_verdicts(DIR / "verdicts.jsonl", key, vocabulary=VOCABULARY)
    power = json.loads((DIR / "power.json").read_text(encoding="utf-8"))
    built = build_readout(key, verdicts, power, sitting_minutes=args.sitting_minutes)
    write_text_atomically(
        args.out_dir / "readout.json",
        json.dumps(built, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    write_text_atomically(args.out_dir / "readout.md", render_markdown(built))
    rows = tlog_mistake_rows(key, verdicts, read_jsonl(DIR / "worklist.jsonl"),
                             read_jsonl(DIR / "snips.jsonl"))
    merged = merge_mistake_rows(_read_mistake_rows(args.mistakes), rows)
    write_text_atomically(
        args.mistakes,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in merged))


if __name__ == "__main__":
    main()
