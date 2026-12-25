"""Serialize the clean-tlog freeze record and render its ``.md`` from the JSON bytes (#409).

``clean-tlog-freeze.json`` is the record; ``clean-tlog-freeze.md`` is a pure function of those
bytes (architect r24 §1, principal r11). The ``.md`` names the JSON with its SHA-256 in the one
line ``freeze_guard`` reads, and prints every value of the record under its signed section.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tadabur.tlog_index import write_bytes
from training import freeze_record

JSON_NAME = "clean-tlog-freeze.json"
MD_NAME = "clean-tlog-freeze.md"

#: The narrative sections the record must print, with the signed text each cites.
SECTIONS = (
    ("H1", "h1", "Prereg §5.1 and §6; fresh-slices amendment §6."),
    ("G1", "g1", "Prereg §5.2 and amendment A3."),
    ("G2", "g2", "Prereg §6 and amendment A4."),
    ("G3", "g3", "Prereg §5.2, §6 and amendment A6; owner approval 2026-12-24."),
    ("G6", "g6",
     "Prereg §5.2 G6 and §6 line 289. The signed text is silent on qdat's cluster; "
     "principal r12 §4 fixes it to the reciter."),
    ("G8", "g8", "Prereg §5.2 and §6; read from docs/substitution-sizing.json."),
    ("G9", "g9", "Prereg §5.2 and §6; read from docs/substitution-sizing.json."),
    ("X1", "x1", "Prereg §5.3 and §6."),
    ("S1", "s1", "Prereg §5.3 line 240-248 and §6; the harness engine (principal r12 §5)."),
    ("S3", "s3", "Prereg §5.3 and §6; owner approval 2026-12-24."),
    ("S4", "s4", "Prereg §5.3 and amendment A4."),
    ("A8", "a8", "Amendment 1 A8."),
    ("G7", "g7", "Prereg §5.2 G7."),
    ("flag_cause_split", "flag_cause_split", "Prereg §6 and disclosure 5."),
    ("power", "power", "Prereg §6."),
)

#: Caption for the power block (principal r14 change 2): what h4/h5 and the product mean.
POWER_CAPTION = (
    "`h4` and `h5` are the share of the base - h448 gap a candidate must close for 80% power, "
    "not probabilities.",
    "`product` covers the seven margin guards only (G1, G2, G3, G6, G8, G9, X1), assuming "
    "independence; it leaves out H1, G4, G5, X2, S3, S4 and G7.",
)

#: Fixed disclosure for the two re-recorded takes (README "The recorded takes", principal r14
#: change 4). The correction is history, not a record value.
TAKE_LOG_CORRECTION = (
    "## Take-log correction",
    "",
    'Two takes were re-recorded after the take log was written (README "The recorded takes"):',
    "",
    "- `mid_word:75:38:28` (correct): the first take is not kept; the re-recorded second take is.",
    "- `mid_word:84:5:4` (drop): the first take is not kept; the re-recorded second take is.",
    "",
    "The pre-correction log's SHA-256 was "
    "`50adf02fc7f3d549da4764ace968423395572ef30c9da971875317bbd0f4f863`; "
    "the committed log is the corrected file.",
    "",
    "Both corrections were made at the owner's request (misread takes), before any model "
    "decoded a take.",
    "",
)


def _flag_cause_split_lines(record: dict) -> list[str]:
    split, pins = record["flag_cause_split"], record["pins"]
    if "at_pin" not in split:
        raise ValueError(
            "flag_cause_split.at_pin is missing: the record needs the split at the pin")
    graded = pins["muraja_regression_commit"][:8]
    pin = pins["muraja_commit"][:8]
    at_pin = split["at_pin"]
    return [
        f"Graded at {graded}: other_consonant_only {split['other_consonant_only_share']:.1%}, "
        f"tashkeel_only {split['tashkeel_only_share']:.1%}, h448-only words "
        f"{split['h448_only_words']:,} (other_consonant_only "
        f"{split['h448_only_other_consonant_only']:,}).",
        f"Anchor at the pin {pin} (no bar reads it): {at_pin['h448_flagged_words']:,} h448 "
        f"flags, other_consonant_only {at_pin['other_consonant_only_share']:.1%}, "
        f"tashkeel_only {at_pin['tashkeel_only_share']:.1%}, h448-only words "
        f"{at_pin['h448_only_words']:,} (other_consonant_only "
        f"{at_pin['h448_only_other_consonant_only']:,}).",
        "",
    ]


def serialize(record: dict) -> bytes:
    """The canonical JSON bytes: UTF-8, sorted keys, indent 1, one newline, no NaN."""
    text = json.dumps(record, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False)
    return (text + "\n").encode("utf-8")


def _compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _h1_feasibility_line(h1: dict) -> str:
    from training import freeze_calc

    lines = freeze_calc.h1_feasibility(
        h1["se_confirm_1_projected"],
        bar_point=h1["bar_point"],
        bar_upper=h1["bar_upper"],
    )
    return (
        f"Feasibility (reported only): P(upper < {h1['bar_upper']:.2f} | "
        f"true ratio {h1['bar_point']:.2f}) = {lines['p_upper_below_1_at_0_80']:.4f}; "
        f"ratio at 85% power = {lines['ratio_at_85pct_point']:.4f}"
    )


def render_md(record_json: bytes) -> str:
    """The ``.md``, a pure function of the JSON bytes (the same bytes give the same text)."""
    digest = hashlib.sha256(record_json).hexdigest()
    record = json.loads(record_json.decode("utf-8"))
    lines = [
        "# Clean-tlog freeze record",
        "",
        f"Rendered from `docs/{JSON_NAME}`; do not edit by hand.",
        "",
        f"Record: docs/{JSON_NAME}, SHA-256 {digest}",
        "",
    ]
    for name, key, citation in SECTIONS:
        lines += [f"## {name}", "", citation, ""]
        if name == "H1":
            lines.append(_h1_feasibility_line(record["h1"]))
            lines.append("")
        elif name == "S1":
            lines.append(
                "S1's population is a word-level upper bound; the readout counts it the same way.")
            if record["s1"]["demoted"]:
                lines.append("The population is under 20 items: this ceiling is reported-only.")
            else:
                lines.append("The ceiling is enforced.")
            lines.append("")
        elif name == "G3":
            g3 = record["g3"]
            lines.append(
                "The gated values use the own-set gap and the both-graded paired SE "
                f"({g3['gap_basis']}, {g3['se3_basis']}). The SE's draw universe is the "
                "surahs both models grade only: a surah-cluster bootstrap over those surahs, "
                "not all surahs (the readout keeps the full cluster universe). Reported "
                f"both-graded lines, never gated: gap {g3['gap_pts_both_graded']:.4f} pts, "
                f"m3 {g3['m3_pts_both_graded']:.4f} pts.")
            lines.append("")
        elif name == "S3":
            s3 = record["s3"]
            lines.append(
                f"The unseen-slot count is a projection: look_count {s3['look_count']} projects "
                f"to {s3['unseen_slots']} confirm.1 slots ({s3['basis']}).")
            lines.append("")
        elif name == "flag_cause_split":
            lines += _flag_cause_split_lines(record)
        elif name == "power":
            lines += [*POWER_CAPTION, ""]
        lines += [_compact(record[key]), ""]
    lines += [*TAKE_LOG_CORRECTION]
    lines += [
        "## A5 scan limitation",
        "",
        "A5's scan of committed artifacts does not establish that no arm decoded for the "
        "qdat decoder's report-only layout (`nonpro_eval/report.json` with "
        "`decodes.<model>.jsonl.gz`: no manifest and no eval provenance); the scan does not "
        "recognise that layout. The qdat fingerprint (`decode.qdat`) is reported by that "
        "report and is not bound to the decode files by digest: the report lists no decode "
        "digest and the JSONL rows carry no producer. The guard and the operator's "
        "attestation cover it.",
        "",
        "## Record values",
        "",
        "Every value of the record:",
        "",
        "```json",
        json.dumps(record, ensure_ascii=False, indent=1, sort_keys=True),
        "```",
        "",
    ]
    return "\n".join(lines)


def write_freeze(record: dict, out_dir) -> tuple[Path, Path]:
    """Validate ``record``, then write the JSON and its rendered ``.md`` into ``out_dir``."""
    freeze_record.validate(record)
    data = serialize(record)
    md = render_md(data).encode("utf-8")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / JSON_NAME
    md_path = out_dir / MD_NAME
    write_bytes(json_path, data)
    write_bytes(md_path, md)
    return json_path, md_path
