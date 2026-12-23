"""G1's power check for #381 (amendment 1, A3): x, n, the two SEs, P(m) and the stop verdict.

Reads three inputs only: base's and h448's grades (the draw's ``key.jsonl``) and the owner's
verdicts. G1's cells are the four headline cause cells without tashkeel; the tashkeel and
``none`` cells are reported beside the number and counted in none of it.

From ``tools/``::

  python -m tadabur.look_mistake_power --draw-dir tadabur/look_mistake \
      --verdicts tadabur/look_mistake/verdicts.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import NormalDist

import numpy as np

from tadabur import look_mistake_build as build
from tadabur import tlog_pool
from tadabur.followalong_audit.s5_score import read_verdicts
from tadabur.look_mistake_draw import (
    HEADLINE_STRATA, catch_retention, draw_cells, panel_heard_words,
)
from tadabur.look_mistake_frame import DIR, read_frame
from tadabur.look_mistake_ui import VOCABULARY
from tadabur.tlog_index import REPO_ROOT, read_jsonl, sha256_file
from training.confidence_dial_fresh import LOOK_PATH, read_manifest

#: G1's four cells: the headline strata without tashkeel (parent §5.2).
G1_CELLS = tuple(cell for cell in HEADLINE_STRATA if not cell.endswith(":tashkeel"))
TASHKEEL = "base_flagged:tashkeel"
NONE = "none"
#: ``key.jsonl``'s committed fields; any other model's grade column is refused.
KEY_FIELDS = {"id", "stratum", "rank", "key", "word", "window_index", "weight", "pi",
              "group_key", "base", "h448"}
#: The parent §7 bootstrap: B = 10,000, seed ``clean-tlog-verdict-2026-12``.
REPLICATES = 10_000
SEED = "clean-tlog-verdict-2026-12"
#: The approved committed draws, matched by file content. A later extension block adds its
#: entry here in the PR that commits it.
APPROVED_DRAWS = (
    {
        "draw.json": "4f75681819433d6c5c345dc7971d195568c04b96ada74c835057cdc9778ffde9",
        "key.jsonl": "6821e054ab46051cdcb18180c6cb6e02dda986dce6757adbb5abc43cd422ef62",
        "allocation.json": "1437f7f1031f29441ecf6177b3c3da9280572e115aac02bb5b9be8463fbfc16f",
        "provenance.json": "fb48059230cb066a86fdc92b194c1932ffbedf9bfeb3d40811f5f3651df2be6c",
    },
    {
        "draw.json": "32f6560f422a0340dfd05a03a61d22a82192553cd8848c6ae76b3cfbef3733b2",
        "key.jsonl": "292a4cfc81ee1c512ebdcf66f5a9d0d8f50052a5b0f1106c5f801948397ee01d",
        "allocation.json": "c7d8424716d503b432a79daeadae50ae79cab1349e2cc9cecd4fed6a209d326a",
        "provenance.json": "fb48059230cb066a86fdc92b194c1932ffbedf9bfeb3d40811f5f3651df2be6c",
    },
)
DRAW_FILES = ("draw.json", "key.jsonl", "allocation.json", "provenance.json")
#: The margins the stop rule reads (fraction, not points).
MARGINS = {"p10": 0.10, "p15": 0.15}
STOP_P15 = 0.85
STOP_N = 30
NORMAL = NormalDist()


def _seed_int(seed: str) -> int:
    return int.from_bytes(hashlib.sha256(seed.encode("utf-8")).digest()[:8], "big")


def _retained(row: Mapping) -> bool:
    """h448 retained a word only when it graded it and its committed grade flags it."""
    return bool(row["h448"]["graded"] and row["h448"]["flagged"])


def _validate_key(key: Sequence[Mapping]) -> None:
    ids = set()
    for row in key:
        fields = set(row)
        if fields != KEY_FIELDS:
            raise ValueError(f"a key row does not carry exactly the committed fields: "
                             f"extra {sorted(fields - KEY_FIELDS)}, "
                             f"missing {sorted(KEY_FIELDS - fields)}")
        if row["id"] in ids:
            raise ValueError("a key repeats an id")
        ids.add(row["id"])


def _bootstrap(rows_by_cell: Mapping[str, list[Mapping]],
               verdicts: Mapping[str, Mapping]) -> tuple[float | None, int]:
    """The within-cell bootstrap SE of the HT retention and the count of empty replicates."""
    rng = np.random.default_rng(_seed_int(SEED))
    numerator = np.zeros(REPLICATES)
    denominator = np.zeros(REPLICATES)
    for stratum in G1_CELLS:
        rows = rows_by_cell.get(stratum, [])
        if not rows:
            continue
        weight = np.array([row["weight"] for row in rows], dtype=float)
        mistake = np.array([verdicts[row["id"]]["verdict"] == "mistake" for row in rows],
                           dtype=float)
        caught = np.array([_retained(row) for row in rows], dtype=float)
        index = rng.integers(0, len(rows), size=(REPLICATES, len(rows)))
        numerator += (weight * mistake * caught)[index].sum(axis=1)
        denominator += (weight * mistake)[index].sum(axis=1)
    undefined = int(np.count_nonzero(denominator <= 0))
    defined = denominator > 0
    if int(defined.sum()) < 2:
        return None, undefined
    ratios = numerator[defined] / denominator[defined]
    se = float(np.std(ratios, ddof=1))
    return (se if np.isfinite(se) else None), undefined


def _cell_summary(rows: Sequence[Mapping], verdicts: Mapping[str, Mapping]) -> dict:
    answered = [row for row in rows if row["id"] in verdicts]
    mistakes = [row for row in answered if verdicts[row["id"]]["verdict"] == "mistake"]
    return {"answered": len(answered), "mistakes": len(mistakes),
            "retained": sum(_retained(row) for row in mistakes)}


def power_check(key: Sequence[Mapping], verdicts: Mapping[str, Mapping]) -> dict:
    """G1's power check over the key's rows and the owner's verdicts, aggregates only."""
    _validate_key(key)
    known = {row["id"] for row in key}
    unknown = sorted(set(verdicts) - known)
    if unknown:
        raise ValueError(f"{len(unknown)} verdict ids are not in this draw")

    by_cell: dict[str, list[Mapping]] = {}
    for row in key:
        by_cell.setdefault(row["stratum"], []).append(row)

    g1_rows = [row for stratum in G1_CELLS for row in by_cell.get(stratum, [])]
    mistakes = [row for row in g1_rows
                if row["id"] in verdicts and verdicts[row["id"]]["verdict"] == "mistake"]
    n = len(mistakes)
    x = sum(_retained(row) for row in mistakes)
    ungraded = sum(not row["h448"]["graded"] for row in mistakes)
    answered_rows = [row for stratum in G1_CELLS
                     for row in by_cell.get(stratum, []) if row["id"] in verdicts]
    retention = None
    if n:
        retention = catch_retention(
            {"stratum": row["stratum"], "weight": row["weight"],
             "mistake": verdicts[row["id"]]["verdict"] == "mistake",
             "caught": _retained(row)} for row in answered_rows)

    answered_by_cell = {stratum: [row for row in by_cell.get(stratum, [])
                                  if row["id"] in verdicts]
                        for stratum in (*G1_CELLS, TASHKEEL, NONE)}
    se_bootstrap, undefined = _bootstrap(answered_by_cell, verdicts)
    se_binomial = None
    if n:
        p = (x + 1) / (n + 2)
        se_binomial = float(np.sqrt(p * (1 - p) / n))

    se = None
    p_values = {name: None for name in MARGINS}
    if n and se_bootstrap is not None and se_binomial is not None:
        candidate = max(se_bootstrap, se_binomial)
        if np.isfinite(candidate) and candidate > 0:
            se = float(candidate)
            for name, margin in MARGINS.items():
                p_values[name] = float(NORMAL.cdf(margin / se - 1.96))

    drawn = len(key)
    answered = sum(1 for row in key if row["id"] in verdicts)
    block_boundary = answered == drawn
    stop = bool(block_boundary and n >= STOP_N and p_values["p15"] is not None
                and p_values["p15"] >= STOP_P15)
    return {
        "n": n, "x": x, "retention": retention,
        "replicates": REPLICATES, "undefined_replicates": undefined,
        "se_bootstrap": se_bootstrap, "se_binomial": se_binomial, "se": se,
        "p10": p_values["p10"], "p15": p_values["p15"],
        "stop": stop, "block_boundary": block_boundary,
        "answered": answered, "drawn": drawn,
        "h448_ungraded_mistakes": ungraded,
        "tashkeel": _cell_summary(by_cell.get(TASHKEEL, []), verdicts),
        "none": _cell_summary(by_cell.get(NONE, []), verdicts),
    }


def _bound_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else REPO_ROOT / path


def _expected_key(draw: Mapping, allocation: Mapping, frame: Sequence[Mapping],
                  provenance: Mapping) -> list[dict]:
    """Rebuild the key's rows from the verified allocation, frame and recorded seed."""
    base_manifest = _bound_path(provenance["label_files"][1]["path"])
    entries = read_manifest(base_manifest)["items"]
    heard = panel_heard_words({entry["key"]: entry["start_word"] for entry in entries})
    draws = draw_cells(frame, salt=draw["seed"], allocation=allocation["cells"], excluded=heard)
    manifests = {entry["key"]: entry for entry in entries}
    look = {tlog_pool.row_key(row): row for row in read_jsonl(LOOK_PATH)}
    rows = []
    for stratum, cell in draws.items():
        for rank_in_cell, row in enumerate(cell.rows):
            rows.append(build._key_row(row, rank_in_cell=rank_in_cell, stratum=stratum,
                                       cell=cell, manifests=manifests, look=look,
                                       salt=draw["seed"]))
    rows.sort(key=lambda row: row["id"])
    return rows


def check_draw(draw_dir: Path, verdicts_path: Path) -> dict:
    """``power_check`` over a committed draw's key and verdicts, after checking every digest."""
    draw_dir = Path(draw_dir)
    digests = {}
    for name in DRAW_FILES:
        path = draw_dir / name
        if not path.is_file():
            raise ValueError(f"{draw_dir} has no {name}")
        digests[name] = sha256_file(path)
    if digests not in APPROVED_DRAWS:
        raise ValueError("the draw is not one of the approved committed draws")
    draw = json.loads((draw_dir / "draw.json").read_text(encoding="utf-8"))
    allocation = draw_dir / "allocation.json"
    if not allocation.is_file():
        raise ValueError(f"{draw_dir} has no allocation.json")
    if sha256_file(allocation) != draw.get("allocation_sha256"):
        raise ValueError("allocation.json is not the file draw.json binds")
    allocation_record = json.loads(allocation.read_text(encoding="utf-8"))
    provenance = json.loads((draw_dir / "provenance.json").read_text(encoding="utf-8"))
    label_files = provenance.get("label_files", [])
    if len(label_files) < 3:
        raise ValueError("provenance.json does not bind the frame and both manifests")
    for entry in [*label_files, *provenance.get("data_slices", [])]:
        if "path" not in entry:
            continue
        path = _bound_path(entry["path"])
        if not path.is_file() or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"a bound input does not match provenance.json: {entry['path']}")
    frame = read_frame(_bound_path(label_files[0]["path"]))
    key = read_jsonl(draw_dir / "key.jsonl")
    expected = _expected_key(draw, allocation_record, frame, provenance)
    if key != expected:
        raise ValueError("key.jsonl is not the draw derived from the verified allocation, "
                         "frame and seed")
    verdicts = read_verdicts(Path(verdicts_path), key, vocabulary=VOCABULARY)
    report = power_check(key, verdicts)
    report["grading_commit"] = draw["selector"]["muraja_commit"]
    return report


def _format_number(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def format_report(report: Mapping) -> str:
    """The person-readable report: aggregates only, no NaN, the boundary labelled."""
    boundary = "yes" if report["block_boundary"] else "no (not a block boundary)"
    lines = [
        f"G1 power check: n={report['n']} x={report['x']} "
        f"retention={_format_number(report['retention'])}",
        f"  SE bootstrap={_format_number(report['se_bootstrap'])} "
        f"(undefined {report['undefined_replicates']}/{report['replicates']}) "
        f"binomial={_format_number(report['se_binomial'])} SE={_format_number(report['se'])}",
        f"  P(10 pts)={_format_number(report['p10'])} "
        f"P(15 pts)={_format_number(report['p15'])}",
        f"  answered {report['answered']}/{report['drawn']}; block boundary: {boundary}",
        f"  stop: {'yes' if report['stop'] else 'no'}",
        f"  tashkeel (reported only): {report['tashkeel']}",
        f"  none (reported only): {report['none']}",
        f"  h448 ungraded confirmed mistakes: {report['h448_ungraded_mistakes']}",
    ]
    if report.get("grading_commit"):
        lines.append(f"  grading commit: {report['grading_commit']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tadabur.look_mistake_power",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draw-dir", type=Path, default=DIR,
                        help="the draw's directory (default: the frozen pilot)")
    parser.add_argument("--verdicts", type=Path, required=True,
                        help="the owner's verdicts file")
    parser.add_argument("--models", nargs="+", default=["base", "h448"],
                        help="the two models the key may carry (base and h448 only)")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if sorted(args.models) != ["base", "h448"]:
        raise ValueError(f"the power check reads base and h448 only, not {args.models}")
    report = check_draw(args.draw_dir, args.verdicts)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False))
    else:
        print(format_report(report))


if __name__ == "__main__":
    main()
