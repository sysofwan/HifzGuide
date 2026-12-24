"""Generate the clean-tlog freeze record and its rendered document (#409, round 2).

Round 2 computes G3, S3, pins, the arm-decode scan and the record assembly. The input-to-
section collector (``collect_sections``) and the S3 slot extractor are round 3, so the
write path refuses, naming what is missing, and never invents a value.

Usage (from ``tools/``)::

  python -m training.clean_tlog_freeze --check --repo ..
  python -m training.clean_tlog_freeze --repo .. --out-dir ../docs --frozen-on 2026-12-24 \\
      --attest-no-arm-decoded --attest-confirm-1-sealed
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import NormalDist

from training import freeze_calc, freeze_inputs, freeze_record, freeze_scan

REQUIRED_SECTIONS = (
    "generator", "documents", "pins", "keepers", "inputs", "decode", "preconditions",
    "h1", "g1", "g2", "g3", "g6", "g8", "g9", "x1", "s1", "s3", "s4",
    "flag_cause_split", "a8",
)
_SIGNED = {dotted: value for dotted, value, _ in freeze_record.SIGNED_CONSTANTS}


def _signed(dotted: str):
    return _SIGNED[dotted]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.clean_tlog_freeze")
    parser.add_argument("--check", action="store_true",
                        help="readiness: list every problem input at once and write nothing")
    parser.add_argument("--repo", required=True, help="the git checkout holding the inputs")
    parser.add_argument("--out-dir", help="directory for clean-tlog-freeze.{json,md}")
    parser.add_argument("--frozen-on", help="the freeze date (YYYY-MM-DD)")
    parser.add_argument("--attest-no-arm-decoded", action="store_true",
                        help="operator attestation: no arm decoded on evaluation audio")
    parser.add_argument("--attest-confirm-1-sealed", action="store_true",
                        help="operator attestation: fresh.confirm.1 has not been opened")
    return parser


def _problems_text(problems) -> str:
    return "; ".join(f"{problem.name} ({problem.kind}): {problem.path}"
                     for problem in problems)


def _g1_power(g1: dict) -> float:
    if g1.get("owner_amendment") is not None:
        return NormalDist().cdf(-g1["margin_pts"] / 100 / g1["se_used"] - 1.96)
    if g1["margin_pts"] == -10:
        return g1["p_10"]
    return g1["p_15"]


def _validate_remedies(remedies) -> list:
    if not isinstance(remedies, (list, tuple)):
        raise ValueError("remedies must be a list")
    checked = []
    for index, remedy in enumerate(remedies):
        if not isinstance(remedy, dict):
            raise ValueError(f"remedies.{index}: must be an object")
        if not freeze_calc.is_iso_date(remedy.get("date")):
            raise ValueError(
                f"remedies.{index}.date: must be a real ISO date (YYYY-MM-DD)")
        checked.append(dict(remedy))
    return checked


def assemble_record(sections: dict, *, frozen_on, h4: float, h5: float, remedies=()) -> dict:
    """Assemble and validate the complete ``clean-tlog-freeze/1`` record from its sections."""
    for name in REQUIRED_SECTIONS:
        if name not in sections:
            raise ValueError(f"sections is missing {name}")
    if not freeze_calc.is_iso_date(frozen_on):
        raise ValueError(f"frozen_on must be a real ISO date (YYYY-MM-DD), not {frozen_on!r}")
    checked_remedies = _validate_remedies(remedies)

    s3 = sections["s3"]
    if 100 <= s3["unseen_slots"] <= 400 and not any(
        remedy.get("kind") == "owner_amendment" and remedy.get("bar") == "S3"
        for remedy in checked_remedies
    ):
        raise ValueError(
            f"s3.unseen_slots {s3['unseen_slots']} is in the 100-400 projection window and "
            "needs an owner_amendment remedy for S3")

    g1, g2, g3, g6 = sections["g1"], sections["g2"], sections["g3"], sections["g6"]
    g6_power = g6.get(
        "p_pass",
        NormalDist().cdf(g6["margin_per_1000"] / g6["se_per_1000"] - 1.96),
    )
    per_bar = {
        "G1": _g1_power(g1),
        "G2": g2["p_pass"],
        "G3": g3["p_pass"],
        "G6": g6_power,
        "G8": sections["g8"]["p_pass"],
        "G9": sections["g9"]["p_pass"],
        "X1": sections["x1"]["p_pass"],
    }
    demoted = tuple(bar for bar in freeze_record.DEMOTABLE_BARS
                    if sections[bar.lower()]["demoted"])
    power = freeze_calc.power_section(per_bar, demoted=demoted, h4=h4, h5=h5)

    record = {name: sections[name] for name in REQUIRED_SECTIONS}
    record.update({
        "schema": freeze_record.SCHEMA,
        "status": "complete",
        "frozen_on": frozen_on,
        "statistics": freeze_calc.statistics_section(),
        "ungradable": {"rule": list(_signed("ungradable.rule"))},
        "tau": {"values": [2, 4, 8], "no_dial_row": _signed("tau.no_dial_row"),
                "replaced": False, "owner_decision": None},
        "tau_s": {"value": _signed("tau_s.value"), "reported": list(_signed("tau_s.reported"))},
        "g7": {"seed": _signed("g7.seed"), "sample_size": _signed("g7.sample_size"),
               "excluded_words_from": list(_signed("g7.excluded_words_from"))},
        "power": power,
        "remedies": checked_remedies,
    })
    freeze_record.validate(record)
    return record


def _keeper_paths() -> list[str]:
    return [spec.path for spec in freeze_inputs.INPUT_SPECS
            if spec.name.startswith("arm_log_")]


def main(argv=None, *, specs=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    table = specs if specs is not None else freeze_inputs.INPUT_SPECS
    repo = Path(args.repo)

    head_before = freeze_scan.head_commit(repo)
    problems = freeze_inputs.check_inputs(table, repo=repo)
    rev = freeze_scan.scan_revision(repo, head=head_before)
    keepers = freeze_scan.keeper_digests_at(repo, rev, _keeper_paths())
    hits = freeze_scan.scan_committed_artifacts(repo, keeper_sha256=keepers, rev=rev)
    head_after = freeze_scan.head_commit(repo)
    moved = head_after != head_before
    if args.check:
        for problem in problems:
            print(f"{problem.name} ({problem.kind}): {problem.path}")
        for hit in hits:
            print(f"scan hit: {hit.path} ({hit.reason})")
        if not freeze_scan.slice_commit_available(repo):
            print("note: the sealed-slice check could not run: slice commit "
                  f"{freeze_scan.SLICE_COMMIT[:8]} is not in this repository")
        if moved:
            print(f"readiness refused: HEAD moved during the check "
                  f"({head_before} -> {head_after})")
            return 1
        if problems or hits:
            print(f"readiness: {len(problems)} problem input(s), {len(hits)} scan hit(s)")
            return 1
        print("readiness: every required input is ready")
        return 0

    missing_flags = [
        flag for flag, present in (
            ("--out-dir", args.out_dir),
            ("--frozen-on", args.frozen_on),
            ("--attest-no-arm-decoded", args.attest_no_arm_decoded),
            ("--attest-confirm-1-sealed", args.attest_confirm_1_sealed),
        ) if not present
    ]
    if missing_flags:
        parser.error(f"the write path needs {', '.join(missing_flags)}")
    if moved:
        raise SystemExit(
            "refusing to write the clean-tlog freeze: HEAD moved during the check "
            f"({head_before} -> {head_after})")
    if problems:
        raise SystemExit(
            f"refusing to write the clean-tlog freeze: {_problems_text(problems)}")
    if hits:
        raise SystemExit(
            "refusing to write the clean-tlog freeze: committed artifact scan hits: "
            + "; ".join(f"{hit.path} ({hit.reason})" for hit in hits))
    freeze_inputs.load_inputs(table, repo=repo)
    if not freeze_scan.slice_commit_available(repo):
        raise SystemExit(
            "refusing to write the clean-tlog freeze: the sealed-slice check could not run "
            f"(slice commit {freeze_scan.SLICE_COMMIT[:8]} is not in this repository), and "
            "round 3's collect_sections and S3 slot extractor are not implemented")
    raise SystemExit(
        "refusing to write the clean-tlog freeze: round 3's collect_sections "
        "(input-to-section collector) and S3 slot extractor are not implemented")


if __name__ == "__main__":
    raise SystemExit(main())
