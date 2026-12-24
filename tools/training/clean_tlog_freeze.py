"""Generate the clean-tlog freeze record and its rendered document (#409, round 1).

Round 1 implements the input table, refusal and readiness mode, every section calculator except
G3 and S3 (open owner questions), the A8 rebuild and the renderer. The end-to-end write refuses
cleanly, naming G3 and S3, until round 2 adds them; it never invents a value for either.

Usage (from ``tools/``)::

  python -m training.clean_tlog_freeze --check --repo ..
  python -m training.clean_tlog_freeze --repo .. --out-dir ../docs --frozen-on 2026-12-24 \\
      --attest-no-arm-decoded --attest-confirm-1-sealed
"""

from __future__ import annotations

import argparse
from pathlib import Path

from training import freeze_inputs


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


def main(argv=None, *, specs=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    table = specs if specs is not None else freeze_inputs.INPUT_SPECS
    repo = Path(args.repo)

    problems = freeze_inputs.check_inputs(table, repo=repo)
    if args.check:
        for problem in problems:
            print(f"{problem.name} ({problem.kind}): {problem.path}")
        if problems:
            print(f"readiness: {len(problems)} required inputs are not ready")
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
    if problems:
        raise SystemExit(
            f"refusing to write the clean-tlog freeze: {_problems_text(problems)}")
    raise SystemExit(
        "refusing to write the clean-tlog freeze: round 1 leaves G3 and S3 undecided "
        "(open owner questions) and does not invent a value for either")
