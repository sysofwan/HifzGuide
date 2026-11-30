"""Shell and box stand-ins shared by the launcher tests that still exist.

``_env`` puts a ``python`` shim first on ``PATH`` and points the launcher at a test round;
``_mock`` writes an executable stand-in for ``ssh``, ``flock`` or ``git``; ``_round`` is a
committed round-2 verdict round with both confirm claims committed. The finished runs'
launchers are gone, so only the ``tadabur.tlog_mining`` launcher tests read these.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from training import round2_verdict_fixtures as rv

ROLES = ["confirm.1", "confirm.2"]


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    shim = tmp_path / "shim"
    shim.mkdir(exist_ok=True)
    python = shim / "python"
    if not python.exists():
        python.symlink_to(sys.executable)
    return {**os.environ, "PATH": f"{shim}:{os.environ['PATH']}", "ROUND_DIR": "readout",
            "TRANCHES_DIR": "tranches", **extra}


def _mock(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


def _claims(round_: rv.Round) -> None:
    """Both tranches' opening claims, committed in HEAD."""
    paths = []
    for role in ROLES:
        path = round_.tranches / f"{role}.claim.json"
        path.write_text(json.dumps({"role": role, "issue": round_.spec.issue,
                                    "commit": rv.CLAIM_COMMIT, "date": "2026-10-31"}),
                        encoding="utf-8")
        paths.append(path)
    round_.commit(*paths, message="the confirm claims")


def _round(tmp_path: Path, flags: dict[str, int] | None = None) -> rv.Round:
    round_ = rv.committed_round(tmp_path, flags)
    _claims(round_)
    return round_
