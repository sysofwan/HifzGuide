"""Regressions for reviewer round-2 findings R2.1-R2.3 (#409)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from statistics import NormalDist

import pytest

from tadabur.panel_seal import SealedPanelError
from training import clean_tlog_freeze, freeze_fixtures as fixtures, freeze_inputs, freeze_scan
from training.freeze_inputs import (INPUT_SPECS, InputRefusal, InputSpec, check_inputs,
                                    load_inputs)

NORMAL = NormalDist()
SE = 0.075
REQUIRED = ("generator", "documents", "pins", "keepers", "inputs", "decode", "preconditions",
            "h1", "g1", "g2", "g3", "g6", "g8", "g9", "x1", "s1", "s3", "s4",
            "flag_cause_split", "a8")
G1_REMEDY = {"kind": "owner_amendment", "bar": "G1", "commit": "a" * 40, "date": "2026-12-24"}
COMMIT_HEX = re.compile(r"^[0-9a-f]{40}$")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e.x",
                           "-c", "commit.gpgsign=false", *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def _init_repo(root: Path) -> Path:
    root.mkdir()
    _git(root, "init", "-q")
    return root


def _write(root: Path, relative: str, content: object) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content),
                    encoding="utf-8")


def _commit(root: Path, files: dict[str, object]) -> str:
    for relative, content in files.items():
        _write(root, relative, content)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "c")
    return _git(root, "rev-parse", "HEAD")


# --- R2.1: G1's amended margin keeps its sign -------------------------------------------------


def _g1_sections(margin_pts: int) -> dict:
    template = fixtures.valid_record()
    sections = {name: template[name] for name in REQUIRED}
    sections["g1"] = {
        **template["g1"],
        "se_bootstrap": SE, "se_binomial": 0.04, "se_used": SE,
        "p_10": NORMAL.cdf(0.10 / SE - 1.96), "p_15": NORMAL.cdf(0.15 / SE - 1.96),
        "margin_pts": margin_pts, "stop_reason": "cap", "listening_minutes": 240,
        "owner_amendment": {"date": "2026-12-24", "margin_pts": margin_pts,
                            "reason": "the power check supports neither -10 nor -15"},
    }
    sections["g6"] = {**template["g6"], "p_pass": NORMAL.cdf(3.0 - 1.96)}
    return sections


def test_a_positive_amended_margin_is_priced_as_a_lower_bound_at_that_cutoff():
    sections = _g1_sections(25)
    expected = NORMAL.cdf(-0.25 / SE - 1.96)

    with pytest.raises(ValueError, match="G1"):
        clean_tlog_freeze.assemble_record(
            sections, frozen_on="2026-12-24", h4=0.21, h5=0.85)
    record = clean_tlog_freeze.assemble_record(
        sections, frozen_on="2026-12-24", h4=0.21, h5=0.85, remedies=[G1_REMEDY])

    assert record["power"]["per_bar"]["G1"] == pytest.approx(expected, rel=1e-12)
    assert record["power"]["per_bar"]["G1"] < 0.85


# --- R2.2: one resolved scan revision and HEAD movement refusal -------------------------------


KEEPER_OLD = "7" * 64
KEEPER_NEW = "9" * 64
LOG = {spec.name: spec.path for spec in INPUT_SPECS}["arm_log_control"]
DECODE_MANIFEST = "decodes/arm/manifest.json"


def _keeper_only_manifest(digest: str) -> dict:
    return {"producer": {"model": "x", "identity": {"checkpoint_sha256": digest}}, "items": []}


def test_readiness_refuses_when_head_moves_between_the_keeper_and_artifact_reads(
        tmp_path, monkeypatch, capsys):
    root = _init_repo(tmp_path / "checkout")
    _commit(root, {LOG: {"step": 1, "checkpoint_sha256": KEEPER_OLD}})
    real = freeze_scan.keeper_digests_at
    revisions: list[str] = []
    moved = {"done": False}

    def keeper_then_move(repo, rev, paths):
        revisions.append(rev)
        digests = real(repo, rev, paths)
        if not moved["done"]:
            moved["done"] = True
            _commit(root, {
                LOG: {"step": 2, "checkpoint_sha256": KEEPER_NEW},
                DECODE_MANIFEST: _keeper_only_manifest(KEEPER_NEW),
            })
        return digests

    monkeypatch.setattr(freeze_scan, "keeper_digests_at", keeper_then_move)

    code = clean_tlog_freeze.main(["--check", "--repo", str(root)], specs=())
    said = capsys.readouterr().out

    assert revisions and COMMIT_HEX.fullmatch(revisions[0])
    assert code != 0
    assert "HEAD moved" in said


# --- R2.3: the sealed manifest compares mode as well as object id -----------------------------

FRESH = "tools/tadabur/tlog/fresh"
SEALED_MANIFEST = f"{FRESH}/confirm.1.jsonl"
SEALED_PROVENANCE = f"{FRESH}/provenance.json"
SPEC = next(spec for spec in INPUT_SPECS if spec.name == "fresh_confirm_1_manifest")


def test_a_mode_change_of_the_sealed_manifest_in_the_index_is_uncommitted(tmp_path):
    root = _init_repo(tmp_path / "sealed")
    _write(root, SEALED_PROVENANCE, {"kind": "label", "label_files": [
        {"path": SEALED_MANIFEST, "sha256": "5" * 64}]})
    _write(root, SEALED_MANIFEST, "sealed rows\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "slice")
    _git(root, "update-index", "--chmod=+x", "--", SEALED_MANIFEST)

    problems = check_inputs([SPEC], repo=root)

    assert [(p.name, p.kind) for p in problems] == [(SPEC.name, "uncommitted")]
    with pytest.raises(InputRefusal, match=SPEC.name):
        load_inputs([SPEC], repo=root)


# --- R3.1: HEAD movement during input inspection is refused -----------------------------------

REQUIRED_INPUT = "data/required.txt"


def test_readiness_refuses_when_head_moves_during_input_inspection(
        tmp_path, monkeypatch, capsys):
    root = _init_repo(tmp_path / "checkout")
    _commit(root, {REQUIRED_INPUT: "ready\n"})
    spec = InputSpec("required", REQUIRED_INPUT)
    real = freeze_inputs.check_inputs
    moved = {"done": False}

    def check_then_delete(table, *, repo):
        problems = real(table, repo=repo)
        if not moved["done"]:
            moved["done"] = True
            (root / REQUIRED_INPUT).unlink()
            _git(root, "add", "-A")
            _git(root, "commit", "-qm", "delete required input")
        return problems

    monkeypatch.setattr(freeze_inputs, "check_inputs", check_then_delete)

    code = clean_tlog_freeze.main(["--check", "--repo", str(root)], specs=[spec])
    said = capsys.readouterr().out

    assert code != 0
    assert "HEAD moved" in said


def test_check_inputs_re_raises_a_seal_error(tmp_path, monkeypatch):
    root = _init_repo(tmp_path / "seal")
    _commit(root, {REQUIRED_INPUT: "ready\n"})

    def refuse(path):
        raise SealedPanelError("sealed panel clip")

    monkeypatch.setattr(freeze_inputs, "sha256_file", refuse)

    with pytest.raises(SealedPanelError):
        check_inputs([InputSpec("required", REQUIRED_INPUT)], repo=root)
