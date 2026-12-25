"""Regressions for self-check r1 findings on the freeze collector (#409 round 3)."""

from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tadabur import waqf_segments
from training import clean_tlog_freeze, external_corpus, freeze_calc, freeze_inputs
from training import freeze_collect_fixtures as fx
from training import freeze_fixtures as fixtures
from training import freeze_render, freeze_scan
from training import muraja_policy as mp
from training import nonpro_eval

FLAGS = ["--frozen-on", "2026-12-24", "--attest-no-arm-decoded", "--attest-confirm-1-sealed"]
REFERENCE = "كَتَبَ"
SITE = "mid_word:1:1:0"
META = "tools/tadabur/tlog/fresh/meta.json"


# --- S1.2: take-decode manifest frame and reference rule ------------------------------------


def _take_world():
    sites = [{"site_id": SITE, "site_word": REFERENCE, "site_index": 0,
              "word_index": 0, "window_start": 0}]
    item = {"key": f"{SITE}#drop#1", "site_id": SITE, "intent": "drop", "take_n": 1,
            "wav_sha256": "a" * 64, "audio_filename": "take.wav",
            "checks": [{"flush": True, "hop": REFERENCE, "overlap": ""}]}
    kept = [{"site_id": SITE, "intent": "drop", "take_n": 1, "kept": True, "sha256": "a" * 64}]
    references = [{"site_id": SITE, "reference": REFERENCE, "word_offsets": [0],
                   "reference_index": 0, "prescribed": "fatha", "rule": "plain"}]
    manifest = {
        "producer": {"model": "base", "identity": {"hub_revision": fixtures.BASE_MODEL_REVISION},
                     "fingerprints": {}},
        "frame": {"source": "deliberate_takes", "takes": 1, "take_log_sha256": "b" * 64,
                  "site_list_sha256": "c" * 64, "references_sha256": "d" * 64},
        "items": [item],
    }
    arguments = {
        "model": "base", "kept_takes": kept, "sites": sites, "references": references,
        "take_log_sha256": "b" * 64, "references_sha256": "d" * 64,
        "site_list_sha256": "c" * 64,
    }
    return manifest, arguments


def test_a_take_manifest_without_a_site_list_digest_is_refused_naming_the_field():
    manifest, arguments = _take_world()
    del manifest["frame"]["site_list_sha256"]

    with pytest.raises(ValueError, match="site_list_sha256"):
        freeze_calc.read_take_decodes(manifest, **arguments)


def test_a_take_manifest_bound_to_another_site_list_is_refused_naming_the_field():
    manifest, arguments = _take_world()
    arguments["site_list_sha256"] = "e" * 64

    with pytest.raises(ValueError, match="site_list_sha256"):
        freeze_calc.read_take_decodes(manifest, **arguments)


def test_a_reference_row_with_an_undefined_rule_is_refused():
    manifest, arguments = _take_world()
    arguments["references"][0]["rule"] = "guessed"

    with pytest.raises(ValueError, match="rule"):
        freeze_calc.read_take_decodes(manifest, **arguments)


# --- S1.5: one grading call per scoring ------------------------------------------------------


def _install_fake_grading(monkeypatch, calls):
    monkeypatch.setattr(waqf_segments, "hafs_segment_reference",
                        lambda: (lambda words: ("", [0])))
    monkeypatch.setattr(nonpro_eval, "build_items",
                        lambda *a, **k: ([SimpleNamespace(key="k0")], []))

    def fake_word_grades(items, decodes, harness, models=(), scorings=()):
        calls.append({"models": list(models), "scorings": list(scorings)})
        grades = []
        for model in models:
            for scoring in scorings:
                grades.append(SimpleNamespace(
                    model=model, scoring=scoring.name, item=SimpleNamespace(key="k0"),
                    graded=True, flagged=model == "base"))
        return {}, grades

    monkeypatch.setattr(external_corpus, "word_grades", fake_word_grades)


def _harness():
    return SimpleNamespace(muraja_commit=mp.SUKUN_COMMIT,
                           build={"muraja_commit": mp.SUKUN_COMMIT})


def test_models_with_the_same_scoring_are_graded_in_one_call(monkeypatch):
    calls = []
    _install_fake_grading(monkeypatch, calls)

    out = freeze_calc.g6_word_grades(_decodes(), _harness())

    assert len(calls) == 1
    assert calls[0]["models"] == ["base", "h448"]
    assert calls[0]["scorings"] == [mp.SHIPPED_DEFAULT]
    assert out["base"]["k0"] == (1, 1)
    assert out["h448"]["k0"] == (0, 1)


def test_a_sukun_head_gets_its_own_scoring_group(monkeypatch):
    calls = []
    _install_fake_grading(monkeypatch, calls)
    decodes = {"base": {"k0": {}}, "labels_sukun": {"k0": {"classes": 44}}}

    freeze_calc.g6_word_grades(decodes, _harness())

    assert [call["models"] for call in calls] == [["base"], ["labels_sukun"]]
    assert calls[0]["scorings"][0].model_hears_sukun is False
    assert calls[1]["scorings"][0].model_hears_sukun is True


def _decodes():
    return {"base": {"k0": {}}, "h448": {"k0": {}}}


# --- S1.1 and S1.6: --compute timings, summary, loaded fresh_meta ----------------------------


@pytest.fixture(scope="module")
def compute_run(tmp_path_factory):
    world = fx.shared(tmp_path_factory)
    private = fx.working_copy(world, tmp_path_factory.mktemp("selfcheck"))
    path = private.root / META
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["selfcheck_marker"] = True
    changed = (json.dumps(meta, sort_keys=True) + "\n").encode("utf-8")

    hurdle_metas, closure_metas = [], []
    patch = pytest.MonkeyPatch()
    real_hurdle, real_closures = freeze_calc.hurdle_section, freeze_calc.planning_closures

    def hurdle(sizing, bar, *, fresh_meta=None):
        hurdle_metas.append(fresh_meta)
        return real_hurdle(sizing, bar, fresh_meta=fresh_meta)

    def closures(sizing, *, fresh_meta=None):
        closure_metas.append(fresh_meta)
        return real_closures(sizing, fresh_meta=fresh_meta)

    patch.setattr(freeze_scan, "slice_commit_available", lambda *a, **k: True)
    patch.setattr(freeze_calc, "hurdle_section", hurdle)
    patch.setattr(freeze_calc, "planning_closures", closures)
    fx.grade_all.calls.clear()
    output = io.StringIO()
    try:
        with fx.committed_change(private.root, META, changed), \
                contextlib.redirect_stdout(output):
            code = clean_tlog_freeze.main(
                ["--repo", str(private.root), "--harness-root", str(private.harness_root),
                 *FLAGS, "--compute"],
                grade_qdat=fx.grade_all)
    finally:
        patch.undo()
    return SimpleNamespace(code=code, out=output.getvalue(), meta=meta,
                           hurdle_metas=hurdle_metas, closure_metas=closure_metas)


def test_compute_prints_each_section_timing_and_the_record_summary(compute_run):
    assert compute_run.code == 0
    out = compute_run.out

    for name in ("g1", "g6", "s3", "x1"):
        assert re.search(rf"^{name}: \d+\.\d{{3}}s$", out, re.MULTILINE), out
    summary = re.search(
        r"^summary: bytes=\d+ g1 n=\d+ x=\d+ margin_pts=-?\d+ "
        r"s3 look_count=\d+ x1 discordant=\d+$", out, re.MULTILINE)
    assert summary is not None, out


def test_the_loaded_fresh_meta_reaches_g8_g9_and_the_closures(compute_run):
    assert compute_run.meta["selfcheck_marker"] is True
    assert compute_run.hurdle_metas == [compute_run.meta, compute_run.meta]
    assert compute_run.closure_metas == [compute_run.meta]


# --- r13 §2: the md states the qdat fingerprint is reported, not digest-bound --------------


def test_the_md_says_the_qdat_fingerprint_is_reported_and_not_digest_bound():
    md = freeze_render.render_md(freeze_render.serialize(fixtures.valid_record()))

    assert "reported by" in md
    assert "not bound to the decode files by digest" in md
    assert "report.json" in md


# --- R3.1: ordinary inputs bind to the committed blob, not git status ----------------------

COMPLETION = "tools/training/arm_runs/control/completion.json"


def test_a_skip_worktree_edit_of_a_keeper_completion_refuses_and_writes_nothing(
        tmp_path_factory, tmp_path, monkeypatch):
    world = fx.shared(tmp_path_factory)
    private = fx.working_copy(world, tmp_path)
    monkeypatch.setattr(freeze_scan, "slice_commit_available", lambda *a, **k: True)
    path = private.root / COMPLETION
    completion = json.loads(path.read_text(encoding="utf-8"))
    completion["checkpoint_sha256"] = "9" * 64
    fx.git(private.root, "update-index", "--skip-worktree", "--", COMPLETION)
    path.write_text(json.dumps(completion, sort_keys=True) + "\n", encoding="utf-8")
    assert fx.git(private.root, "status", "--porcelain", "--", COMPLETION) == ""
    head = fx.git(private.root, "rev-parse", "HEAD")
    out = tmp_path / "docs"

    with pytest.raises(SystemExit) as stop:
        clean_tlog_freeze.main(
            ["--repo", str(private.root), "--harness-root", str(private.harness_root),
             *FLAGS, "--out-dir", str(out)],
            grade_qdat=fx.grade_all)

    said = str(stop.value.code)
    assert "arm_log_control" in said or COMPLETION in said
    assert fx.git(private.root, "rev-parse", "HEAD") == head
    assert not (out.exists() and any(out.iterdir()))
    record = private.root / "docs" / "clean-tlog-freeze.json"
    assert not record.exists()


# --- R3.2: the optional remedies file is revalidated at the final boundary ------------------


def test_a_skip_worktree_edit_of_the_remedies_file_is_refused(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    fx.git(root, "init", "-q")
    amendment = root / fx.AMENDMENT_2
    amendment.parent.mkdir(parents=True)
    amendment.write_text("an amendment\n", encoding="utf-8")
    fx.git(root, "add", fx.AMENDMENT_2)
    fx.git(root, "commit", "-qm", "amendment")
    commit = fx.git(root, "rev-parse", "HEAD")
    remedy = [{"kind": "owner_amendment", "bar": "S3", "commit": commit,
               "date": "2026-12-24"}]
    target = root / fx.REMEDIES
    target.write_text(json.dumps(remedy), encoding="utf-8")
    fx.git(root, "add", fx.REMEDIES)
    fx.git(root, "commit", "-qm", "remedies")
    fx.git(root, "update-index", "--skip-worktree", "--", fx.REMEDIES)
    target.write_text("[]\n", encoding="utf-8")
    assert fx.git(root, "status", "--porcelain", "--", fx.REMEDIES) == ""

    with pytest.raises(ValueError, match="remedies"):
        clean_tlog_freeze.read_remedies(root)


def test_a_remedies_edit_after_its_first_read_refuses_and_writes_nothing(
        tmp_path_factory, tmp_path, monkeypatch):
    world = fx.shared(tmp_path_factory)
    private = fx.working_copy(world, tmp_path)
    monkeypatch.setattr(freeze_scan, "slice_commit_available", lambda *a, **k: True)
    out = tmp_path / "docs"
    head = fx.git(private.root, "rev-parse", "HEAD")
    target = private.root / fx.REMEDIES
    edited = {"done": False}

    def edit_then_grade(decodes, harness):
        target.write_text("[]\n", encoding="utf-8")
        edited["done"] = True
        return fx.grade_all(decodes, harness)

    with pytest.raises(SystemExit) as stop:
        clean_tlog_freeze.main(
            ["--repo", str(private.root), "--harness-root", str(private.harness_root),
             *FLAGS, "--out-dir", str(out)],
            grade_qdat=edit_then_grade)

    said = str(stop.value.code)
    assert edited["done"]
    assert "remedies" in said or fx.REMEDIES in said
    assert fx.git(private.root, "rev-parse", "HEAD") == head
    assert target.read_text(encoding="utf-8") == "[]\n"
    assert not (out.exists() and any(out.iterdir()))


# --- repo path resolution from the documented CLI invocation --------------------------------


def test_a_relative_repo_from_a_subdirectory_is_resolved_once(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    fx.git(root, "init", "-q")
    (root / "data").mkdir()
    (root / "data" / "a.txt").write_text("alpha\n", encoding="utf-8")
    fx.git(root, "add", "data/a.txt")
    fx.git(root, "commit", "-qm", "a")
    sub = root / "nested"
    sub.mkdir()
    monkeypatch.chdir(sub)
    spec = freeze_inputs.InputSpec("a", "data/a.txt")

    assert freeze_inputs.check_inputs([spec], repo=Path("..")) == []
    assert freeze_inputs.load_inputs([spec], repo=Path("..")) == {
        "a": {"path": "data/a.txt", "sha256": fx.sha(b"alpha\n")}}


def test_the_real_checkout_with_repo_dotdot_lists_only_missing_inputs():
    tools = Path(__file__).resolve().parents[1]
    repo = tools.parent
    result = subprocess.run(
        [sys.executable, "-m", "training.clean_tlog_freeze", "--check", "--repo", ".."],
        cwd=tools, capture_output=True, text=True, timeout=300)
    listed = {
        match.group(1) for line in result.stdout.splitlines()
        if (match := re.match(r"(\S+) \((?:missing|uncommitted|wrong_digest)\): ", line))
    }
    missing = {spec.name for spec in freeze_inputs.INPUT_SPECS
               if not (repo / spec.path).exists()}

    assert listed <= missing
    assert "readiness:" in result.stdout


def test_a_failed_git_call_raises_saying_git_failed(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    fx.git(root, "init", "-q")
    (root / "data").mkdir()
    (root / "data" / "a.txt").write_text("alpha\n", encoding="utf-8")
    fx.git(root, "add", "data/a.txt")
    fx.git(root, "commit", "-qm", "a")
    real = subprocess.run

    def fail_hash_object(args, *a, **k):
        if "hash-object" in args:
            return subprocess.CompletedProcess(args, 128, b"", b"fatal: boom")
        return real(args, *a, **k)

    monkeypatch.setattr(subprocess, "run", fail_hash_object)

    with pytest.raises(freeze_inputs.GitFailure, match="git failed"):
        freeze_inputs.check_inputs([freeze_inputs.InputSpec("a", "data/a.txt")], repo=root)


# --- R4.1: the sealed manifest's provenance is byte-checked and read from the blob -----------

SEALED_NAME = "fresh_confirm_1_manifest"
SEALED_PATH = "tools/tadabur/tlog/fresh/confirm.1.jsonl"


def test_the_sealed_digest_is_read_from_the_committed_provenance_blob(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    fx.git(root, "init", "-q")
    provenance_path = root / fx.FRESH_PROVENANCE
    provenance_path.parent.mkdir(parents=True)
    committed = {"kind": "label", "label_files": [
        {"path": SEALED_PATH, "sha256": "5" * 64}]}
    provenance_path.write_text(json.dumps(committed), encoding="utf-8")
    sealed = root / SEALED_PATH
    sealed.write_text("placeholder\n", encoding="utf-8")
    fx.git(root, "add", "-A")
    fx.git(root, "commit", "-qm", "slice")
    edited = {**committed, "label_files": [{"path": SEALED_PATH, "sha256": "9" * 64}]}
    provenance_path.write_text(json.dumps(edited), encoding="utf-8")
    spec = next(spec for spec in freeze_inputs.INPUT_SPECS if spec.name == SEALED_NAME)

    assert freeze_inputs._recorded_digest(root, spec) == "5" * 64


def test_a_skip_worktree_edit_of_the_sealed_provenance_refuses_and_writes_nothing(
        tmp_path_factory, tmp_path, monkeypatch):
    world = fx.shared(tmp_path_factory)
    private = fx.working_copy(world, tmp_path)
    monkeypatch.setattr(freeze_scan, "slice_commit_available", lambda *a, **k: True)
    path = private.root / fx.FRESH_PROVENANCE
    provenance = json.loads(path.read_text(encoding="utf-8"))
    for entry in provenance["label_files"]:
        if entry.get("path") == SEALED_PATH:
            entry["sha256"] = "9" * 64
            break
    else:
        raise AssertionError("the synthetic provenance names confirm.1.jsonl")
    fx.git(private.root, "update-index", "--skip-worktree", "--", fx.FRESH_PROVENANCE)
    path.write_text(json.dumps(provenance, sort_keys=True) + "\n", encoding="utf-8")
    assert fx.git(private.root, "status", "--porcelain", "--", fx.FRESH_PROVENANCE) == ""
    head = fx.git(private.root, "rev-parse", "HEAD")
    out = tmp_path / "docs"

    with pytest.raises(SystemExit) as stop:
        clean_tlog_freeze.main(
            ["--repo", str(private.root), "--harness-root", str(private.harness_root),
             *FLAGS, "--out-dir", str(out)],
            grade_qdat=fx.grade_all)

    said = str(stop.value.code)
    assert SEALED_NAME in said or SEALED_PATH in said
    assert fx.git(private.root, "rev-parse", "HEAD") == head
    assert not (out.exists() and any(out.iterdir()))


# --- R4.2: collect_sections verifies inputs, remedies and HEAD before returning --------------


@pytest.mark.parametrize(("relative", "needle"), [
    (fx.SEEN_AYAT, "label_set_seen_ayat"),
    (fx.REMEDIES, "remedies"),
], ids=["seen-ayat list", "remedies"])
def test_direct_collect_sections_refuses_a_persistent_edit_during_grading(
        tmp_path_factory, tmp_path, relative, needle):
    world = fx.shared(tmp_path_factory)
    private = fx.working_copy(world, tmp_path)
    target = private.root / relative
    edited = {"done": False}

    def edit_then_grade(decodes, harness):
        target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        edited["done"] = True
        return fx.grade_all(decodes, harness)

    with pytest.raises(ValueError, match=needle):
        clean_tlog_freeze.collect_sections(
            private.root, attest_no_arm_decoded=True, attest_confirm_1_sealed=True,
            harness_root=private.harness_root, grade_qdat=edit_then_grade)

    assert edited["done"]


def test_two_inputs_below_a_regular_file_are_both_reported_missing(tmp_path, capsys):
    root = tmp_path / "repo"
    root.mkdir()
    fx.git(root, "init", "-q")
    (root / "data").write_text("not a directory\n", encoding="utf-8")
    fx.git(root, "add", "data")
    fx.git(root, "commit", "-qm", "blocked")
    specs = [freeze_inputs.InputSpec("a", "data/a"),
             freeze_inputs.InputSpec("b", "data/b")]

    code = clean_tlog_freeze.main(["--check", "--repo", str(root)], specs=specs)
    said = capsys.readouterr().out

    assert code == 1
    assert "a (missing): data/a" in said
    assert "b (missing): data/b" in said
