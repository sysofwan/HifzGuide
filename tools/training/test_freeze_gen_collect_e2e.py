"""The collector end to end on a synthetic checkout (#409 round 3; architect r28 §6, §9).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
``training.clean_tlog_freeze``:

* ``collect_sections(repo, *, attest_no_arm_decoded, attest_confirm_1_sealed, harness_root=
  mp.HARNESS_ROOT, grade_qdat=freeze_calc.g6_word_grades) -> Collected`` where ``Collected`` is a
  ``NamedTuple(sections, h4, h5, remedies)``: the 20 ``REQUIRED_SECTIONS``, the planning closures,
  and the committed remedies (``read_remedies``) as a tuple. Every value is read through
  ``freeze_inputs.load_inputs`` from ``repo``; ``fresh_meta`` is the loaded one. It locates the
  harness at ``<harness_root>/<pin commit>/`` and calls
  ``substitution_sizing.require_grader_database`` (looked up on the module at call time) with the
  harness's database; ``grade_qdat(decodes, harness)`` is ``g6_word_grades``'s seam.
  ``assemble_record(result.sections, frozen_on=..., h4=result.h4, h5=result.h5,
  remedies=result.remedies)`` then validates: nothing else is needed to assemble.
* ``main(argv, *, specs=None, grade_qdat=...)`` gains ``--harness-root`` and ``--compute``. The
  write path collects, assembles and writes both files and returns 0; ``--compute`` runs the same
  collection and assembly, prints a summary naming each section, and writes nothing. Any refusal
  is a ``SystemExit`` naming the cause, with nothing written.

What the collector adds to the sections beyond the calculators (r13): ``s3.cases`` and
``s3.engine``, ``x1.engine`` and ``x1.sites``, ``g6.items`` and ``g6.reciters``.

The synthetic checkout (``freeze_collect_fixtures``) holds real committed baseline data, trimmed
dial manifests, and synthetic arm, take and seen-ayat files; no arm is decoded or opened. Its
dial manifests are trimmed, so the collector must not tie them to digests another record lists.
A full run takes about a minute. The checkout is built once per test session and shared read-only
(``freeze_collect_fixtures.shared``); a test that removes or commits a file in it takes
``working_copy`` first.
"""

from __future__ import annotations

import builtins
import io
import json
import os

import pytest

from tadabur import substitution_sizing
from training import clean_tlog_freeze, freeze_calc, freeze_inputs, freeze_record, freeze_render
from training import freeze_collect_fixtures as fx
from training import freeze_scan
from training import muraja_policy as mp

FLAGS = ["--frozen-on", "2026-12-24", "--attest-no-arm-decoded", "--attest-confirm-1-sealed"]
SIGNED_CASES = ["mid_word", "wasl_final", "sakt"]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The session's one synthetic checkout, shared read-only by every worker and test."""
    return fx.shared(tmp_path_factory)


class _Watch:
    """Opens of the sealed manifest by any Python route, and the grader database spy."""

    def __init__(self):
        self.sealed: list[str] = []
        self.databases: list = []


@pytest.fixture(scope="module")
def collected(world):
    watch = _Watch()
    patch = pytest.MonkeyPatch()

    def guard(real):
        def guarded(file, *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)) and (
                    os.path.basename(os.fsdecode(file)) == "confirm.1.jsonl"):
                watch.sealed.append(os.fsdecode(file))
                raise AssertionError(f"the sealed manifest was opened: {os.fsdecode(file)}")
            return real(file, *args, **kwargs)
        return guarded

    def spy(path):
        watch.databases.append(path)

    for owner, name in ((builtins, "open"), (io, "open"), (os, "open")):
        patch.setattr(owner, name, guard(getattr(owner, name)))
    patch.setattr(substitution_sizing, "require_grader_database", spy)
    fx.grade_all.calls.clear()
    try:
        result = clean_tlog_freeze.collect_sections(
            world.root, attest_no_arm_decoded=True, attest_confirm_1_sealed=True,
            harness_root=world.harness_root, grade_qdat=fx.grade_all)
    finally:
        patch.undo()
    return result, watch, list(fx.grade_all.calls)


def _assemble(result):
    return clean_tlog_freeze.assemble_record(
        result.sections, frozen_on="2026-12-24", h4=result.h4, h5=result.h5,
        remedies=result.remedies)


# --- collect -> assemble -> validate ---------------------------------------------------------


def test_the_collected_sections_assemble_into_a_valid_record(collected):
    result, _, _ = collected

    record = _assemble(result)

    assert set(clean_tlog_freeze.REQUIRED_SECTIONS) <= set(result.sections)
    assert freeze_record.validate(record) is None


def test_the_collector_returns_the_planning_closures_beside_the_sections(collected):
    result, _, _ = collected

    assert 0 < result.h4 < 1 and 0 < result.h5 < 1


def test_the_remedies_are_the_committed_ones_and_nothing_else(collected, world):
    result, _, _ = collected

    assert result.remedies == tuple(world.facts.remedies)
    assert _assemble(result)["remedies"] == world.facts.remedies


def test_the_sealed_manifest_is_never_opened(collected):
    assert collected[1].sealed == []


# --- keepers, seen ayat, pins ----------------------------------------------------------------


def test_the_keepers_sha_and_step_are_the_completion_files(collected, world):
    result, _, _ = collected

    for arm, expected in world.facts.keepers.items():
        keeper = result.sections["keepers"][arm]
        assert (keeper["sha256"], keeper["step"]) == (expected["sha256"], expected["step"])
        assert keeper["config_arm"] == arm and keeper["registered_steps"] == expected["step"]
        inputs = result.sections["inputs"]
        assert keeper["completion_sha256"] == inputs[f"arm_log_{arm}"]["sha256"]
        assert keeper["run_config_sha256"] == inputs[f"keeper_run_config_{arm}"]["sha256"]
        assert keeper["provenance_sha256"] == inputs[f"keeper_provenance_{arm}"]["sha256"]


def test_the_seen_ayat_list_was_read_with_the_label_manifests_actual_digest(collected, world):
    result, _, _ = collected
    seen = json.loads((world.root / fx.SEEN_AYAT).read_text(encoding="utf-8"))

    # The synthetic list is bound to the manifest's digest; the collector accepted it, so it
    # passed the loaded input's digest (the signed one), not a typed or zero digest.
    assert seen["label_set_manifest_sha256"] == result.sections["inputs"][
        "label_set_manifest"]["sha256"]


def test_the_pins_are_found_from_the_harness_and_the_sizing_provenance(collected, world):
    result, watch, _ = collected
    pins = result.sections["pins"]

    assert pins["muraja_commit"] == mp.SUKUN_COMMIT
    assert pins["harness_binary_sha256"] == world.facts.harness_binary_sha256
    assert pins["quran_db_sha256"] == world.facts.database_sha256
    assert [str(path) for path in watch.databases] == [
        str(world.harness_root / mp.SUKUN_COMMIT / "quran.db")]


# --- the sections the collector adds up ------------------------------------------------------


def test_g2_s4_and_x1_follow_the_take_log_and_the_decode_manifests(collected, world):
    result, _, _ = collected
    sections = result.sections

    assert sections["g2"]["n_mid_word"] == len(world.facts.kept_sites) == 100
    assert sections["s4"]["n"] == 100
    assert sections["x1"]["discordant_base_h448"] == world.facts.discordant
    assert sections["x1"]["k"] == freeze_calc.x1_section(world.facts.discordant)["k"]
    assert sections["x1"]["engine"] == "site_outcomes"
    assert sections["x1"]["sites"] == "first_n_mid_word_kept_drop"


def test_g6_grades_all_1505_items_of_both_models_at_the_pin(collected):
    result, _, calls = collected
    g6 = result.sections["g6"]

    assert (g6["items"], g6["reciters"]) == (1505, 161)
    assert len(calls) == 1
    assert {model: len(keys) for model, keys in calls[0]["keys"].items()} == {
        "base": 1505, "h448": 1505}
    assert calls[0]["harness"].muraja_commit == mp.SUKUN_COMMIT


def test_s3_names_its_case_set_and_engine_and_counts_on_fresh_look(collected):
    s3 = collected[0].sections["s3"]

    assert s3["cases"] == SIGNED_CASES and s3["engine"] == "site_outcomes"
    assert s3["basis"] == "fresh_look_gating_scaled"
    assert s3["unseen_slots"] == (s3["look_count"] * 5428) // 2828


def test_g1_blocks_and_stop_come_from_the_committed_records(collected):
    g1 = collected[0].sections["g1"]

    assert (g1["blocks"], g1["stop_reason"], g1["margin_pts"]) == (0, "power", -15)
    assert (g1["n"], g1["x"]) == (42, 40)


def test_decode_is_one_fingerprint_for_all_three_sets(collected):
    decode = collected[0].sections["decode"]

    assert decode["fresh_look"] == decode["qdat"] == decode["deliberate_takes"]
    assert decode["qdat"]["mode"] == "muraja-app-checks-v2"


def test_the_preconditions_are_the_last_commits_of_the_two_sitting_files(collected, world):
    pre = collected[0].sections["preconditions"]

    assert pre["look_mistakes_sitting_last_commit"] == world.facts.sitting_commits[
        "tools/tadabur/look_mistake/verdicts.jsonl"]
    assert pre["deliberate_takes_sitting_last_commit"] == world.facts.sitting_commits[fx.TAKE_LOG]


def test_the_g8_g9_and_closures_use_the_loaded_fresh_meta(collected):
    result, _, _ = collected

    assert result.sections["g8"]["margin"] > 0 and result.sections["g9"]["margin"] > 0


# --- the command ----------------------------------------------------------------------------


def _main(world, *extra, specs=None):
    return clean_tlog_freeze.main(
        ["--repo", str(world.root), "--harness-root", str(world.harness_root), *FLAGS, *extra],
        grade_qdat=fx.grade_all, **({} if specs is None else {"specs": specs}))


@pytest.fixture
def slice_present(monkeypatch):
    """The synthetic history has no slice commit; the sealed-slice check is locked elsewhere."""
    monkeypatch.setattr(freeze_scan, "slice_commit_available", lambda *a, **k: True)


def test_the_write_path_writes_both_files_and_the_md_is_a_pure_function_of_the_json(
        world, collected, slice_present, tmp_path):
    out = tmp_path / "docs"

    code = _main(world, "--out-dir", str(out))

    assert code == 0
    written = out / "clean-tlog-freeze.json"
    assert json.loads(written.read_text(encoding="utf-8"))["status"] == "complete"
    assert (out / "clean-tlog-freeze.md").read_text(encoding="utf-8") == (
        freeze_render.render_md(written.read_bytes()))
    # an independent collection of the same inputs gives the same bytes
    assert written.read_bytes() == freeze_render.serialize(_assemble(collected[0]))


def test_compute_runs_the_whole_collection_and_writes_nothing(
        world, slice_present, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)

    code = _main(world, "--compute")
    said = capsys.readouterr().out

    assert code == 0
    for section in ("g1", "g6", "s3", "x1"):
        assert section in said
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", [
    "deliberate_take_references", "qdat_decode_report", "deliberate_decodes_provenance_h448",
    "keeper_provenance_labels_sukun", "label_set_seen_ayat"])
def test_an_input_missing_from_the_checkout_refuses_the_write_path_naming_it(
        world, slice_present, tmp_path, name):
    spec = next(spec for spec in freeze_inputs.INPUT_SPECS if spec.name == name)
    out = tmp_path / "docs"
    private = fx.working_copy(world, tmp_path)

    with fx.removed(private.root, spec.path), pytest.raises(SystemExit) as stop:
        _main(private, "--out-dir", str(out))

    assert name in str(stop.value.code)
    assert not out.exists() or not any(out.iterdir())


def test_a_remedies_file_edited_after_its_commit_refuses_the_write_path(
        world, slice_present, tmp_path):
    out = tmp_path / "docs"
    private = fx.working_copy(world, tmp_path)
    (private.root / fx.REMEDIES).write_text("[]\n", encoding="utf-8")

    with pytest.raises(SystemExit) as stop:
        _main(private, "--out-dir", str(out))

    assert "remedies" in str(stop.value.code)
    assert not out.exists() or not any(out.iterdir())


def test_a_seen_ayat_list_bound_to_another_label_set_refuses_the_write_path(
        world, slice_present, tmp_path):
    out = tmp_path / "docs"
    wrong = json.dumps({"label_set_manifest_sha256": "0" * 64, "ayat": ["1:1"]}).encode()

    private = fx.working_copy(world, tmp_path)

    with fx.committed_change(private.root, fx.SEEN_AYAT, wrong), pytest.raises(
            SystemExit) as stop:
        _main(private, "--out-dir", str(out))

    assert "seen" in str(stop.value.code).lower() or "label_set" in str(stop.value.code)
    assert not out.exists() or not any(out.iterdir())
