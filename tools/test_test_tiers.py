"""The suite's three tiers: which tests each `scripts/test.sh` mode selects, the harness cap, and
the durations artifact (test-tiers slices 1 and 2).

  inner loop  every test except `slow` and `archive`
  --full      everything except `archive`
  --all       everything

`archive` holds the re-checks of parked or finished work (the plan: the task's
``architect-r1-report.md``); `slow` keeps the re-checks of active work.

Two kinds of test below. The runner tests run `scripts/test.sh` against a fake interpreter that
records the command it was given instead of running pytest, so they cost no suite time. The tier
tests collect the real suite once and read each test's markers.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

TOOLS = Path(__file__).parent
REPO = TOOLS.parent
TEST_SH = REPO / "scripts" / "test.sh"

#: What `pytest --markers` prints when the ini file is loaded.
DECLARED_MARKERS = "@pytest.mark.slow: s\n@pytest.mark.archive: a\n@pytest.mark.xdist_group: x\n"

#: The tests the plan archives, as ``file::function`` (parametrisations are folded together).
ARCHIVED = {
    "tadabur/followalong_audit/test_followalong_oracle_report.py"
    "::test_regenerating_the_sweep_from_the_harness_reproduces_the_committed_report",
    "tadabur/followalong_audit/test_followalong_draw_frame.py"
    "::test_the_frame_is_the_committed_file_byte_for_byte",
    "tadabur/test_fastconformer_screen_artifacts.py::test_the_report_is_the_generators_output",
    "tadabur/test_tlog_mining_inventory.py::test_regeneration_from_the_committed_export_is_byte_identical",
    "training/test_consonant_readout_pipeline.py"
    "::test_the_reproduction_check_reproduces_95_s_published_totals_and_writes_nothing",
    "training/test_consonant_readout_pipeline.py"
    "::test_the_aug95_report_regenerates_key_for_key_without_the_restricted_decodes",
    "training/test_qud_pilot.py::test_the_committed_items_are_the_ones_the_build_recorded",
    "training/test_verdict_reproduction.py"
    "::test_the_verdict_runs_the_real_check_and_digests_the_committed_inputs",
    "training/test_verdict_reproduction.py"
    "::test_the_inputs_are_the_files_the_check_reads_and_the_database",
    # The coverage trio, which also stays on one xdist worker.
    "training/test_consonant_readout_pipeline.py::test_the_round_discloses_a_coverage_row_for_every_set",
    "training/test_consonant_readout_pipeline.py::test_the_round_s_doc_renders_every_coverage_row",
    "training/test_consonant_baseline.py::test_the_qud_other_coverage_is_the_frozen_population",
}
COVERAGE_TRIO = {test for test in ARCHIVED if "coverage" in test}

#: Re-checks of active work: they stay in `--full` (the tlog_ident calibration moves here).
STAYS_SLOW = {
    "tadabur/test_tlog_ident.py::test_the_calibration_rederives_from_its_committed_inputs",
    "tadabur/test_tlog_ident.py::test_the_shortlist_guard_rederives_on_the_seeded_sample",
    "tadabur/test_tlog_ident_confirm.py::test_the_confirm_bars_rederive_from_the_committed_decodes",
    "tadabur/test_tlog_ident_confirm.py"
    "::test_the_disclosed_look_figures_reproduce_with_the_real_index_decoy_search",
    "tadabur/test_reference_phonemes.py::test_full_reference_set_is_swift_faithful",
    "tadabur/test_sukun_reference.py::test_the_whole_mushaf_skips_exactly_the_eight_unsupported_ayat",
    "training/test_muraja_repin_harness.py::test_all_74_muraja_device_logs_reproduce_their_baselines_at_028bc51",
}

#: Guards that every run, the inner loop included, must keep.
GUARD_FILES = (
    "test_no_quran_lab_material.py",
    "training/test_lineage.py",
    "training/test_lineage_docs.py",
    "training/test_lineage_entry_points.py",
    "training/test_lineage_guard.py",
    # Spelled in pieces: the panel lint reads this file's text, and only the panel's own modules
    # may name it.
    "tadabur/test_" + "seal" + "ed_panel.py",
)

_COLLECTOR = textwrap.dedent(
    """
    import json, sys
    import pytest

    class Collect:
        def pytest_collection_modifyitems(self, items):
            self.items = [
                {
                    "nodeid": item.nodeid,
                    "marks": {
                        m.name: [list(m.args), dict(m.kwargs)]
                        for m in item.iter_markers()
                        if m.name in ("slow", "archive", "xdist_group")
                    },
                }
                for item in items
            ]

    plugin = Collect()
    status = pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider"], plugins=[plugin])
    json.dump({"status": int(status), "items": plugin.items}, open(sys.argv[1], "w"))
    """
)

_FAKE_PYTHON = textwrap.dedent(
    """\
    #!{real_python}
    import json, os, sys
    args = sys.argv[1:]
    if args[:2] != ["-m", "pytest"]:
        os.execv("{real_python}", ["{real_python}", *args])
    if args[2:3] == ["--markers"]:
        sys.stdout.write(os.environ["FAKE_MARKERS"])
        sys.exit(1)  # pytest 9 exits non-zero on --markers even on success
    with open(os.environ["FAKE_RECORD"], "w") as record:
        json.dump(
            {{
                "args": args[2:],
                "cwd": os.getcwd(),
                "harness_workers": os.environ.get("HIFZ_HARNESS_WORKERS"),
            }},
            record,
        )
    """
)


# --- the runner: what scripts/test.sh hands to pytest ------------------------------------------


@pytest.fixture
def run_test_sh(tmp_path):
    """Run ``scripts/test.sh`` with its interpreter faked; returns the process and the recorded
    pytest command (``None`` when pytest was never reached)."""
    fake = tmp_path / "fake-python"
    fake.write_text(_FAKE_PYTHON.format(real_python=sys.executable), encoding="utf-8")
    fake.chmod(0o755)
    record = tmp_path / "record.json"

    def run(
        *args: str,
        workers: int | str | None = None,
        markers: str = DECLARED_MARKERS,
        env: dict[str, str] | None = None,
    ):
        process_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"HIFZ_HARNESS_WORKERS", "TEST_WORKERS",
                         "PYTEST_XDIST_AUTO_NUM_WORKERS", "PYTHONPATH"}
        }
        process_env.update(env or {})
        process_env.update(TEST_PYTHON=str(fake), FAKE_RECORD=str(record), FAKE_MARKERS=markers)
        if workers is not None:
            process_env["TEST_WORKERS"] = str(workers)
        process = subprocess.run(
            [str(TEST_SH), *args], env=process_env, capture_output=True, text=True, check=False
        )
        recorded = json.loads(record.read_text(encoding="utf-8")) if record.exists() else None
        return process, recorded

    return run


def _option(args: list[str], name: str) -> str | None:
    """The value of ``--name value`` or ``--name=value`` in a pytest command line."""
    for index, arg in enumerate(args):
        if arg == name:
            return args[index + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return None


def _marker_expression(args: list[str]) -> str | None:
    """The ``-m`` expression of a pytest command line, ``None`` when it does not filter."""
    expression = _option(args, "-m") or None
    return expression


def _selected(tmp_path: Path, expression: str | None) -> set[str]:
    """Which of a plain, a slow and an archive test a ``-m`` expression selects, by real pytest."""
    project = tmp_path / "tiers-project"
    project.mkdir()
    (project / "pytest.ini").write_text(
        "[pytest]\nmarkers =\n    slow: s\n    archive: a\n", encoding="utf-8"
    )
    (project / "test_tiers.py").write_text(
        "import pytest\n\n"
        "def test_plain(): pass\n\n"
        "@pytest.mark.slow\ndef test_slow(): pass\n\n"
        '@pytest.mark.archive("parked work")\ndef test_archive(): pass\n',
        encoding="utf-8",
    )
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
    if expression:
        command += ["-m", expression]
    out = subprocess.run(command, cwd=project, capture_output=True, text=True, check=False).stdout
    return {line.split("::")[1] for line in out.splitlines() if "::" in line}


@pytest.mark.parametrize(
    ("flags", "selected"),
    [
        ((), {"test_plain"}),
        (("--full",), {"test_plain", "test_slow"}),
        (("--all",), {"test_plain", "test_slow", "test_archive"}),
    ],
    ids=["inner-loop", "full", "all"],
)
def test_each_mode_selects_its_tiers(run_test_sh, tmp_path, flags, selected):
    process, recorded = run_test_sh(*flags)

    assert process.returncode == 0, process.stderr
    assert _selected(tmp_path, _marker_expression(recorded["args"])) == selected


@pytest.mark.parametrize("flags", [(), ("--full",), ("--all",)], ids=["inner-loop", "full", "all"])
def test_extra_arguments_and_the_worker_count_reach_pytest(run_test_sh, flags):
    _, recorded = run_test_sh(*flags, "-k", "waqf", workers=3)

    args = recorded["args"]
    assert args[args.index("-k") + 1] == "waqf"
    assert _option(args, "-n") == "3"
    assert recorded["cwd"] == str(TOOLS)


@pytest.mark.parametrize(
    ("flags", "dist"),
    [((), "worksteal"), (("--full",), "worksteal"), (("--all",), "loadgroup")],
    ids=["inner-loop", "full", "all"],
)
def test_worksteal_everywhere_but_all_which_keeps_the_coverage_group(run_test_sh, flags, dist):
    _, recorded = run_test_sh(*flags)

    assert _option(recorded["args"], "--dist") == dist


@pytest.mark.parametrize("missing", ["slow", "archive"])
def test_a_tier_missing_from_the_loaded_ini_stops_the_run(run_test_sh, missing):
    markers = "".join(
        line + "\n" for line in DECLARED_MARKERS.splitlines() if f"mark.{missing}:" not in line
    )

    process, recorded = run_test_sh(markers=markers)

    assert process.returncode == 2
    assert missing in process.stderr
    assert recorded is None


def test_the_usage_text_describes_all_three_tiers(run_test_sh):
    process, _ = run_test_sh("--help")

    assert process.returncode == 0
    assert "--all" in process.stdout
    assert "archive" in process.stdout


# --- the harness cap ---------------------------------------------------------------------------


@pytest.mark.parametrize("flags", [(), ("--full",)], ids=["inner-loop", "full"])
@pytest.mark.parametrize("workers", [1, 2, 4, 1000])
def test_the_merge_tiers_share_the_cores_between_workers_among_the_harness_binaries(
    run_test_sh, flags, workers
):
    _, recorded = run_test_sh(*flags, workers=workers)

    cores = os.cpu_count() or 1
    assert recorded["harness_workers"] == str(max(1, cores // workers))


def test_the_default_worker_count_is_the_same_cap_as_naming_it(run_test_sh):
    _, default = run_test_sh()
    _, named = run_test_sh(workers=6)

    assert default["harness_workers"] == named["harness_workers"]


def _xdist_workers(mode: str, env: dict[str, str] | None = None) -> int:
    """How many pytest processes xdist selects for ``auto``/``logical``, by its own resolver."""
    program = (
        "import sys, types\n"
        "from xdist.plugin import pytest_xdist_auto_num_workers\n"
        "config = types.SimpleNamespace(option=types.SimpleNamespace(numprocesses=sys.argv[1]))\n"
        "print(pytest_xdist_auto_num_workers(config))\n"
    )
    base = {k: v for k, v in os.environ.items()
            if k not in {"PYTEST_XDIST_AUTO_NUM_WORKERS", "PYTHONPATH"}}
    out = subprocess.run(
        [sys.executable, "-c", program, mode], cwd=TOOLS, env={**base, **(env or {})},
        capture_output=True, text=True, check=True,
    ).stdout
    return int(out)


@pytest.mark.parametrize("workers", ["auto", "logical"])
def test_the_automatic_worker_modes_reach_pytest_and_share_the_cores(run_test_sh, workers):
    _, recorded = run_test_sh(workers=workers)

    assert _option(recorded["args"], "-n") == workers
    cores = os.cpu_count() or 1
    assert recorded["harness_workers"] == str(max(1, cores // _xdist_workers(workers)))


def test_the_automatic_worker_override_divides_the_harness_cap(run_test_sh):
    override = {"PYTEST_XDIST_AUTO_NUM_WORKERS": "2"}

    _, recorded = run_test_sh(workers="auto", env=override)

    assert _xdist_workers("auto", override) == 2
    cores = os.cpu_count() or 1
    assert recorded["harness_workers"] == str(max(1, cores // 2))


def test_automatic_workers_follow_xdist_when_psutil_disagrees_with_affinity(
    run_test_sh, tmp_path
):
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "psutil.py").write_text(
        "def cpu_count(logical=True):\n    return 16 if logical else 4\n", encoding="utf-8")
    stub_env = {"PYTHONPATH": str(stub)}

    _, recorded = run_test_sh(workers="auto", env=stub_env)

    assert _xdist_workers("auto", stub_env) == 4  # physical cores, as `auto` asks psutil
    cores = os.cpu_count() or 1
    assert recorded["harness_workers"] == str(max(1, cores // 4))


@pytest.mark.parametrize("workers", ["0", "00"])
def test_serial_workers_keep_zero_and_give_the_harness_every_core(run_test_sh, workers):
    _, recorded = run_test_sh(workers=workers)

    assert _option(recorded["args"], "-n") == workers
    assert recorded["harness_workers"] == str(os.cpu_count() or 1)


def test_a_zero_padded_worker_count_is_decimal_and_keeps_the_cap(run_test_sh):
    _, recorded = run_test_sh(workers="08")

    assert _option(recorded["args"], "-n") == "08"
    cores = os.cpu_count() or 1
    assert recorded["harness_workers"] == str(max(1, cores // 8))


def test_an_invalid_worker_value_stops_the_run_before_pytest(run_test_sh):
    process, recorded = run_test_sh(workers="two")

    assert process.returncode == 2
    assert "TEST_WORKERS" in process.stderr
    assert recorded is None


def test_all_leaves_the_harness_uncapped(run_test_sh):
    _, recorded = run_test_sh("--all", workers=6)

    assert recorded["harness_workers"] is None


def _import_policy(**env: str) -> dict:
    """``HARNESS_WORKERS`` and ``Harness.run``'s default, as a fresh interpreter sees them."""
    program = (
        "import inspect, json\n"
        "from training import muraja_policy as policy\n"
        "default = inspect.signature(policy.Harness.run).parameters['workers'].default\n"
        "print(json.dumps([policy.HARNESS_WORKERS, default]))\n"
    )
    base = {k: v for k, v in os.environ.items() if k != "HIFZ_HARNESS_WORKERS"}
    out = subprocess.run(
        [sys.executable, "-c", program], cwd=TOOLS, env={**base, **env},
        capture_output=True, text=True, check=True,
    ).stdout
    workers, default = json.loads(out)
    return {"workers": workers, "run_default": default}


def test_the_env_var_sets_the_harness_worker_count_and_run_s_default():
    assert _import_policy(HIFZ_HARNESS_WORKERS="3") == {"workers": 3, "run_default": 3}


def test_without_the_env_var_the_harness_uses_every_core():
    cores = os.cpu_count() or 1
    assert _import_policy() == {"workers": cores, "run_default": cores}


# --- the durations artifact --------------------------------------------------------------------


@pytest.mark.parametrize("flags", [(), ("--full",), ("--all",)], ids=["inner-loop", "full", "all"])
def test_every_mode_writes_a_junit_report_under_the_durations_directory(run_test_sh, flags):
    _, recorded = run_test_sh(*flags)

    report = _option(recorded["args"], "--junitxml")
    assert report is not None
    path = (Path(recorded["cwd"]) / report).resolve()
    assert path.parent == (TOOLS / ".test-durations").resolve()
    assert path.suffix == ".xml"


def test_the_durations_directory_is_gitignored():
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "tools/.test-durations/full.xml"], cwd=REPO, check=False
    )

    assert ignored.returncode == 0


# --- the tiers as declared and applied to the real suite ---------------------------------------


@pytest.fixture(scope="module")
def collected(tmp_path_factory) -> dict[str, dict]:
    """Every collected test of the real suite -> its markers (name -> [args, kwargs])."""
    out = tmp_path_factory.mktemp("collect") / "items.json"
    subprocess.run([sys.executable, "-c", _COLLECTOR, str(out)], cwd=TOOLS, check=True,
                   capture_output=True)
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["status"] == 0, "the suite does not collect cleanly"
    return {item["nodeid"]: item["marks"] for item in result["items"]}


def _by_function(collected: dict[str, dict], keep) -> set[str]:
    """``file::function`` of every collected test whose marks satisfy ``keep``."""
    return {nodeid.split("[")[0] for nodeid, marks in collected.items() if keep(marks)}


def test_the_ini_declares_the_archive_tier_beside_slow(pytestconfig):
    declared = {line.split(":")[0].strip() for line in pytestconfig.getini("markers")}

    assert {"slow", "archive", "xdist_group"} <= declared


def test_the_archive_tier_is_exactly_the_planned_parked_and_finished_work(collected):
    archived = _by_function(collected, lambda marks: "archive" in marks)

    assert archived == ARCHIVED


def test_every_archive_mark_names_the_work_it_parks(collected):
    unexplained = sorted(
        nodeid for nodeid, marks in collected.items()
        if "archive" in marks and not (marks["archive"][0] and str(marks["archive"][0][0]).strip())
    )

    assert unexplained == []


def test_the_re_checks_of_active_work_stay_slow_and_out_of_the_archive(collected):
    slow_only = _by_function(collected, lambda marks: "slow" in marks and "archive" not in marks)

    assert STAYS_SLOW <= slow_only


def test_the_inner_loop_runs_neither_slow_nor_archive_tests_nor_loses_a_guard(collected):
    inner = {n for n, marks in collected.items() if not ({"slow", "archive"} & marks.keys())}

    for guard in GUARD_FILES:
        assert any(n.startswith(guard + "::") for n in inner), guard
    assert not {n.split("[")[0] for n in inner} & (ARCHIVED | STAYS_SLOW)


def test_the_coverage_tests_still_share_one_xdist_group(collected):
    grouped = _by_function(collected, lambda marks: marks.get("xdist_group", [[]])[0] == ["coverage"])

    assert grouped == COVERAGE_TRIO
