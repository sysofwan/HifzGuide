#!/usr/bin/env bash
#
# The suite's one entry point (see tools/README.md "Tests").
#
#   scripts/test.sh            # inner loop: every test except the `slow` and `archive` tiers
#   scripts/test.sh --full     # merge gate: every test except `archive`
#   scripts/test.sh --all      # everything, `archive` included: weekly on an idle machine
#   scripts/test.sh -k waqf    # extra args go to pytest
#
# Threads are pinned to one per worker: with xdist, unpinned BLAS/torch pools oversubscribe
# the CPU (measured: heavy single tests 2-10x slower under xdist). Workers default to 6 — room
# for the editor and one other run on a 10-core laptop. Each worker also caps the Muraja
# harness's binaries (`HIFZ_HARNESS_WORKERS`) at its share of the cores: uncapped, every worker
# forks `cpu_count` binaries and the suite oversubscribes the machine several times over.
# `--all` runs alone for hours, so it leaves the harness uncapped. `--durations=30` and a junit
# report under `tools/.test-durations/` are the baseline for the next speed complaint.

set -euo pipefail

usage() {
    cat <<'USAGE'
scripts/test.sh [--full | --all] [pytest args...]

  (no args)  inner loop: every test except the `slow` and `archive` tiers
  --full     merge gate: every test except the `archive` tier (first argument only)
  --all      every test, the `archive` tier included: weekly on an idle machine, and
             before resuming parked work (first argument only)

Env: TEST_WORKERS (default 6), TEST_PYTHON (default: this worktree's .venv-test, else the
primary checkout's, else `python`)
USAGE
}

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# The loop provisions one test venv in the primary checkout, not one per worktree.
primary_root="$repo_root"
if common_dir="$(git -C "$repo_root" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"; then
    primary_root="$(dirname "$common_dir")"
fi

if [ -n "${TEST_PYTHON:-}" ]; then
    python="$TEST_PYTHON"
elif [ -x "$repo_root/.venv-test/bin/python" ]; then
    python="$repo_root/.venv-test/bin/python"
elif [ -x "$primary_root/.venv-test/bin/python" ]; then
    python="$primary_root/.venv-test/bin/python"
else
    python=python
fi

mode=inner
case "${1:-}" in
    --full) mode=full; shift ;;
    --all) mode=all; shift ;;
    -h|--help) usage; exit 0 ;;
esac

cd "$repo_root/tools"

if ! "$python" -c "import xdist" 2>/dev/null; then
    echo "scripts/test.sh: pytest-xdist is not installed for $python" >&2
    echo "  install it (pip install -r tools/requirements-test.txt) or set TEST_PYTHON" >&2
    exit 2
fi

# A wrong rootdir (an ini file not loaded) silently costs a tier: `-m "not slow ..."` would then
# filter against nothing and the server-side regeneration tests would run in the inner loop.
# `--markers` exits non-zero in pytest 9 even on success, so the text, not the status, is read.
markers="$("$python" -m pytest --markers 2>/dev/null || true)"
for tier in slow archive; do
    case "$markers" in
        *"@pytest.mark.$tier:"*) ;;
        *)
            echo "scripts/test.sh: the \`$tier\` tier is not declared for $PWD (tools/pytest.ini not loaded)" >&2
            exit 2
            ;;
    esac
done

workers="${TEST_WORKERS:-6}"

# xdist's worker argument: a positive count, `auto`/`logical`, or `0` (serial). Refuse anything
# else here rather than let the harness-share arithmetic fail; pytest still gets the mode as given.
if [ "$workers" != auto ] && [ "$workers" != logical ] && ! [[ "$workers" =~ ^[0-9]+$ ]]; then
    echo "scripts/test.sh: TEST_WORKERS must be a count, 0, auto or logical (got '$workers')" >&2
    exit 2
fi

case "$mode" in
    inner) set -- -m "not slow and not archive" "$@" ;;
    full) set -- -m "not archive" "$@" ;;
esac

# `--all` keeps `loadgroup` so the grouped coverage trio still shares one build (it is the only
# distributor that honours `xdist_group`). No grouped test is left in the merge tiers, and
# there `worksteal` rebalances the tail a long test would otherwise pin to one worker.
if [ "$mode" = all ]; then
    dist=loadgroup
else
    dist=worksteal
    # The share divides the logical cores by the pytest processes xdist actually forks, so ask
    # xdist's own resolver for `auto`/`logical` (it honours PYTEST_XDIST_AUTO_NUM_WORKERS and
    # psutil before affinity). A count is decimal as xdist reads it, not bash's octal; any zero
    # (or the resolver's) is one process.
    case "$workers" in
        auto|logical)
            processes="$("$python" -c 'import sys, types
from xdist.plugin import pytest_xdist_auto_num_workers
mode = sys.argv[1]
config = types.SimpleNamespace(option=types.SimpleNamespace(numprocesses=mode))
print(pytest_xdist_auto_num_workers(config))' "$workers")"
            ;;
        *) processes=$((10#$workers)) ;;
    esac
    cores="$("$python" -c 'import os; print(os.cpu_count() or 1)')"
    [ "$processes" -ge 1 ] || processes=1
    share=$(( cores / processes ))
    [ "$share" -ge 1 ] || share=1
    export HIFZ_HARNESS_WORKERS="$share"
fi

mkdir -p .test-durations

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "$python" -m pytest -q -p no:cacheprovider \
    -n "$workers" --dist "$dist" --durations=30 \
    --junitxml=".test-durations/$mode.xml" "$@"
