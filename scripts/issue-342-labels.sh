#!/usr/bin/env bash
# issue-342-labels.sh — #342: the real-run label pass for the clean-tlog labeller.
#
# Mac side, from the worktree root:
#   scripts/issue-342-labels.sh gate [launch|check|fetch DIR]
#   scripts/issue-342-labels.sh run  [launch|check|fetch DIR]
#
# `gate` labels a seeded sample of fresh.look twice (real and all-agree window agreement) and
# stops on a sanity rail; `run` labels the owner-approved walk prefix and writes the label
# set. Both stage this branch as a bundle on cuda-dev, hold /root/scratch/gpu.lock and run
# detached under setsid, so the job survives the ssh session. `run launch` takes the
# owner-approved numbers from the environment: ROWS (the walk prefix N), MARGIN (the unsure
# threshold) and CAP (max sukun frames); `check` and `fetch` take none. Every shard's finished
# group lives per commit outside the staged clone, so a killed run resumes where it stopped.
# A finished run's `check` first requires the runner's recorded exit status (`logs/run.exit`)
# to be zero: a nonzero status is the runner's own failure (e.g. publication raised after the
# sub-op summary was written) and is returned as-is, so clean diagnostics can never turn a
# failed run into success. It then reads `$ROOT/subops.json` and fails loudly when the mapping
# loss (uncovered + neighbour lost sub ops) is non-zero: exit 2, the run CLI's rail code; a
# missing or unparseable summary is exit 1. Blank and third-class losses are reported, never
# failed on.
# Fetch brings back the gate report or the label set's shards, manifest, provenance, ident
# facts (`ident.jsonl.gz`) and the sub-op summary (`subops.json`).
set -euo pipefail

HOST=${HOST:-root@cuda-dev}
CONDA=${CONDA:-/root/miniconda3/etc/profile.d/conda.sh}
ENV_NAME=${ENV_NAME:-hifzguide}
REPO_DIR=${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
ROOT=${ISSUE_ROOT:-/root/scratch/issue-342-labels}
LOGS=$ROOT/logs
REPO=$ROOT/repo
CACHE=$ROOT/cache
LOOK=tools/tadabur/tlog/fresh/look.jsonl
ROWS=${ROWS:-}
MARGIN=${MARGIN:-}
CAP=${CAP:-}
REVISION=

job=${1:-}
action=${2:-}
destination=${3:-}

remote() { ssh -n "$HOST" "$@"; }

usage() {
  cat >&2 <<'USAGE'
usage: scripts/issue-342-labels.sh gate [launch|check|fetch DIR]
       ROWS=N MARGIN=T CAP=C scripts/issue-342-labels.sh run [launch|check|fetch DIR]
USAGE
  exit 2
}

stage_repo() {
  local branch sha
  branch=$(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD)
  sha=$(git -C "$REPO_DIR" rev-parse HEAD)
  REVISION=$sha
  [ "$branch" = HEAD ] && branch=HEAD
  remote "mkdir -p '$ROOT' '$LOGS' '$CACHE' && rm -rf '$REPO' '$ROOT/repo.bundle'"
  git -C "$REPO_DIR" bundle create - "$branch" | ssh "$HOST" "cat > '$ROOT/repo.bundle'"
  if [ "$branch" = HEAD ]; then
    remote "git clone -q '$ROOT/repo.bundle' '$REPO'"
  else
    remote "git clone -q -b '$branch' '$ROOT/repo.bundle' '$REPO'"
  fi
  remote "rm -f '$ROOT/repo.bundle' && test \"\$(git -C '$REPO' rev-parse HEAD)\" = '$sha'" \
    || { echo "the box's clone is not $sha" >&2; return 1; }
}

check_numbers() {
  if [ -z "$MARGIN" ] || [ -z "$CAP" ]; then
    echo "$job needs MARGIN and CAP in the environment" >&2
    exit 2
  fi
  if [ "$job" = run ] && [ -z "$ROWS" ]; then
    echo "run needs ROWS in the environment too (owner-approved after the gate)" >&2
    exit 2
  fi
}

runner_command() {
  case "$job" in
    gate)
      echo "flock /root/scratch/gpu.lock timeout 86400 python -u -m training.tlog_label_run gate --look '$REPO/$LOOK' --cache-dir '$CACHE' --out '$ROOT/gate-report.json' --unsure-margin '$MARGIN' --max-sukun-frames '$CAP'
code=\$?
echo \"\$code\" > '$LOGS/$job.exit'
printf 'labels gate done %s exit %s\\n' \"\$(date -u +%FT%TZ)\" \"\$code\" > '$LOGS/$job.done'
exit \$code" ;;
    run)
      echo "flock /root/scratch/gpu.lock timeout 172800 python -u -m training.tlog_label_run run --rows '$ROWS' --unsure-margin '$MARGIN' --max-sukun-frames '$CAP' --out-dir '$ROOT/labels' --groups-dir '$ROOT/groups-$REVISION' --cache-dir '$CACHE' --subops-report '$ROOT/subops.json'
code=\$?
echo \"\$code\" > '$LOGS/$job.exit'
printf 'labels run done %s exit %s\\n' \"\$(date -u +%FT%TZ)\" \"\$code\" > '$LOGS/$job.done'
exit \$code" ;;
  esac
}

write_runner() {
  remote "cat > '$ROOT/run-$job.sh' <<'SH'
#!/usr/bin/env bash
set -uo pipefail
source '$CONDA'
conda activate $ENV_NAME
cd '$REPO/tools' || exit 1
$(runner_command)
SH
chmod +x '$ROOT/run-$job.sh'"
}

check_run_subops() {
  # The owner-approved stop: mapping loss (uncovered + neighbour lost sub ops) must be zero.
  # blank and third-class losses are reported, never failed on.
  local json counts uncovered neighbour blank third mapping
  if ! json=$(remote "cat '$ROOT/subops.json'" 2>/dev/null) || [ -z "$json" ]; then
    echo "FAIL: $HOST:$ROOT/subops.json is missing; no sub-op counts to judge" >&2
    return 1
  fi
  counts=$(printf '%s' "$json" | python3 -c '
import json, sys
summary = json.load(sys.stdin)
causes = summary["by_cause"]
print(causes["uncovered"], causes["neighbour"], causes["blank"],
      causes["third_class"], summary["mapping_loss"])
')
  read -r uncovered neighbour blank third mapping <<< "$counts"
  echo "sub ops: uncovered=$uncovered neighbour=$neighbour (blank=$blank third_class=$third)"
  if [ "$mapping" -gt 0 ]; then
    echo "FAIL: mapping loss $mapping (uncovered+neighbour) -- the owner-approved stop" >&2
    return 2
  fi
}

check_finished_run() {
  # The runner's own exit status is authoritative: the summary is written before publication,
  # so clean diagnostics do not prove the label set exists.
  local status
  if ! status=$(remote "cat '$LOGS/run.exit'" 2>/dev/null) || [ -z "$status" ]; then
    echo "FAIL: $HOST:$LOGS/run.exit is missing; the runner's completion is unrecorded" >&2
    return 1
  fi
  case "$status" in
    ''|*[!0-9]*)
      echo "FAIL: $HOST:$LOGS/run.exit holds '$status', not an exit status" >&2
      return 1 ;;
  esac
  if [ "$status" -ne 0 ]; then
    echo "FAIL: the runner exited $status; the label set was not published" >&2
    check_run_subops || true
    return "$status"
  fi
  check_run_subops
}

case "$job" in
  gate|run) ;;
  *) usage ;;
esac

case "$action" in
  launch)
    check_numbers
    stage_repo
    write_runner
    remote "rm -f '$LOGS/$job.exit' '$LOGS/$job.done' '$LOGS/$job.pid' '$LOGS/$job.out' '$ROOT/subops.json'
            setsid bash '$ROOT/run-$job.sh' </dev/null >'$LOGS/$job.out' 2>&1 &
            echo \$! > '$LOGS/$job.pid'"
    echo "job started on $HOST"
    echo "  pid:  $(remote "cat '$LOGS/$job.pid'")"
    echo "  log:  $HOST:$LOGS/$job.out"
    echo "  done: $HOST:$LOGS/$job.done (exit in $LOGS/$job.exit; absent while running)"
    echo "  check with: scripts/issue-342-labels.sh $job check" ;;
  check)
    if remote "test -f '$LOGS/$job.done'"; then
      echo "done: $(remote "cat '$LOGS/$job.done'")"
      if [ "$job" = run ]; then
        check_finished_run
      fi
    else
      echo "running (pid $(remote "cat '$LOGS/$job.pid' 2>/dev/null || echo unknown"))"
      remote "tail -n 3 '$LOGS/$job.out' 2>/dev/null || true"
    fi ;;
  fetch)
    [ -n "$destination" ] || usage
    mkdir -p "$destination"
    if [ "$job" = gate ]; then
      rsync -a "$HOST:$ROOT/gate-report.json" "$destination/"
    else
      mkdir -p "$destination/labels"
      rsync -a "$HOST:$ROOT/labels/" "$destination/labels/"
      rsync -a "$HOST:$ROOT/subops.json" "$destination/"
    fi
    rsync -a "$HOST:$LOGS/$job.out" "$destination/$job.log"
    echo "fetched $job outputs into $destination" ;;
  *) usage ;;
esac
