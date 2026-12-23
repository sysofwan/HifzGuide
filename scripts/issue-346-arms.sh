#!/usr/bin/env bash
# issue-346-arms.sh — #346: cuda-dev launcher for the clean-tlog training arms.
#
# Mac side, from the worktree root:
#   TIMING_STEPS=600 ARM=control scripts/issue-346-arms.sh timing [launch|check|fetch DIR]
#   TIMING_STEPS=600 ARM=labels_sukun scripts/issue-346-arms.sh timing \
#       [launch|check|fetch DIR]
#   ARM=control scripts/issue-346-arms.sh full [launch|check|fetch DIR]
#
# `ARM` selects the arm (`control` or `labels_sukun`; `training.arm_run` refuses dropped and
# unknown arms). `timing` runs `TIMING_STEPS` steps (default 200), writing timing.json and no
# checkpoint; it passes `--provisional-steps` / `--provisional-label-ce-weight` only for a
# field that is null in the selected arm file, so with the arm files' final registered
# values (steps 15,060 from the 2026-12-23 launch readout; label_ce_weight 0.25) the report is
# non-provisional. A 200-step run is a smoke check only, not launch evidence: for the
# registered pair run each arm with `TIMING_STEPS=600`, require a passing
# `training.arm_timing_readout --launch ROOT`, and set the final shared steps (min over both
# arms of floor(0.9 x 149,543 / tlog rows per step) from the non-provisional 600-step timings)
# in the arm files before `full`. `full` is a launch path for the full arm once `steps` and
# `label_ce_weight` are filled in the arm file: it never passes the timing run's provisional
# flags, so arm_run refuses a null one. Both stage this branch as
# a bundle on cuda-dev, hold /root/scratch/gpu.lock and run detached under setsid, so the job
# survives the ssh session. Each launch gets its own run directory (`runs/<run-id>/` for the
# checkout, runner script, log and done markers) and publishes `jobs/<job>.record` with the
# actual output directory, pid and paths; `check` and `fetch` resolve from that record. Staging
# and the launch itself (active-run check, fresh output reservation, record publication and
# `setsid`) are each one remote operation serialized by the arm's `launch.lock`, so two
# overlapping launches cannot share an output directory or overwrite each other's record.
# The detached runner does not inherit the lock descriptor, and it waits on a start gate that
# is released only after the record is published, so a failed publication kills the runner
# instead of starting training untracked.
#
# `launch` verifies the staged inputs before starting anything: h448's checkpoint SHA-256
# matches the arm file, the noise pool matches its committed record
# (`training.augmentation.load_training_pool`), the label set matches the committed #342
# record (the manifest path is the verified root's `labels.manifest.json`), and the
# validation clip directory exists. `check` probes liveness and then the completion marker in
# one remote call: it reports completion from the runner's recorded exit status (zero plus
# `timing.json` for a timing run) and a terminal failure only when the recorded runner is gone
# and no completion marker exists. `fetch` requires a completed
# successful run before copying the timing report and its provenance/run files (never
# checkpoints) plus the job log.
set -euo pipefail

HOST=${HOST:-root@cuda-dev}
CONDA=${CONDA:-/root/miniconda3/etc/profile.d/conda.sh}
ENV_NAME=${ENV_NAME:-hifzguide}
REPO_DIR=${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
ROOT=${ISSUE_ROOT:-/root/scratch/issue-346-arms}
ARM=${ARM:-control}
TIMING_STEPS=${TIMING_STEPS:-200}
PROVISIONAL_STEPS=${PROVISIONAL_STEPS-20000}
PROVISIONAL_LABEL_CE_WEIGHT=${PROVISIONAL_LABEL_CE_WEIGHT:-}
INIT_FROM=${INIT_FROM:-/root/scratch/issue-346-arms/inputs/h448/checkpoint.pt}
NOISE_POOL=${NOISE_POOL:-/root/scratch/issue-346-arms/inputs/noise_pool.npz}
AUDIO_ROOT=${AUDIO_ROOT:-/root/quant_subset/clips}
LABEL_SET_ROOT=${LABEL_SET_ROOT:-/root/scratch/issue-342-labels/2026-12-07-full-r2/labels}
LABEL_SET=${LABEL_SET:-$LABEL_SET_ROOT/labels.manifest.json}
LABEL_RUN_ID=${LABEL_RUN_ID:-2026-12-07-full-r2}
TIMEOUT=${TIMEOUT:-21600}
REVISION=

job=${1:-}
action=${2:-}
destination=${3:-}

if [ "$LABEL_SET" != "$LABEL_SET_ROOT/labels.manifest.json" ]; then
  echo "label set $LABEL_SET is not the verified root's $LABEL_SET_ROOT/labels.manifest.json" >&2
  exit 2
fi

ARM_ROOT=$ROOT/$ARM
JOBS=$ARM_ROOT/jobs
JOB_RECORD=$JOBS/$job.record
MIRROR=$ARM_ROOT/mirror.git
LAUNCH_LOCK=$ARM_ROOT/launch.lock
RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}
RUN_ROOT=$ARM_ROOT/runs/$RUN_ID
REPO=$RUN_ROOT/repo
LOGS=$RUN_ROOT/logs
RUNNER=$RUN_ROOT/run-$job.sh
GATE=$RUN_ROOT/$job.gate
STAGE_SCRIPT=$RUN_ROOT/stage.sh
START_SCRIPT=$RUN_ROOT/start-$job.sh
BUNDLE=$RUN_ROOT/repo.bundle
OUT_DIR=${OUT_DIR:-$ARM_ROOT/$job}
TIMING_REPORT=${TIMING_REPORT:-$ARM_ROOT/timing/timing.json}

remote() { ssh -n "$HOST" "$@"; }

usage() {
  cat >&2 <<'USAGE'
usage: TIMING_STEPS=600 ARM=control scripts/issue-346-arms.sh timing [launch|check|fetch DIR]
       TIMING_STEPS=600 ARM=labels_sukun scripts/issue-346-arms.sh timing [launch|check|fetch DIR]
       ARM=control scripts/issue-346-arms.sh full [launch|check|fetch DIR]

TIMING_STEPS defaults to 200, a smoke check; 600 is the registered timing pair's launch evidence.
USAGE
  exit 2
}

check_arm() {
  case "$ARM" in
    ''|*[!A-Za-z0-9_-]*)
      echo "ARM must be a plain arm name, not '$ARM'" >&2
      exit 2 ;;
  esac
}

read_arm_fields() {
  arm_steps=null
  arm_weight=null
  local file
  file=$REPO_DIR/tools/training/arms/$ARM.json
  [ -f "$file" ] || return 0
  read -r arm_steps arm_weight < <(python3 -c '
import json, sys
record = json.load(open(sys.argv[1], encoding="utf-8"))
print(json.dumps(record.get("steps")), json.dumps(record.get("label_ce_weight")))
' "$file")
}

check_numbers() {
  if [ "$job" = timing ]; then
    [ -n "$TIMING_STEPS" ] || { echo "timing needs TIMING_STEPS in the environment" >&2; exit 2; }
    if [ "$arm_steps" = null ] && [ -z "$PROVISIONAL_STEPS" ]; then
      echo "ARM=$ARM timing needs PROVISIONAL_STEPS in the environment (arm steps is null)" >&2
      exit 2
    fi
    if [ "$ARM" = labels_sukun ] && [ "$arm_weight" = null ] \
        && [ -z "$PROVISIONAL_LABEL_CE_WEIGHT" ]; then
      echo "ARM=labels_sukun timing needs PROVISIONAL_LABEL_CE_WEIGHT in the environment (arm label_ce_weight is null)" >&2
      exit 2
    fi
  fi
}

stage_repo() {
  local sha base mode local_bundle
  sha=$(git -C "$REPO_DIR" rev-parse HEAD)
  REVISION=$sha
  remote "mkdir -p '$ARM_ROOT' '$RUN_ROOT'"
  base=$(remote "git --git-dir='$MIRROR' rev-parse --verify -q refs/heads/staged" 2>/dev/null || true)
  if [ "$base" = "$sha" ]; then
    if ! ssh "$HOST" "cat > '$STAGE_SCRIPT' && flock '$LAUNCH_LOCK' bash '$STAGE_SCRIPT' '$sha' '$MIRROR' '$REPO' </dev/null" <<'SH'
rm -rf "$3" && git --git-dir="$2" clone -q --branch staged "$2" "$3" &&
  test "$(git -C "$3" rev-parse HEAD)" = "$1"
SH
    then
      echo "the box's clone is not $sha" >&2
      return 1
    fi
    return 0
  fi
  local_bundle=$(mktemp "${TMPDIR:-/tmp}/issue-346-bundle.XXXXXX")
  if [ -n "$base" ] && git -C "$REPO_DIR" merge-base --is-ancestor "$base" "$sha" 2>/dev/null; then
    mode=incremental
    git -C "$REPO_DIR" bundle create "$local_bundle" HEAD "^$base"
  else
    mode=full
    git -C "$REPO_DIR" bundle create "$local_bundle" HEAD
  fi
  if ! ssh "$HOST" "cat > '$BUNDLE'" < "$local_bundle"; then
    rm -f "$local_bundle"
    echo "could not upload the bundle to $HOST:$BUNDLE" >&2
    return 1
  fi
  rm -f "$local_bundle"
  if ! ssh "$HOST" "cat > '$STAGE_SCRIPT' && flock '$LAUNCH_LOCK' bash '$STAGE_SCRIPT' '$sha' '$base' '$MIRROR' '$BUNDLE' '$REPO' '$mode' </dev/null" <<'SH'
if [ "$6" = incremental ] && ! git --git-dir="$3" cat-file -e "$2^{commit}" 2>/dev/null; then
  echo "the mirror lost $2 while staging $1; rerun the launch" >&2
  exit 2
fi
if [ "$6" = incremental ]; then
  git --git-dir="$3" fetch -q "$4" "+HEAD:refs/heads/staged" || exit 1
else
  rm -rf "$3" "$5"
  git init -q --bare "$3" || exit 1
  git --git-dir="$3" fetch -q "$4" "+HEAD:refs/heads/staged" || exit 1
fi
git --git-dir="$3" symbolic-ref HEAD refs/heads/staged || exit 1
rm -f "$4"
rm -rf "$5"
git --git-dir="$3" clone -q --branch staged "$3" "$5" || exit 1
test "$(git -C "$5" rev-parse HEAD)" = "$1"
SH
  then
    echo "could not stage $sha on $HOST" >&2
    return 1
  fi
}

check_inputs() {
  local arm_file=$REPO_DIR/tools/training/arms/$ARM.json init_sha actual_sha
  if [ ! -f "$arm_file" ]; then
    echo "no arm file $arm_file: arm_run refuses unknown and dropped arms" >&2
    return 1
  fi
  init_sha=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["init_sha256"])' "$arm_file")
  if ! remote "test -f '$INIT_FROM'"; then
    echo "missing h448 checkpoint on $HOST: $INIT_FROM" >&2
    return 1
  fi
  actual_sha=$(remote "sha256sum '$INIT_FROM' | cut -d' ' -f1")
  if [ "$actual_sha" != "$init_sha" ]; then
    echo "h448 checkpoint $INIT_FROM is $actual_sha, not $init_sha" >&2
    return 1
  fi
  if ! remote "test -f '$NOISE_POOL'"; then
    echo "missing noise pool on $HOST: $NOISE_POOL (rebuild with training.augmentation noise-pool)" >&2
    return 1
  fi
  if ! remote "source '$CONDA' && conda activate $ENV_NAME && cd '$REPO/tools' && python -c 'from pathlib import Path; from training.augmentation import load_training_pool; load_training_pool(Path(\"$NOISE_POOL\"))'"; then
    echo "noise pool $NOISE_POOL does not match its committed record" >&2
    return 1
  fi
  if ! remote "cd '$LABEL_SET_ROOT' && grep -Ev '(run\.log|subops\.json)$' '$REPO/tools/training/label_run/$LABEL_RUN_ID/SHA256SUMS' | sha256sum -c --quiet -"; then
    echo "label set $LABEL_SET_ROOT does not match the committed record $LABEL_RUN_ID" >&2
    return 1
  fi
  if ! remote "test -d '$AUDIO_ROOT' && ls '$AUDIO_ROOT'/*.wav >/dev/null 2>&1"; then
    echo "validation clip directory missing or empty on $HOST: $AUDIO_ROOT" >&2
    return 1
  fi
}

arm_args() {
  local args
  args="--out-dir '$OUT_DIR' --audio-root '$AUDIO_ROOT' --noise-pool '$NOISE_POOL' --init-from '$INIT_FROM' --label-set '$LABEL_SET'"
  if [ "$ARM" = labels_sukun ]; then
    args="$args --label-run-id '$LABEL_RUN_ID'"
  fi
  printf '%s' "$args"
}

runner_command() {
  local command
  case "$job" in
    timing)
      command="python -u -m training.arm_run '$ARM' $(arm_args) --time-steps '$TIMING_STEPS'"
      if [ "$arm_steps" = null ] && [ -n "$PROVISIONAL_STEPS" ]; then
        command="$command --provisional-steps '$PROVISIONAL_STEPS'"
      fi
      if [ "$ARM" = labels_sukun ] && [ "$arm_weight" = null ] \
          && [ -n "$PROVISIONAL_LABEL_CE_WEIGHT" ]; then
        command="$command --provisional-label-ce-weight '$PROVISIONAL_LABEL_CE_WEIGHT'"
      fi ;;
    full)
      command="python -u -m training.arm_run '$ARM' $(arm_args) --timing '$TIMING_REPORT'" ;;
  esac
  printf 'flock /root/scratch/gpu.lock timeout %s %s\n' "$TIMEOUT" "$command"
}

write_runner() {
  remote "mkdir -p '$RUN_ROOT' '$LOGS'
          cat > '$RUNNER' <<'SH'
#!/usr/bin/env bash
set -uo pipefail
finish() {
  local code=\$?
  trap - EXIT
  echo \"\$code\" > '$LOGS/$job.exit'
  printf 'arms %s %s done %s exit %s\\n' '$ARM' '$job' \"\$(date -u +%FT%TZ)\" \"\$code\" > '$LOGS/$job.done'
  exit \"\$code\"
}
trap finish EXIT
deadline=\$((SECONDS + 60))
while [ ! -f '$GATE' ]; do
  if [ \"\$SECONDS\" -ge \"\$deadline\" ]; then
    echo \"start gate '$GATE' was not released within 60s\" >&2
    exit 1
  fi
  sleep 0.05
done
source '$CONDA' || exit 1
conda activate $ENV_NAME || exit 1
cd '$REPO/tools' || exit 1
$(runner_command)
SH
          chmod +x '$RUNNER'"
}

record_field() {
  local want=$1 line
  while IFS= read -r line; do
    case "$line" in
      "$want="*) printf '%s' "${line#*=}"; return 0 ;;
    esac
  done <<<"$RECORD"
  return 1
}

load_record() {
  local rc field
  RECORD=$(remote "if [ -f '$JOB_RECORD' ]; then cat '$JOB_RECORD'; else exit 3; fi" 2>/dev/null) && rc=0 || rc=$?
  case "$rc" in
    0) ;;
    3) echo "FAIL: no job record $HOST:$JOB_RECORD; launch the job first" >&2; return 1 ;;
    *) echo "FAIL: could not read $HOST:$JOB_RECORD (ssh exit $rc)" >&2; return 1 ;;
  esac
  for field in out_dir log runner pid exit done; do
    if ! record_field "$field" >/dev/null; then
      echo "FAIL: $HOST:$JOB_RECORD has no $field" >&2
      return 1
    fi
  done
  rec_out_dir=$(record_field out_dir)
  rec_log=$(record_field log)
  rec_runner=$(record_field runner)
  rec_pid=$(record_field pid)
  rec_exit=$(record_field exit)
  rec_done=$(record_field done)
}

runner_probe() {
  local pid=$1 runner=$2 done_file=$3 state rc=0
  state=$(remote "if kill -0 '$pid' 2>/dev/null && ps -ww -p '$pid' -o args= 2>/dev/null | grep -Fq '$runner'; then echo alive; elif [ -f '$done_file' ]; then echo done; else echo dead; fi") || rc=$?
  if [ "$rc" -ne 0 ]; then return 1; fi
  printf '%s' "$state"
}

check_finished() {
  local status
  if ! status=$(remote "cat '$rec_exit'" 2>/dev/null) || [ -z "$status" ]; then
    echo "FAIL: $HOST:$rec_exit is missing; the runner's completion is unrecorded" >&2
    return 1
  fi
  case "$status" in
    ''|*[!0-9]*)
      echo "FAIL: $HOST:$rec_exit holds '$status', not an exit status" >&2
      return 1 ;;
  esac
  if [ "$status" -ne 0 ]; then
    echo "FAIL: the runner exited $status" >&2
    return "$status"
  fi
  if [ "$job" = timing ] && ! remote "test -f '$rec_out_dir/timing.json'"; then
    echo "FAIL: $HOST:$rec_out_dir/timing.json is missing after exit 0" >&2
    return 1
  fi
}

start_job() {
  local pid
  if ! pid=$(ssh "$HOST" "cat > '$START_SCRIPT' && flock --close '$LAUNCH_LOCK' bash '$START_SCRIPT' '$JOBS' '$HOST' '$OUT_DIR' '$LOGS' '$JOB_RECORD' '$RUN_ID' '$RUNNER' '$LOGS/$job.out' '$LOGS/$job.exit' '$LOGS/$job.done' '$LOGS/$job.pid' '$GATE' </dev/null" <<'SH'
jobs=$1
host=$2
out=$3
logs=$4
record=$5
run_id=$6
runner=$7
log=$8
exit_file=$9
done_file=${10}
pid_file=${11}
gate=${12}

for name in timing full; do
  old="$jobs/$name.record"
  [ -f "$old" ] || continue
  old_pid=$(grep '^pid=' "$old" | cut -d= -f2- || true)
  old_runner=$(grep '^runner=' "$old" | cut -d= -f2- || true)
  [ -n "$old_pid" ] && [ -n "$old_runner" ] || continue
  if kill -0 "$old_pid" 2>/dev/null &&
      ps -ww -p "$old_pid" -o args= 2>/dev/null | grep -Fq -- "$old_runner"; then
    echo "refusing launch: $host runner $old_pid for $name is still alive" >&2
    exit 1
  fi
done
if [ -d "$out" ] && [ -n "$(ls -A "$out")" ]; then
  echo "out dir $host:$out is not empty: a timing run needs a fresh out dir" >&2
  exit 1
fi
mkdir -p "$out" "$logs" "$jobs" || exit 1
rm -f "$exit_file" "$done_file" "$pid_file" "$log" "$gate"
tmp="$record.$run_id.tmp"
setsid bash "$runner" </dev/null >"$log" 2>&1 &
pid=$!
cleanup() {
  if [ -n "${pid:-}" ]; then
    kill -TERM -- "-$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
  fi
  rm -f "$tmp" "$gate"
}
abort() {
  cleanup
  echo "$1" >&2
  exit 1
}
signal_exit() {
  cleanup
  exit "$1"
}
trap 'signal_exit 130' INT
trap 'signal_exit 143' TERM
trap 'signal_exit 129' HUP
echo "$pid" > "$pid_file" || abort "could not write $pid_file"
printf 'run_id=%s\nout_dir=%s\nlog=%s\nrunner=%s\npid=%s\nexit=%s\ndone=%s\n' \
  "$run_id" "$out" "$log" "$runner" "$pid" "$exit_file" "$done_file" > "$tmp" \
  || abort "could not write $tmp"
mv "$tmp" "$record" || abort "could not publish $record"
touch "$gate" || abort "could not release the start gate $gate"
trap - INT TERM HUP
echo "$pid"
SH
  ); then
    return 1
  fi
  echo "job started on $HOST"
  echo "  arm:  $ARM"
  echo "  run:  $RUN_ID"
  echo "  pid:  $pid"
  echo "  log:  $HOST:$LOGS/$job.out"
  echo "  out:  $HOST:$OUT_DIR"
  echo "  done: $HOST:$LOGS/$job.done (exit in $LOGS/$job.exit; absent while running)"
  echo "  record: $HOST:$JOB_RECORD"
  echo "  check with: ARM=$ARM scripts/issue-346-arms.sh $job check"
}

main() {
case "$job" in
  timing|full) ;;
  *) usage ;;
esac

check_arm
read_arm_fields

case "$action" in
  launch)
    check_numbers
    stage_repo
    check_inputs
    write_runner
    start_job ;;
  check)
    load_record || exit 1
    if ! state=$(runner_probe "$rec_pid" "$rec_runner" "$rec_done"); then
      echo "FAIL: could not check runner state on $HOST" >&2
      exit 1
    fi
    case "$state" in
      alive)
        echo "running (pid $rec_pid)"
        remote "tail -n 3 '$rec_log' 2>/dev/null || true" ;;
      done)
        echo "done: $(remote "cat '$rec_done'")"
        check_finished ;;
      dead)
        echo "FAIL: runner $rec_pid is not alive and $HOST:$rec_done is missing; the job ended without a completion record" >&2
        exit 1 ;;
      *)
        echo "FAIL: unexpected runner state '$state' on $HOST" >&2
        exit 1 ;;
    esac ;;
  fetch)
    [ -n "$destination" ] || usage
    load_record || exit 1
    if ! remote "test -f '$rec_done'"; then
      echo "FAIL: $job is not complete on $HOST: $rec_done is missing" >&2
      exit 1
    fi
    check_finished || exit 1
    mkdir -p "$destination"
    if [ "$job" = timing ]; then
      for name in timing.json provenance.json run_config.json frame_manifest.json metrics.jsonl tlog_consumed.jsonl.gz; do
        if remote "test -f '$rec_out_dir/$name'"; then
          rsync -a "$HOST:$rec_out_dir/$name" "$destination/$name"
        elif [ "$name" = timing.json ] || [ "$name" = provenance.json ]; then
          echo "FAIL: $HOST:$rec_out_dir/$name is missing" >&2
          exit 1
        fi
      done
    else
      for name in provenance.json run_config.json completion.json frame_manifest.json metrics.jsonl tlog_consumed.jsonl.gz; do
        if remote "test -f '$rec_out_dir/$name'"; then
          rsync -a "$HOST:$rec_out_dir/$name" "$destination/$name"
        fi
      done
    fi
    rsync -a "$HOST:$rec_log" "$destination/$job.log"
    echo "fetched $job outputs into $destination" ;;
  *) usage ;;
esac
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi
