#!/usr/bin/env bash
# issue-346-arms.sh — #346: cuda-dev launcher for the clean-tlog training arms.
#
# Mac side, from the worktree root:
#   ARM=control scripts/issue-346-arms.sh timing [launch|check|fetch DIR]
#   ARM=labels_sukun [PROVISIONAL_LABEL_CE_WEIGHT=W] scripts/issue-346-arms.sh timing \
#       [launch|check|fetch DIR]
#   ARM=control scripts/issue-346-arms.sh full [launch|check|fetch DIR]
#
# `ARM` selects the arm (`control` or `labels_sukun`; `training.arm_run` refuses dropped and
# unknown arms). `timing` runs the 200-step timing gate (`--time-steps`), writing timing.json
# and no checkpoint; it passes `--provisional-steps` / `--provisional-label-ce-weight` only
# for the fields still null in the selected arm file, so once #345 registers them the timing
# report is non-provisional and licenses `full`. `full` is a launch path for the full arm
# once #345 registers `steps` and `label_ce_weight` in the arm file: it never passes the
# timing run's provisional flags, so arm_run refuses it until then. Both stage this branch as
# a bundle on cuda-dev, hold
# /root/scratch/gpu.lock and run detached under setsid, so the job survives the ssh session.
# Done markers are logs/<job>.exit and logs/<job>.done (under the arm's scratch root).
#
# `launch` verifies the staged inputs before starting anything: h448's checkpoint SHA-256
# matches the arm file, the noise pool matches its committed record
# (`training.augmentation.load_training_pool`), the label set matches the committed #342
# record, and the validation clip directory exists. `check` requires the runner's recorded
# exit status to be zero and, for a timing run, `timing.json` to exist. `fetch` copies the
# timing report and its provenance/run files (never checkpoints) plus the job log.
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
LABEL_SET=${LABEL_SET:-/root/scratch/issue-342-labels/2026-12-07-full-r2/labels/labels.manifest.json}
LABEL_SET_ROOT=${LABEL_SET_ROOT:-$(dirname "$LABEL_SET")}
LABEL_RUN_ID=${LABEL_RUN_ID:-2026-12-07-full-r2}
TIMEOUT=${TIMEOUT:-21600}
REVISION=

job=${1:-}
action=${2:-}
destination=${3:-}

ARM_ROOT=$ROOT/$ARM
LOGS=$ARM_ROOT/logs
REPO=$ARM_ROOT/repo
MIRROR=$ARM_ROOT/mirror.git
OUT_DIR=${OUT_DIR:-$ARM_ROOT/$job}
TIMING_REPORT=${TIMING_REPORT:-$ARM_ROOT/timing/timing.json}

remote() { ssh -n "$HOST" "$@"; }

usage() {
  cat >&2 <<'USAGE'
usage: ARM=control scripts/issue-346-arms.sh timing [launch|check|fetch DIR]
       ARM=labels_sukun [PROVISIONAL_LABEL_CE_WEIGHT=W] \
           scripts/issue-346-arms.sh timing [launch|check|fetch DIR]
       ARM=control scripts/issue-346-arms.sh full [launch|check|fetch DIR]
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
  local sha base
  sha=$(git -C "$REPO_DIR" rev-parse HEAD)
  REVISION=$sha
  remote "mkdir -p '$ARM_ROOT' '$LOGS'"
  base=$(remote "git -C '$MIRROR' rev-parse --verify -q refs/heads/staged" 2>/dev/null || true)
  if [ "$base" != "$sha" ]; then
    if [ -n "$base" ] && git -C "$REPO_DIR" merge-base --is-ancestor "$base" "$sha" 2>/dev/null; then
      git -C "$REPO_DIR" bundle create - HEAD "^$base" | ssh "$HOST" "cat > '$ARM_ROOT/repo.bundle'"
      remote "git -C '$MIRROR' fetch -q '$ARM_ROOT/repo.bundle' HEAD:refs/heads/staged" \
        || { echo "could not fetch the staged increment onto $HOST" >&2; return 1; }
    else
      remote "rm -rf '$MIRROR' '$REPO' '$ARM_ROOT/repo.bundle'"
      git -C "$REPO_DIR" bundle create - HEAD | ssh "$HOST" "cat > '$ARM_ROOT/repo.bundle'"
      remote "git init -q --bare '$MIRROR' &&
              git -C '$MIRROR' fetch -q '$ARM_ROOT/repo.bundle' HEAD:refs/heads/staged" \
        || { echo "could not seed the mirror on $HOST" >&2; return 1; }
    fi
    remote "git -C '$MIRROR' symbolic-ref HEAD refs/heads/staged && rm -f '$ARM_ROOT/repo.bundle'" \
      || { echo "could not point the mirror's HEAD at the staged commit" >&2; return 1; }
  fi
  remote "rm -rf '$REPO' && git clone -q --branch staged '$MIRROR' '$REPO' &&
          test \"\$(git -C '$REPO' rev-parse HEAD)\" = '$sha'" \
    || { echo "the box's clone is not $sha" >&2; return 1; }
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
  printf '%s\n' "flock /root/scratch/gpu.lock timeout $TIMEOUT $command
code=\$?
echo \"\$code\" > '$LOGS/$job.exit'
printf 'arms %s %s done %s exit %s\\n' '$ARM' '$job' \"\$(date -u +%FT%TZ)\" \"\$code\" > '$LOGS/$job.done'
exit \$code"
}

write_runner() {
  remote "cat > '$ARM_ROOT/run-$job.sh' <<'SH'
#!/usr/bin/env bash
set -uo pipefail
source '$CONDA'
conda activate $ENV_NAME
cd '$REPO/tools' || exit 1
$(runner_command)
SH
chmod +x '$ARM_ROOT/run-$job.sh'"
}

check_finished() {
  local status
  if ! status=$(remote "cat '$LOGS/$job.exit'" 2>/dev/null) || [ -z "$status" ]; then
    echo "FAIL: $HOST:$LOGS/$job.exit is missing; the runner's completion is unrecorded" >&2
    return 1
  fi
  case "$status" in
    ''|*[!0-9]*)
      echo "FAIL: $HOST:$LOGS/$job.exit holds '$status', not an exit status" >&2
      return 1 ;;
  esac
  if [ "$status" -ne 0 ]; then
    echo "FAIL: the runner exited $status" >&2
    return "$status"
  fi
  if [ "$job" = timing ] && ! remote "test -f '$OUT_DIR/timing.json'"; then
    echo "FAIL: $HOST:$OUT_DIR/timing.json is missing after exit 0" >&2
    return 1
  fi
}

case "$job" in
  timing|full) ;;
  *) usage ;;
esac

check_arm
read_arm_fields

case "$action" in
  launch)
    check_numbers
    if remote "test -d '$OUT_DIR' && [ -n \"\$(ls -A '$OUT_DIR')\" ]"; then
      echo "out dir $HOST:$OUT_DIR is not empty: a timing run needs a fresh out dir" >&2
      exit 1
    fi
    stage_repo
    check_inputs
    write_runner
    remote "mkdir -p '$OUT_DIR'
            rm -f '$LOGS/$job.exit' '$LOGS/$job.done' '$LOGS/$job.pid' '$LOGS/$job.out'
            setsid bash '$ARM_ROOT/run-$job.sh' </dev/null >'$LOGS/$job.out' 2>&1 &
            echo \$! > '$LOGS/$job.pid'"
    echo "job started on $HOST"
    echo "  arm:  $ARM"
    echo "  pid:  $(remote "cat '$LOGS/$job.pid'")"
    echo "  log:  $HOST:$LOGS/$job.out"
    echo "  done: $HOST:$LOGS/$job.done (exit in $LOGS/$job.exit; absent while running)"
    echo "  check with: ARM=$ARM scripts/issue-346-arms.sh $job check" ;;
  check)
    if remote "test -f '$LOGS/$job.done'"; then
      echo "done: $(remote "cat '$LOGS/$job.done'")"
      check_finished
    else
      echo "running (pid $(remote "cat '$LOGS/$job.pid' 2>/dev/null || echo unknown"))"
      remote "tail -n 3 '$LOGS/$job.out' 2>/dev/null || true"
    fi ;;
  fetch)
    [ -n "$destination" ] || usage
    mkdir -p "$destination"
    if [ "$job" = timing ]; then
      for name in timing.json provenance.json run_config.json frame_manifest.json metrics.jsonl tlog_consumed.jsonl.gz; do
        if remote "test -f '$OUT_DIR/$name'"; then
          rsync -a "$HOST:$OUT_DIR/$name" "$destination/$name"
        elif [ "$name" = timing.json ] || [ "$name" = provenance.json ]; then
          echo "FAIL: $HOST:$OUT_DIR/$name is missing" >&2
          exit 1
        fi
      done
    else
      for name in provenance.json run_config.json completion.json frame_manifest.json metrics.jsonl tlog_consumed.jsonl.gz; do
        if remote "test -f '$OUT_DIR/$name'"; then
          rsync -a "$HOST:$OUT_DIR/$name" "$destination/$name"
        fi
      done
    fi
    rsync -a "$HOST:$LOGS/$job.out" "$destination/$job.log"
    echo "fetched $job outputs into $destination" ;;
  *) usage ;;
esac
