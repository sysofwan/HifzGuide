#!/usr/bin/env bash
# issue-338-dial.sh — #338 phase 1: the fresh.look dial frame and the two baseline manifests.
#
# Mac side, from the worktree root:
#   scripts/issue-338-dial.sh frame               # CPU pre-flight: stage the branch, print the frame
#   scripts/issue-338-dial.sh produce launch      # carve + decode base and h448 (GPU lock)
#   scripts/issue-338-dial.sh produce check
#   scripts/issue-338-dial.sh produce fetch DIR   # pull both manifests, provenance and the log
#
# The inputs are #337's committed cut of cuda-dev scratch (only fresh.look is read; the sealed
# confirm slices are never opened). `frame` prints the skip counts and the word-parity share, so
# the 2% stop is checked before any GPU time. `produce` stages the current branch as a bundle,
# writes one log, a PID and an exit file (the done file last), and runs under setsid with stdin
# closed, so it survives the ssh session. It holds /root/scratch/gpu.lock like every GPU job.
#
# Each shard's decoded items are kept in $ROOT/groups-<commit>, outside the staged clone (which
# is replaced on every launch), so a killed, timed-out or relaunched run resumes at the shard it
# had reached. The directory is per commit: a code change starts a fresh decode rather than
# mixing two versions' margins.
set -euo pipefail

HOST=${HOST:-root@cuda-dev}
CONDA=${CONDA:-/root/miniconda3/etc/profile.d/conda.sh}
ENV_NAME=${ENV_NAME:-hifzguide}
REPO_DIR=${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
ROOT=${ISSUE_ROOT:-/root/scratch/issue-338-dial}
FRESH=${ISSUE_FRESH:-/root/scratch/issue-337-fresh}
LOGS=$ROOT/logs
REPO=$ROOT/repo
CACHE=$ROOT/cache
OUT=tools/tadabur/confidence_dial
LOOK=tools/tadabur/tlog/fresh/look.jsonl
FRESH_DIR=tools/tadabur/tlog/fresh

job=${1:-}
action=${2:-}
REVISION=

remote() { ssh -n "$HOST" "$@"; }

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

frame_arguments() {
  echo "--look '$REPO/$LOOK' --fresh-dir '$REPO/$FRESH_DIR' --ident-dir '$FRESH/ident' --decodes-dir '$FRESH/decodes'"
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

runner_command() {
  case "$job" in
    frame) echo "python -u -m training.confidence_dial_fresh frame $(frame_arguments)" ;;
    produce)
      echo "flock /root/scratch/gpu.lock timeout 86400 python -u -m training.confidence_dial_fresh produce $(frame_arguments) --cache-dir '$CACHE' --out-dir '$REPO/$OUT' --groups-dir '$ROOT/groups-$REVISION'
code=\$?
echo \"\$code\" > '$LOGS/$job.exit'
printf 'dial produce done %s exit %s\\n' \"\$(date -u +%FT%TZ)\" \"\$code\" > '$LOGS/$job.done'
exit \$code" ;;
  esac
}

case "$job" in
  frame|produce) ;;
  *) echo "usage: $0 frame | produce [launch|check|fetch DIR]" >&2; exit 2 ;;
esac

case "$action" in
  "")
    case "$job" in
      frame)
        stage_repo
        write_runner
        remote "bash '$ROOT/run-frame.sh'" ;;
      *) echo "usage: $0 produce [launch|check|fetch DIR]" >&2; exit 2 ;;
    esac ;;
  launch)
    stage_repo
    write_runner
    remote "rm -f '$LOGS/$job.exit' '$LOGS/$job.done' '$LOGS/$job.pid' '$LOGS/$job.out'
            setsid bash '$ROOT/run-$job.sh' </dev/null >'$LOGS/$job.out' 2>&1 &
            echo \$! > '$LOGS/$job.pid'"
    echo "job started on $HOST"
    echo "  pid:  $(remote "cat '$LOGS/$job.pid'")"
    echo "  log:  $HOST:$LOGS/$job.out"
    echo "  done: $HOST:$LOGS/$job.done (exit in $LOGS/$job.exit; absent while running)"
    echo "  check with: scripts/issue-338-dial.sh $job check" ;;
  check)
    if remote "test -f '$LOGS/$job.done'"; then
      echo "done: $(remote "cat '$LOGS/$job.done'")"
    else
      echo "running (pid $(remote "cat '$LOGS/$job.pid' 2>/dev/null || echo unknown"))"
      remote "tail -n 3 '$LOGS/$job.out' 2>/dev/null || true"
    fi ;;
  fetch)
    destination=${3:?fetch needs a destination directory}
    mkdir -p "$destination/base" "$destination/h448"
    rsync -a "$HOST:$REPO/$OUT/base/" "$destination/base/"
    rsync -a "$HOST:$REPO/$OUT/h448/" "$destination/h448/"
    rsync -a "$HOST:$LOGS/$job.out" "$destination/$job.log"
    echo "fetched both manifests, their provenance and $job.log into $destination" ;;
  *) echo "usage: $0 $job [launch|check|fetch DIR]" >&2; exit 2 ;;
esac
