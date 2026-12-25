#!/usr/bin/env bash
# issue-409-take-decode.sh — #409: decode the kept deliberate takes with base then h448.
#
# Mac side, from the worktree root:
#   scripts/issue-409-take-decode.sh launch
#   scripts/issue-409-take-decode.sh check [RUN_ID]
#   scripts/issue-409-take-decode.sh fetch DIR [RUN_ID]
#
# Every launch stages a new immutable run directory at $ISSUE_ROOT/runs/<run_id>/ (repo, audio,
# logs) and refreshes the $ISSUE_ROOT/{repo,audio,latest} pointers; previous runs' inputs and
# outputs are never deleted, and launch refuses while the latest run is still active. The
# recordings never go through git: AUDIO_DIR is the Mac's copy (WAVs plus SHA256SUMS), verified
# locally before anything reaches the box, then copied to the run's audio directory.
set -euo pipefail

HOST=${HOST:-root@cuda-dev}
CONDA=${CONDA:-/root/miniconda3/etc/profile.d/conda.sh}
ENV_NAME=${ENV_NAME:-hifzguide}
REPO_DIR=${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
ROOT=${ISSUE_ROOT:-/root/scratch/issue-409-take-decode}
AUDIO_DIR=${AUDIO_DIR:-}
RUNS=$ROOT/runs
DECODES=tools/tadabur/deliberate_takes/decodes
OUTPUTS=(manifest.json.gz provenance.json)

remote() { ssh -n "$HOST" "$@"; }

resolve_run() {
  local id=${1:-}
  if [ -z "$id" ]; then
    id=$(remote "cat '$ROOT/latest' 2>/dev/null || true")
  fi
  if [ -n "$id" ]; then
    RUN=$RUNS/$id
  else
    RUN=$ROOT
  fi
  LOGS=$RUN/logs
}

check_active() {
  local latest
  latest=$(remote "cat '$ROOT/latest' 2>/dev/null || true")
  [ -n "$latest" ] || return 0
  if remote "test -f '$RUNS/$latest/logs/decode.done'"; then
    return 0
  fi
  if remote "pid=\$(cat '$RUNS/$latest/logs/decode.pid' 2>/dev/null) && [ -n \"\$pid\" ] && kill -0 \"\$pid\" 2>/dev/null"; then
    echo "refusing: take decode run $latest is active" >&2
    return 1
  fi
}

stage_repo() {
  local branch sha
  branch=$(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD)
  sha=$(git -C "$REPO_DIR" rev-parse HEAD)
  [ "$branch" = HEAD ] && branch=HEAD
  remote "mkdir -p '$RUN' '$LOGS'"
  git -C "$REPO_DIR" bundle create - "$branch" | ssh "$HOST" "cat > '$RUN/repo.bundle'"
  if [ "$branch" = HEAD ]; then
    remote "git clone -q '$RUN/repo.bundle' '$RUN/repo'"
  else
    remote "git clone -q -b '$branch' '$RUN/repo.bundle' '$RUN/repo'"
  fi
  remote "rm -f '$RUN/repo.bundle' && test \"\$(git -C '$RUN/repo' rev-parse HEAD)\" = '$sha'" \
    || { echo "the box's clone is not $sha" >&2; return 1; }
  remote "ln -sfn '$RUN/repo' '$ROOT/repo' && ln -sfn '$RUN/audio' '$ROOT/audio' && printf '%s\\n' '$RUN_ID' > '$ROOT/latest'"
}

copy_audio() {
  remote "mkdir -p '$RUN/audio'"
  tar -C "$AUDIO_DIR" -cf - . | ssh "$HOST" "tar -C '$RUN/audio' -xf -"
}

write_runner() {
  remote "cat > '$RUN/run-decode.sh' <<'SH'
#!/usr/bin/env bash
set -uo pipefail
code=0
source '$CONDA' || code=\$?
if [ \"\$code\" -eq 0 ]; then
  conda activate '$ENV_NAME' || code=\$?
fi
if [ \"\$code\" -eq 0 ]; then
  cd '$ROOT/repo/tools' || code=\$?
fi
if [ \"\$code\" -eq 0 ]; then
  flock /root/scratch/gpu.lock timeout 86400 python -u -m training.take_decode --audio-dir '$ROOT/audio'
  code=\$?
fi
echo \"\$code\" > '$RUN/logs/decode.exit'
printf 'take decode done %s exit %s\\n' \"\$(date -u +%FT%TZ)\" \"\$code\" > '$RUN/logs/decode.done'
exit \"\$code\"
SH
chmod +x '$RUN/run-decode.sh'"
}

preflight() {
  if [ -n "$(git -C "$REPO_DIR" status --porcelain)" ]; then
    echo "refusing: the checkout has uncommitted changes; the tree must be clean" >&2
    return 1
  fi
  if [ -z "$AUDIO_DIR" ]; then
    echo "refusing: AUDIO_DIR is unset; point it at the directory holding the owner's WAVs and SHA256SUMS" >&2
    return 1
  fi
  if [ ! -d "$AUDIO_DIR" ]; then
    echo "refusing: AUDIO_DIR $AUDIO_DIR does not exist" >&2
    return 1
  fi
  if [ ! -f "$AUDIO_DIR/SHA256SUMS" ]; then
    echo "refusing: AUDIO_DIR $AUDIO_DIR has no SHA256SUMS" >&2
    return 1
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    (cd "$AUDIO_DIR" && sha256sum -c SHA256SUMS) >&2
  else
    (cd "$AUDIO_DIR" && shasum -a 256 -c SHA256SUMS) >&2
  fi
}

hash_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

remote_hash() {
  remote "if command -v sha256sum >/dev/null 2>&1; then sha256sum '$1' | awk '{print \$1}'; else shasum -a 256 '$1' | awk '{print \$1}'; fi"
}

fetch_outputs() {
  local destination=${1:?fetch needs a destination directory}
  local id=${2:-}
  resolve_run "$id"
  local model name path tmp local_digest box_digest
  for model in base h448; do
    for name in "${OUTPUTS[@]}"; do
      if ! remote "test -f '$RUN/repo/$DECODES/$model/$name'"; then
        echo "missing $model take decode output $name on $HOST" >&2
        return 1
      fi
    done
  done
  for model in base h448; do
    mkdir -p "$destination/$model"
    for name in "${OUTPUTS[@]}"; do
      path="$destination/$model/$name"
      tmp="$path.tmp.$$"
      if ! ssh -n "$HOST" "cat '$RUN/repo/$DECODES/$model/$name'" > "$tmp"; then
        rm -f "$tmp"
        echo "failed to fetch $model take decode output $name from $HOST" >&2
        return 1
      fi
      local_digest=$(hash_file "$tmp")
      box_digest=$(remote_hash "$RUN/repo/$DECODES/$model/$name")
      if [ "$local_digest" != "$box_digest" ]; then
        rm -f "$tmp"
        echo "take decode output $model/$name digest mismatch: fetched $local_digest, box $box_digest" >&2
        return 1
      fi
      mv -f "$tmp" "$path"
      echo "$local_digest  $model/$name"
    done
  done
}

action=${1:-}
case "$action" in
  launch)
    preflight
    check_active
    RUN_ID="run-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    RUN=$RUNS/$RUN_ID
    LOGS=$RUN/logs
    stage_repo
    copy_audio
    write_runner
    remote "setsid bash '$RUN/run-decode.sh' </dev/null >'$RUN/logs/decode.out' 2>&1 &
            echo \$! > '$RUN/logs/decode.pid'"
    echo "take decode run $RUN_ID started on $HOST"
    echo "  pid:  $(remote "cat '$RUN/logs/decode.pid'")"
    echo "  log:  $HOST:$RUN/logs/decode.out"
    echo "  done: $HOST:$RUN/logs/decode.done (exit in $RUN/logs/decode.exit; absent while running)"
    echo "  check with: scripts/issue-409-take-decode.sh check $RUN_ID" ;;
  check)
    resolve_run "${2:-}"
    if remote "test -f '$RUN/logs/decode.done'"; then
      echo "done: $(remote "cat '$RUN/logs/decode.done'")"
    else
      echo "running (pid $(remote "cat '$RUN/logs/decode.pid' 2>/dev/null || echo unknown"))"
      remote "tail -n 3 '$RUN/logs/decode.out' 2>/dev/null || true"
    fi ;;
  fetch)
    fetch_outputs "${2:-}" "${3:-}" ;;
  *)
    echo "usage: $0 launch | check [RUN_ID] | fetch DIR [RUN_ID]" >&2; exit 2 ;;
esac
