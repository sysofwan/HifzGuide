#!/usr/bin/env bash
# issue-409-take-decode.sh — #409: decode the kept deliberate takes with base then h448.
#
# Mac side, from the worktree root:
#   scripts/issue-409-take-decode.sh launch
#   scripts/issue-409-take-decode.sh check
#   scripts/issue-409-take-decode.sh fetch DIR
#
# One ISSUE_ROOT is one run: launch claims $ISSUE_ROOT with one atomic mkdir before staging
# anything, and refuses when the claim already exists, whatever state that run is in (name a new
# ISSUE_ROOT to try again). Nothing on the box is ever deleted. The recordings never go through
# git: AUDIO_DIR is the Mac's copy (WAVs plus SHA256SUMS), verified locally before anything
# reaches the box, then copied to $ISSUE_ROOT/audio.
set -euo pipefail

HOST=${HOST:-root@cuda-dev}
CONDA=${CONDA:-/root/miniconda3/etc/profile.d/conda.sh}
ENV_NAME=${ENV_NAME:-hifzguide}
REPO_DIR=${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
ROOT=${ISSUE_ROOT:-/root/scratch/issue-409-take-decode}
AUDIO_DIR=${AUDIO_DIR:-}
LOGS=$ROOT/logs
REPO=$ROOT/repo
AUDIO=$ROOT/audio
DECODES=tools/tadabur/deliberate_takes/decodes
OUTPUTS=(manifest.json.gz provenance.json)

remote() { ssh -n "$HOST" "$@"; }

claim_root() {
  local parent
  parent=$(dirname "$ROOT")
  if remote "mkdir -p '$parent' && mkdir '$ROOT'"; then
    return 0
  fi
  if remote "test -d '$ROOT'"; then
    echo "refusing: $ROOT already holds a take decode run; set ISSUE_ROOT to a new directory to try again" >&2
  else
    echo "refusing: could not create $ROOT on $HOST" >&2
  fi
  return 1
}

stage_repo() {
  local branch sha
  branch=$(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD)
  sha=$(git -C "$REPO_DIR" rev-parse HEAD)
  [ "$branch" = HEAD ] && branch=HEAD
  git -C "$REPO_DIR" bundle create - "$branch" | ssh "$HOST" "cat > '$ROOT/repo.bundle'"
  if [ "$branch" = HEAD ]; then
    remote "git clone -q '$ROOT/repo.bundle' '$REPO'"
  else
    remote "git clone -q -b '$branch' '$ROOT/repo.bundle' '$REPO'"
  fi
  remote "test \"\$(git -C '$REPO' rev-parse HEAD)\" = '$sha'" \
    || { echo "the box's clone is not $sha" >&2; return 1; }
}

copy_audio() {
  remote "mkdir -p '$AUDIO'"
  tar -C "$AUDIO_DIR" -cf - . | ssh "$HOST" "tar -C '$AUDIO' -xf -"
}

write_runner() {
  remote "cat > '$ROOT/run-decode.sh' <<'SH'
#!/usr/bin/env bash
set -uo pipefail
code=0
source '$CONDA' || code=\$?
if [ \"\$code\" -eq 0 ]; then
  conda activate '$ENV_NAME' || code=\$?
fi
if [ \"\$code\" -eq 0 ]; then
  cd '$REPO/tools' || code=\$?
fi
if [ \"\$code\" -eq 0 ]; then
  flock /root/scratch/gpu.lock timeout 86400 python -u -m training.take_decode --audio-dir '$AUDIO'
  code=\$?
fi
echo \"\$code\" > '$LOGS/decode.exit'
printf 'take decode done %s exit %s\\n' \"\$(date -u +%FT%TZ)\" \"\$code\" > '$LOGS/decode.done'
exit \"\$code\"
SH
chmod +x '$ROOT/run-decode.sh'"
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
  local model name path staging tmp local_digest box_digest
  for model in base h448; do
    for name in "${OUTPUTS[@]}"; do
      if [ -e "$destination/$model/$name" ]; then
        echo "refusing: destination $destination already holds $model/$name" >&2
        return 1
      fi
    done
  done
  for model in base h448; do
    for name in "${OUTPUTS[@]}"; do
      if ! remote "test -f '$REPO/$DECODES/$model/$name'"; then
        echo "missing $model take decode output $name on $HOST" >&2
        return 1
      fi
    done
  done
  staging=$(mktemp -d "${destination%/}.staging.XXXXXX")
  for model in base h448; do
    mkdir -p "$staging/$model"
    for name in "${OUTPUTS[@]}"; do
      tmp="$staging/$model/$name"
      if ! ssh -n "$HOST" "cat '$REPO/$DECODES/$model/$name'" > "$tmp"; then
        rm -rf "$staging"
        echo "failed to fetch $model take decode output $name from $HOST" >&2
        return 1
      fi
      local_digest=$(hash_file "$tmp")
      box_digest=$(remote_hash "$REPO/$DECODES/$model/$name")
      if [ "$local_digest" != "$box_digest" ]; then
        rm -rf "$staging"
        echo "take decode output $model/$name digest mismatch: fetched $local_digest, box $box_digest" >&2
        return 1
      fi
    done
  done
  for model in base h448; do
    mkdir -p "$destination/$model"
    for name in "${OUTPUTS[@]}"; do
      path="$destination/$model/$name"
      mv "$staging/$model/$name" "$path"
      echo "$(hash_file "$path")  $model/$name"
    done
  done
  rm -rf "$staging"
}

action=${1:-}
case "$action" in
  launch)
    preflight
    claim_root
    remote "mkdir -p '$LOGS'"
    stage_repo
    copy_audio
    write_runner
    remote "setsid bash '$ROOT/run-decode.sh' </dev/null >'$LOGS/decode.out' 2>&1 &
            echo \$! > '$LOGS/decode.pid'"
    echo "take decode started on $HOST at $ROOT"
    echo "  pid:  $(remote "cat '$LOGS/decode.pid'")"
    echo "  log:  $HOST:$LOGS/decode.out"
    echo "  done: $HOST:$LOGS/decode.done (exit in $LOGS/decode.exit; absent while running)"
    echo "  check with: scripts/issue-409-take-decode.sh check" ;;
  check)
    if remote "test -f '$LOGS/decode.done'"; then
      echo "done: $(remote "cat '$LOGS/decode.done'")"
    else
      echo "running (pid $(remote "cat '$LOGS/decode.pid' 2>/dev/null || echo unknown"))"
      remote "tail -n 3 '$LOGS/decode.out' 2>/dev/null || true"
    fi ;;
  fetch)
    fetch_outputs "${2:-}" ;;
  *)
    echo "usage: $0 launch | check | fetch DIR" >&2; exit 2 ;;
esac
