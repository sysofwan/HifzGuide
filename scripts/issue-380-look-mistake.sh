#!/usr/bin/env bash
# issue-380-look-mistake.sh — the look-mistake listening page on cuda-dev (#380).
#
# Mac side, from the worktree root:
#   scripts/issue-380-look-mistake.sh prepare launch   # align, build snips, stage WAVs (GPU)
#   scripts/issue-380-look-mistake.sh prepare check    # running? its log and exit file
#   scripts/issue-380-look-mistake.sh prepare fetch DIR
#   scripts/issue-380-look-mistake.sh ui launch        # serve the drawn words on :8000
#   scripts/issue-380-look-mistake.sh ui lan           # the same page via the box's LAN IP
#   scripts/issue-380-look-mistake.sh ui check|fetch DIR
#   scripts/issue-380-look-mistake.sh prepare|ui print-command  # the runner text, local only
#
# To relaunch on an extension block, stop the running page on the box first (the orchestrator
# does it after backing up the verdicts), then launch prepare and ui on the same ISSUE_ROOT:
# `$VERDICTS` stays in place and is never overwritten or moved.
#
# `prepare` fetches the drawn clips from their shards into the box's clip cache (each verified
# against its digest), then the base teacher aligns each clip's own window (not its whole ayah)
# under `flock /root/scratch/gpu.lock`, `word_snips` builds the sidecar (a window that
# cannot be aligned plays whole, and the report records how many), and each drawn clip is
# decoded to a verified 16 kHz mono WAV with a digest manifest.
#
# `ui` serves the committed blind worklist in the committed order. The page is checked from
# 127.0.0.1 by the shared launcher's audio probe; `ui lan` repeats the check through the box's
# own LAN address, which is the one the owner's browser uses.
#
# The owner's answers live in the scratch root, not in the clone: `ui fetch` pulls
# verdicts.jsonl; commit it at tools/tadabur/look_mistake/verdicts.jsonl (the path the scorer
# reads, and the one .gitignore exempts). The snips, their report and the word times are fetched
# with `prepare fetch`. The file on the box is the only copy between sittings — fetch it.
#
# The operational half — bundle/clone staging, the detached runner, the page probe, the port's
# owner check, the reservation — is scripts/lib/audit-launcher.sh, shared with the S5 launcher.
# `prepare` ran on cuda-dev against this branch on 2026-12-06 and produced the committed
# snips.jsonl and snips.report.json (150 words, 2.7% whole-clip fallback); the page's WAVs and
# the sitting itself stay on the box.
set -euo pipefail

SCRIPT=issue-380-look-mistake.sh
HOST_GIVEN=${HOST:+1}
HOST=${HOST:-root@cuda-dev}
CONDA=${CONDA:-/root/miniconda3/etc/profile.d/conda.sh}
ENV_NAME=${ENV_NAME:-hifzguide}
REPO_DIR=${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
ROOT=${ISSUE_ROOT:-/root/scratch/look_mistake}
PORT_GIVEN=${PORT:+1}
PORT=${PORT:-8000}
PORT_FALLBACK=8002
# The #337 fresh trees the window reference is sliced from, and the box's look clip and shard
# caches (the drawn clips are fetched from their shards once, then the clip cache holds them).
IDENT_DIR=${IDENT_DIR:-/root/scratch/issue-337-fresh/ident}
CLIP_CACHE=${CLIP_CACHE:-/root/scratch/tlog/fresh-clips}
SHARD_CACHE=${SHARD_CACHE:-/root/scratch/tlog/fresh-shards}
GPU_LOCK=${GPU_LOCK:-/root/scratch/gpu.lock}
LOGS=$ROOT/logs
REPO=$ROOT/repo
RUNS=$ROOT/runs
VERDICTS=$ROOT/verdicts.jsonl
# The draw directory to serve: the frozen pilot by default, or an extension's directory
# (e.g. tools/tadabur/look_mistake/extension_1). PREVIOUS_WORKLIST marks an extension: align
# only the ids it lacks, place only the new rows and merge them with PREVIOUS_SNIPS, the
# committed pilot sidecar. A repo-relative path resolves against the staged clone ($REPO).
AUDIT=${AUDIT:-$REPO/tools/tadabur/look_mistake}
PREVIOUS_WORKLIST=${PREVIOUS_WORKLIST:-}
PREVIOUS_SNIPS=${PREVIOUS_SNIPS:-$REPO/tools/tadabur/look_mistake/snips.jsonl}
resolve_repo_path() {
  case "$1" in
    "") printf '%s' "" ;;
    /*) printf '%s' "$1" ;;
    *) printf '%s/%s' "$REPO" "$1" ;;
  esac
}
AUDIT=$(resolve_repo_path "$AUDIT")
if [ -n "$PREVIOUS_WORKLIST" ]; then
  PREVIOUS_WORKLIST=$(resolve_repo_path "$PREVIOUS_WORKLIST")
fi
if [ -n "$PREVIOUS_SNIPS" ]; then
  PREVIOUS_SNIPS=$(resolve_repo_path "$PREVIOUS_SNIPS")
fi

job=${1:-}
action=${2:-}
case "$job" in
  prepare|ui) NAME=$job ;;
  *) echo "usage: $0 prepare [launch|check|fetch DIR] | ui [launch|lan|check|fetch DIR]" >&2; exit 2 ;;
esac

. "$(dirname "${BASH_SOURCE[0]}")/lib/audit-launcher.sh"

command_for() {
  case "$job" in
    prepare)
      # One `&&` chain: a failed step stops the rest and its status is the runner's, so the
      # shared runner writes this job's exit file (a bare `|| exit` skips that write).
      local align_extra="" merge_extra="" times_out="$RUNS/word_times.jsonl.gz"
      if [ -n "$PREVIOUS_WORKLIST" ]; then
        align_extra="--previous-worklist '$PREVIOUS_WORKLIST'"
        merge_extra="--previous-snips '$PREVIOUS_SNIPS'"
        times_out="$RUNS/word_times.new.jsonl.gz"
      fi
      echo "mkdir -p '$RUNS' '$ROOT/wav' \
        && python -u -m tadabur.look_mistake_snips cache \
          --worklist '$AUDIT/worklist.jsonl' --clip-cache '$CLIP_CACHE' \
          --shard-cache '$SHARD_CACHE' \
        && flock '$GPU_LOCK' python -u -m tadabur.look_mistake_snips align \
          --worklist '$AUDIT/worklist.jsonl' --key '$AUDIT/key.jsonl' \
          --ident-dir '$IDENT_DIR' --clip-cache '$CLIP_CACHE' $align_extra \
          --out '$times_out' \
        && python -u -m tadabur.look_mistake_snips build \
          --worklist '$AUDIT/worklist.jsonl' --key '$AUDIT/key.jsonl' \
          --word-times '$times_out' $merge_extra \
          --out '$RUNS/snips.jsonl' --report '$RUNS/snips.report.json' \
        && python -u -m tadabur.look_mistake_snips stage \
          --worklist '$AUDIT/worklist.jsonl' --clip-cache '$CLIP_CACHE' \
          --wav-dir '$ROOT/wav' --manifest '$ROOT/audio_manifest.jsonl.gz'" ;;
    ui)
      echo "python -u -m tadabur.look_mistake_ui \
          --worklist '$AUDIT/worklist.jsonl' --snips '$RUNS/snips.jsonl' \
          --order '$AUDIT/order.jsonl' --wav-dir '$ROOT/wav' \
          --wav-manifest '$ROOT/audio_manifest.jsonl.gz' \
          --verdicts '$VERDICTS' --port $PORT --host 0.0.0.0" ;;
  esac
}

fetch_into() {  # destination directory: this job's artifacts
  case "$job" in
    prepare)
      fetch_file "$RUNS/snips.jsonl" "$1"
      fetch_file "$RUNS/snips.report.json" "$1"
      if [ -n "$PREVIOUS_WORKLIST" ]; then
        fetch_file "$RUNS/word_times.new.jsonl.gz" "$1"
      else
        fetch_file "$RUNS/word_times.jsonl.gz" "$1"
      fi ;;
    ui)
      fetch_file "$VERDICTS" "$1" ;;
  esac
}

# A copyable check that selects this launch's root and port: a one-command environment
# assignment does not survive into the next command, so repeat every setting given explicitly.
launch_hint() {
  local hint="scripts/$SCRIPT $job check"
  if [ -n "${ISSUE_ROOT:-}" ]; then hint="ISSUE_ROOT='$ISSUE_ROOT' $hint"; fi
  if [ -n "${PORT_GIVEN:-}" ]; then hint="PORT=$PORT $hint"; fi
  if [ -n "${HOST_GIVEN:-}" ]; then hint="HOST='$HOST' $hint"; fi
  echo "$hint"
}

# The page through the box's own LAN address: the check the owner's browser makes, and the one
# the loopback probe cannot make for it. The address is the box's first non-loopback one
# (`hostname -I`), else the default route's source (`ip route get`): a hostname lookup answers
# 127.0.1.1 on hosts whose /etc/hosts maps the name to loopback. LAN_IP overrides both.
lan_probe() {
  remote "LAN_IP='${LAN_IP:-}' python3 - <<'PY'
import json, os, subprocess, urllib.request

def lan_ip():
    explicit = os.environ.get('LAN_IP')
    if explicit:
        return explicit
    fixed = subprocess.run(['hostname', '-I'], capture_output=True, text=True).stdout.split()
    if fixed:
        return fixed[0]
    route = subprocess.run(['ip', 'route', 'get', '1.1.1.1'],
                           capture_output=True, text=True).stdout.split()
    if 'src' not in route:
        raise SystemExit('no LAN address: set LAN_IP')
    return route[route.index('src') + 1]

base = 'http://%s:$PORT' % lan_ip()
sites = json.load(urllib.request.urlopen(base + '/api/sites', timeout=5))['sites']
clip = urllib.request.urlopen(
    base + '/api/audio?key=' + sites[0]['key'] + '&whole=0', timeout=10).read()
print(len(sites), 'items;', sites[0]['key'], 'audio', len(clip), 'bytes via', base)
PY"
}

if [ "$action" = print-command ]; then
  command_for
  exit 0
fi

if [ "$job" = ui ] && [ "$action" = lan ]; then
  lan_probe
  exit
fi

case "$job" in
  prepare|ui)
    dispatch_action "$action" "${3:-}"
    ;;
esac
