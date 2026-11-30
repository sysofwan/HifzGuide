#!/usr/bin/env bash
# tools/muraja_harness/build.sh
#
# Build the Muraja grading harnesses against a pinned Muraja checkout kept OUTSIDE this repo.
# Muraja's source is never copied into HifzGuide.
#
#   bash tools/muraja_harness/build.sh [<muraja commit, full sha>]   (default: the pin below)
#
# Three binaries:
#   muraja_harness      main.swift: one item's checks, a fresh session per scoring;
#   muraja_log_replay   log_replay.swift: one of Muraja's device-session logs through Muraja's own
#                       tools/replay_log.swift, as its tools/run_log_tests.sh replays it;
#   transcribe_checks   transcribe_checks.swift: Muraja's offline transcriber over the app's
#                       CoreML model, emitting each update's full hop and overlap as checks
#                       (the follow-along audit's app arm, #307; the `.log` it renders cuts
#                       every overlap to 30 Characters).
#
# Steps:
#   1. fetch sysofwan/Muraja at the commit into $MURAJA_HARNESS_DIR/<commit>/muraja (gh auth);
#   2. stage its quran.db and layout.db with Muraja's own tools/fetch_assets.sh --db-only (which
#      downloads the pinned HifzGuide release and verifies its checksum);
#   3. collect the FollowAlong sources with Muraja's own tools/lib/linux_sources.sh, plus
#      Data/QuranDatabase.swift, into a scratch directory per binary; the log replay also takes
#      the analysis sources and tools/replay_log.swift with the reports it calls and, from
#      Muraja 028bc51 on, tools/replay_session.swift, the set tools/run_log_tests.sh compiles;
#      transcribe_checks instead takes the transcriber's own sources plus the `+iOS` model files
#      verbatim (the linux_sources filter drops those), as Muraja's tools/run_transcribe.sh does;
#   4. rename ScoringParameters.forMode to shippedForMode and isSoftMismatch to
#      shippedIsSoftMismatch in each grading scratch copy (scoring.swift replaces both); the FT
#      folds (#338) rename QuranDatabase.phonemes (reference) and cleanTranscription and
#      transcription(ofQuery:) (heard) to shipped*, so each side's folds land on its raw text and
#      Muraja's normalization stays untouched; in the
#      log replay's, drop replay_log.swift's @main (log_replay.swift is the entry point) and point
#      the word scorer's logger at log_replay.swift's GradeLineLogger, which keeps the grade lines
#      a device log holds; each edit must happen exactly once; transcribe_checks takes no edit;
#   5. compile with -DTEST_HARNESS -swift-version 6, as Muraja's tools/run_replay_log.sh does, and
#      -DSUKUN_GATE when the checkout has the sukun flag (18d300b4 on);
#   6. write harness.json (binaries, databases, commit, compiler) next to the binaries.
#
# The default $MURAJA_HARNESS_DIR is ~/.cache/hifzguide/muraja-harness.

set -euo pipefail

MURAJA_COMMIT="${1:-99c326f3fb7c6c53ff525568976c7e2442ccde3c}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${MURAJA_HARNESS_DIR:-$HOME/.cache/hifzguide/muraja-harness}/$MURAJA_COMMIT"
CHECKOUT="$ROOT/muraja"
BUILD="$ROOT/build"
mkdir -p "$ROOT"

if [ ! -d "$CHECKOUT/.git" ]; then
  git init -q "$CHECKOUT"
  git -C "$CHECKOUT" remote add origin https://github.com/sysofwan/Muraja.git
fi
if [ "$(git -C "$CHECKOUT" rev-parse -q --verify HEAD 2>/dev/null)" != "$MURAJA_COMMIT" ]; then
  git -C "$CHECKOUT" -c credential.helper='!gh auth git-credential' \
    fetch -q --depth 1 origin "$MURAJA_COMMIT"
  git -C "$CHECKOUT" checkout -q --detach FETCH_HEAD
fi
test "$(git -C "$CHECKOUT" rev-parse HEAD)" = "$MURAJA_COMMIT"

bash "$CHECKOUT/tools/fetch_assets.sh" --db-only >/dev/null
# shellcheck source=/dev/null
. "$CHECKOUT/tools/lib/release.env"
CORE_DB="$CHECKOUT/ios/HifzGuide/Bundled/quran.db"
LAYOUT_DB="$CHECKOUT/ios/HifzGuide/AssetPackRoot/$LAYOUT_DIR/layout.db"

rm -rf "$BUILD"
mkdir -p "$BUILD"
# shellcheck source=/dev/null
source "$CHECKOUT/tools/lib/linux_sources.sh"
COMPILER="$(swiftc --version 2>/dev/null | head -1)"
EXTRA_FLAGS=(-lsqlite3)
# The sukun flag (#347) exists from Muraja 18d300b4 (Muraja#296). It is read off the initialiser
# main.swift calls (FollowAlongEngine.init's `modelHearsSukun:` argument), not a nearby copy, so a
# later pin that moves the flag turns the gate off visibly instead of compiling a binary whose
# request would be refused as not speaking the key. Only the item harness speaks it: the log
# replay's engine is built by Muraja's own replay_session, which does not pass the flag, so that
# binary must not declare a key it would ignore. A 43-class checkout compiles neither.
SUKUN_GATE=0
if grep -q 'modelHearsSukun:' "$CHECKOUT/ios/HifzGuide/FollowAlong/FollowAlongEngine.swift"; then
  SUKUN_GATE=1
fi
if [[ "$(uname)" == "Darwin" ]]; then
  EXTRA_FLAGS+=(-framework Foundation)
fi

# edit_once <file> <a line it must hold exactly once> <sed expression>
edit_once() {
  test "$(grep -cxF "$2" "$1")" = 1
  sed -i.orig "$3" "$1"
  rm "$1.orig"
}

# build_binary <binary> <entry point in this directory> [<more Muraja sources>...]
build_binary() {
  local binary="$1" entry="$2" src="$BUILD/$1-src"
  shift 2
  mkdir -p "$src"
  collect_follow_along_sources "$CHECKOUT/ios/HifzGuide" "$src"
  prepare_extra_sources "$src" "$CHECKOUT/ios/HifzGuide/Data/QuranDatabase.swift" "$@"
  edit_once "$src/FollowAlongTypes.swift" \
    '  static func forMode(_ mode: ScoringMode) -> ScoringParameters {' \
    's/static func forMode(_ mode: ScoringMode)/static func shippedForMode(_ mode: ScoringMode)/'
  test "$(grep -c 'func forMode(' "$src/FollowAlongTypes.swift")" = 0
  edit_once "$src/PhonemeSifat.swift" \
    'func isSoftMismatch(_ a: Unicode.Scalar, _ b: Unicode.Scalar, softPairsEnabled: Bool) -> Bool {' \
    's/^func isSoftMismatch(/func shippedIsSoftMismatch(/'
  test "$(cat "$src"/*.swift | grep -c 'func isSoftMismatch(')" = 0
  # The FT folds (#338) land on the raw text of each side: the word scorer reads a group's
  # expected haraka off the raw reference, and the heard cleaning drops ؙ as noise before any
  # normalization. scoring.swift wraps these three entry points; normalization is Muraja's own.
  edit_once "$src/QuranDatabase.swift" \
    '  func phonemes(surah: Int, ayah: Int) -> String? {' \
    's/^  func phonemes(surah: Int, ayah: Int)/  func shippedPhonemes(surah: Int, ayah: Int)/'
  edit_once "$src/TranscriptionCleaning.swift" \
    '  static func cleanTranscription(_ text: String) -> String {' \
    's/^  static func cleanTranscription(/  static func shippedCleanTranscription(/'
  edit_once "$src/TranscriptionCleaning.swift" \
    '  static func transcription(ofQuery raw: String) -> HeardText {' \
    's/^  static func transcription(ofQuery raw: String)/  static func shippedTranscription(ofQuery raw: String)/'
  test "$(cat "$src"/*.swift | grep -c 'func phonemes(surah: Int, ayah: Int) -> String?')" = 0
  test "$(cat "$src"/*.swift | grep -c 'func cleanTranscription(')" = 0
  test "$(cat "$src"/*.swift | grep -c 'func transcription(ofQuery')" = 0
  if [ -f "$src/replay_log.swift" ]; then
    edit_once "$src/replay_log.swift" '@main' 's/^@main$//'
    edit_once "$src/QuranFollowAlong+WordScoring.swift" 'private let scoringLogger = Logger(' \
      's/^private let scoringLogger = Logger(/private let scoringLogger = GradeLineLogger(/'
  fi
  printf 'let murajaCommit = "%s"\nlet compilerVersion = "%s"\n' "$MURAJA_COMMIT" "$COMPILER" \
    > "$src/HarnessBuildInfo.swift"
  cp "$HERE/scoring.swift" "$src/scoring.swift"
  cp "$HERE/$entry" "$src/$entry"
  local defines=(-DTEST_HARNESS -swift-version 6)
  if [ "$binary" = muraja_harness ] && [ "$SUKUN_GATE" = 1 ]; then
    defines+=(-DSUKUN_GATE)
  fi
  swiftc -O "${defines[@]}" -o "$BUILD/$binary" "$src"/*.swift "${EXTRA_FLAGS[@]}"
}

build_binary muraja_harness main.swift
ANALYSIS="$BUILD/analysis-src"
mkdir -p "$ANALYSIS"
collect_analysis_sources "$CHECKOUT/ios" "$ANALYSIS"
REPLAY_TOOLS=("$CHECKOUT/tools/replay_log.swift")
# From Muraja 028bc51 the replay driver opens its session through tools/replay_session.swift,
# which the checkout at the earlier pin does not have.
if [ -f "$CHECKOUT/tools/replay_session.swift" ]; then
  REPLAY_TOOLS+=("$CHECKOUT/tools/replay_session.swift")
fi
REPLAY_TOOLS+=("$CHECKOUT/tools/oracle_report.swift" "$CHECKOUT/tools/frontier_report.swift"
  "$CHECKOUT/tools/reread_scoreboard.swift")
build_binary muraja_log_replay log_replay.swift "$ANALYSIS"/*.swift "${REPLAY_TOOLS[@]}"

# The app arm (#307) runs Muraja's offline transcriber over the app's own CoreML model, so its
# sources include the `+iOS` files lib/linux_sources.sh drops — and no scoring, so no edit.
# tools/run_transcribe.sh's source list is the model: WAV, assets, the Muaalem seam, the cadence
# scheduler and the publish policy, all unchanged. Nothing here imports CoreML at build time;
# the CoreML assets are staged at run time (HIFZGUIDE_ASSETS_DIR).
TRANSCRIBE_SOURCES=(
  "$CHECKOUT/ios/HifzGuide/Models/PhonemeVocabulary.swift"
  "$CHECKOUT/ios/HifzGuide/Models/MelFeatureExtractor+iOS.swift"
  "$CHECKOUT/ios/HifzGuide/Models/CTCDecoder+iOS.swift"
  "$CHECKOUT/ios/HifzGuide/Models/MuaalemInference+iOS.swift"
  "$CHECKOUT/ios/HifzGuide/FollowAlong/PerformanceSignposts+iOS.swift"
  "$CHECKOUT/tools/TranscribeAssets.swift"
  "$CHECKOUT/tools/TranscribeWAV.swift"
  "$CHECKOUT/tools/TranscribeInference.swift"
  "$CHECKOUT/tools/TranscribeLog.swift"
  "$CHECKOUT/tools/TranscribeScheduler.swift"
  "$CHECKOUT/tools/TranscribeOutput.swift"
)
TRANSCRIBE_SRC="$BUILD/transcribe_checks-src"
rm -rf "$TRANSCRIBE_SRC"
mkdir -p "$TRANSCRIBE_SRC"
for source in "${TRANSCRIBE_SOURCES[@]}"; do
  test -f "$source"
  sed -e 's/^@testable import HifzGuide$//' "$source" > "$TRANSCRIBE_SRC/$(basename "$source")"
done
cp "$HERE/transcribe_checks.swift" "$TRANSCRIBE_SRC/transcribe_checks.swift"
swiftc -O -DTEST_HARNESS -swift-version 6 -o "$BUILD/transcribe_checks" \
  "$TRANSCRIBE_SRC"/*.swift -framework Foundation -framework Accelerate -framework CoreML

cat > "$ROOT/harness.json" <<EOF
{
  "muraja_commit": "$MURAJA_COMMIT",
  "compiler": "$COMPILER",
  "binary": "$BUILD/muraja_harness",
  "log_replay_binary": "$BUILD/muraja_log_replay",
  "transcribe_checks_binary": "$BUILD/transcribe_checks",
  "quran_db": "$CORE_DB",
  "layout_db": "$LAYOUT_DB",
  "hifzguide_release": "$HIFZGUIDE_RELEASE_TAG",
  "quran_db_sha256": "$SHA256_QURAN_DB"
}
EOF
echo "Built $BUILD/muraja_harness and $BUILD/muraja_log_replay"
echo "Manifest $ROOT/harness.json"
