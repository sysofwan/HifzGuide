// tools/muraja_harness/scoring.swift
//
// What both harness binaries share (build.sh compiles it into each): the scoring a replay runs
// under, and a kept grade as the binaries print it.
//
// MARK: - Scoring overrides
//
// Muraja picks a mode's parameters in one place, ScoringParameters.forMode (FollowAlongTypes.swift:
// 141-147), called from computeWordStatuses (QuranFollowAlong+WordScoring.swift:461). build.sh
// renames that one function to shippedForMode in the scratch copy; this replacement returns the
// shipped parameters with the two allowance flags overridden through Muraja's own `with`
// (FollowAlongTypes.swift:83-107). Scoring logic is untouched. nil keeps the mode's value.
//
// One soft pair at a time: Muraja forgives its six soft pairs in one place, isSoftMismatch
// (PhonemeSifat.swift:219-225), called only from the word scorer (QuranFollowAlong+WordScoring.swift:
// 613). build.sh renames it to shippedIsSoftMismatch; this replacement returns Muraja's own answer
// except for the pairs a scoring disables, each of which must be one of Muraja's pairs.
//
// The FT folds (#338) are a scoring's opt-in text fold. build.sh renames the raw reference and
// heard text entry points (QuranDatabase.phonemes, cleanTranscription, transcription(ofQuery:))
// to shipped*; this file wraps each with its side's fold applied first. Muraja's normalization
// is not wrapped: the reference never passes through a heard-side fold. No scoring logic is
// edited, and an empty fold set is a pass-through.
//
// The sukun flag (Muraja#296, HifzGuide #347) is passed to the engine, not overridden here:
// `modelHearsSukunInstalled` carries it from the scoring to `FollowAlongEngine.init`, and nil or
// false keeps every 43-class model's grading. It is compiled only under -DSUKUN_GATE, which
// build.sh defines only for a checkout that has the flag, so the 43-class pins still build.

import Foundation

nonisolated(unsafe) var softPairsOverride: Bool?
nonisolated(unsafe) var shaddahSuppressionOverride: Bool?
/// The soft pairs not forgiven, each as "x↔y" in either order.
nonisolated(unsafe) var disabledSoftPairs: Set<String> = []

#if SUKUN_GATE
/// Whether the engine being built grades a heard sukun (Muraja#296, 18d300b4): the flag the app
/// sets from a 44-class head. build.sh defines SUKUN_GATE only for a checkout that has the flag,
/// so the pinned 43-class checkouts still build and their binaries keep declaring no such key.
nonisolated(unsafe) var modelHearsSukunInstalled = false
#endif

extension ScoringParameters {
  static func forMode(_ mode: ScoringMode) -> ScoringParameters {
    shippedForMode(mode).with(
      softPairsEnabled: softPairsOverride, shaddahSuppression: shaddahSuppressionOverride)
  }
}

func isSoftMismatch(_ a: Unicode.Scalar, _ b: Unicode.Scalar, softPairsEnabled: Bool) -> Bool {
  shippedIsSoftMismatch(a, b, softPairsEnabled: softPairsEnabled)
    && !disabledSoftPairs.contains("\(a)↔\(b)") && !disabledSoftPairs.contains("\(b)↔\(a)")
}

// MARK: - FT folds (#338)
//
// Two folds, installed per scoring and empty by default, so every existing scoring records and
// grades exactly as before. Each fold is applied at its own side's text entry point, never in
// Muraja's normalization, so the reference cannot see a heard-side fold by accident:
//
// * `rareMarks` (ٲ→ء, ۪→َ, ـ→ا, ؙ→ُ) is a scalar swap applied to both sides' raw text:
//   `QuranDatabase.phonemes` for the reference, the transcription entry points for the heard
//   text. All four swaps are one scalar for one, so the text keeps its length.
// * `maddCollapse` (a run of one madd letter, ا ۦ ۥ, written once with a mark on a member
//   dropped) is heard-side only: `ftHeardText`. The reference never passes through it, so the
//   dagger alif (ٲ, not a madd letter) and any reference madd run are exempt by construction.

/// The supported fold groups, as training/muraja_policy.py's FT_FOLD_GROUPS names them.
let ftFoldGroupNames: Set<String> = ["rare_marks", "madd_collapse"]

/// The FT fold groups the scoring being installed asks for.
nonisolated(unsafe) var ftFoldGroups: Set<String> = []

/// rareMarks' map: the mark the mushaf writes → the mark the reader sounds.
let ftRareMarks: [Unicode.Scalar: Unicode.Scalar] = [
  "\u{0672}": "\u{0621}",  // ٲ → ء
  "\u{06EA}": "\u{064E}",  // ۪ → َ
  "\u{0640}": "\u{0627}",  // ـ → ا
  "\u{0619}": "\u{064F}",  // ؙ → ُ
]

/// The madd letters maddCollapse counts once (the dagger alif is not one of them).
let ftMaddLetters: Set<Unicode.Scalar> = ["\u{0627}", "\u{06E5}", "\u{06E6}"]

/// `text` with the rare-mark swaps applied, or exactly `text` when the group is off.
func applyRareMarks(_ text: String) -> String {
  guard ftFoldGroups.contains("rare_marks") else { return text }
  return String(String.UnicodeScalarView(text.unicodeScalars.map { ftRareMarks[$0] ?? $0 }))
}

/// The heard text after both folds, each surviving scalar paired with its index in `raw`.
///
/// `transcription(ofQuery:)` reports offsets into the raw query, so the fold's deletions must be
/// composed into them: a collapsed run keeps its first member's index, and every later member's
/// scalars are gone. Rare marks are one scalar for one, so they keep theirs.
func ftHeardTextWithOffsets(_ raw: String) -> (text: String, offsets: [Int]) {
  let marked = applyRareMarks(raw)
  let scalarCount = marked.unicodeScalars.count
  guard ftFoldGroups.contains("madd_collapse") else {
    return (marked, Array(0..<scalarCount))
  }
  let characters = Array(marked)
  var starts: [Int] = []
  starts.reserveCapacity(characters.count)
  var cursor = 0
  for character in characters {
    starts.append(cursor)
    cursor += character.unicodeScalars.count
  }
  var folded = String.UnicodeScalarView()
  var offsets: [Int] = []
  var i = 0
  while i < characters.count {
    let scalar = characters[i].unicodeScalars.first!
    if ftMaddLetters.contains(scalar) {
      // one madd letter, its marks dropped, at the run's first member's raw index
      let first = i
      i = characters[i...].firstIndex(where: { $0.unicodeScalars.first! != scalar })
        ?? characters.count
      folded.append(scalar)
      offsets.append(starts[first])
      continue
    }
    let width = characters[i].unicodeScalars.count
    folded.append(contentsOf: characters[i].unicodeScalars)
    offsets.append(contentsOf: starts[i]..<(starts[i] + width))
    i += 1
  }
  return (String(folded), offsets)
}

/// The reference's text after the folds the reference side takes: the rare marks only.
func ftReferenceText(_ text: String) -> String {
  applyRareMarks(text)
}

/// The heard text after its folds: the rare marks, then a madd run written once.
func ftHeardText(_ text: String) -> String {
  ftHeardTextWithOffsets(text).text
}

extension QuranDatabase {
  /// The reference phonemes after the rare-mark fold; the fold is length-preserving, so the
  /// context segments Muraja builds from this text keep their offsets.
  func phonemes(surah: Int, ayah: Int) -> String? {
    shippedPhonemes(surah: surah, ayah: ayah).map(ftReferenceText)
  }
}

extension QuranFollowAlong {
  /// Heard text after the heard-side folds, before Muraja's cleaning and normalization.
  static func cleanTranscription(_ text: String) -> String {
    shippedCleanTranscription(ftHeardText(text))
  }

  /// The raw query's transcription after the heard-side folds, with every offset still a raw
  /// query scalar index (Muraja's `HeardText` contract): the fold's map is composed with the
  /// offsets the shipped transcription reports.
  static func transcription(ofQuery raw: String) -> HeardText {
    let folded = ftHeardTextWithOffsets(raw)
    let heard = shippedTranscription(ofQuery: folded.text)
    return HeardText(text: heard.text, offsets: heard.offsets.map { folded.offsets[$0] })
  }
}

/// The request protocol both binaries speak. The client (training/muraja_policy.py) refuses a
/// binary that reports another, or none, and any scoring key the binary does not declare.
let harnessProtocol = 3

/// One Muraja configuration to replay: a mode and the two allowance flags (nil keeps the mode's).
struct Scoring: Decodable {
  /// Every key a scoring may carry; the build record declares them.
  enum CodingKeys: String, CodingKey, CaseIterable {
    case name, mode, softPairsEnabled, shaddahSuppression, softPairsDisabled, ftFolds
    #if SUKUN_GATE
    case modelHearsSukun
    #endif
  }

  let name: String
  let mode: String
  let softPairsEnabled: Bool?
  let shaddahSuppression: Bool?
  /// Soft pairs ("x↔y") this scoring does not forgive; the others keep Muraja's rule.
  let softPairsDisabled: [String]?
  /// The FT grading folds this scoring normalizes with (training/muraja_policy.py's groups).
  let ftFolds: [String]?
  #if SUKUN_GATE
  /// Whether the model's head can say sukun (44 classes); nil and false grade as every 43-class
  /// model did (Muraja#296).
  let modelHearsSukun: Bool?
  #endif

  /// The mode, with this scoring's flags installed for every engine built from now on.
  func install() -> ScoringMode {
    softPairsOverride = softPairsEnabled
    shaddahSuppressionOverride = shaddahSuppression
    disabledSoftPairs = Set(softPairsDisabled ?? [])
    #if SUKUN_GATE
    modelHearsSukunInstalled = modelHearsSukun ?? false
    #endif
    for pair in disabledSoftPairs {
      let scalars = Array(pair.unicodeScalars)
      guard scalars.count == 3, scalars[1] == "↔",
            shippedIsSoftMismatch(scalars[0], scalars[2], softPairsEnabled: true) else {
        FileHandle.standardError.write("\(pair) is not one of Muraja's soft pairs\n".data(using: .utf8)!)
        exit(2)
      }
    }
    ftFoldGroups = Set(ftFolds ?? [])
    for fold in ftFoldGroups where !ftFoldGroupNames.contains(fold) {
      FileHandle.standardError.write("unknown FT fold group \(fold)\n".data(using: .utf8)!)
      exit(2)
    }
    switch mode {
    case "strict": return .strict
    case "balanced": return .balanced
    case "lenient": return .lenient
    default:
      FileHandle.standardError.write("unknown mode \(mode)\n".data(using: .utf8)!)
      exit(2)
    }
  }
}

/// A word's grade: its quality, score, withheld quality and every error the scorer recorded.
struct Status: Encodable {
  let word: Int
  let quality: String
  let score: Double
  let withheld: String?
  let errors: [WordError]

  init(_ status: WordStatus) {
    word = status.position.word
    quality = "\(status.quality)"
    score = status.score
    withheld = status.withheldQuality.map { "\($0)" }
    errors = status.errors
  }
}

/// The JSON every binary prints: snake_case keys, sorted, slashes unescaped.
let harnessEncoder: JSONEncoder = {
  let encoder = JSONEncoder()
  encoder.keyEncodingStrategy = .convertToSnakeCase
  encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
  return encoder
}()

let harnessDecoder: JSONDecoder = {
  let decoder = JSONDecoder()
  decoder.keyDecodingStrategy = .convertFromSnakeCase
  return decoder
}()

func emit<T: Encodable>(_ value: T) {
  let data = try! harnessEncoder.encode(value)
  FileHandle.standardOutput.write(data)
  FileHandle.standardOutput.write("\n".data(using: .utf8)!)
}

struct BuildRecord: Encodable {
  let murajaCommit: String
  let compiler: String
  let harness: String
  let protocolVersion = harnessProtocol
  let scoringKeys = Scoring.CodingKeys.allCases.map(\.stringValue)
}
