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
// The FT folds (#338) are a scoring's opt-in text fold. build.sh renames Muraja's
// normalizePhonemes and the raw reference/heard text entry points (QuranDatabase.phonemes,
// cleanTranscription, transcription(ofQuery:)) to shipped*; this file wraps each with the fold
// applied first. No scoring logic is edited, and an empty fold set is a pass-through.

import Foundation

nonisolated(unsafe) var softPairsOverride: Bool?
nonisolated(unsafe) var shaddahSuppressionOverride: Bool?
/// The soft pairs not forgiven, each as "x↔y" in either order.
nonisolated(unsafe) var disabledSoftPairs: Set<String> = []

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
// Two Muraja-normalization-only folds, installed per scoring and empty by default, so every
// existing scoring records and grades exactly as before. build.sh renames Muraja's
// normalizePhonemes to shippedNormalizePhonemes; the wrapper below applies the folds to the
// text first and composes their offset maps with the shipped one. No scoring logic is edited.
//
// rareMarks maps the marks the mushaf writes and the reader does not sound, on both sides:
// ٲ→ء, ۪→َ, ـ→ا, ؙ→ُ. All four are scalar swaps, so a group's classification changes but the
// text keeps its length.
//
// maddCollapse writes a run of one madd letter (ا ۦ ۥ) once and drops a mark on a member, so a
// heard اا or ۥۥُ is one letter. The reference is never changed by it in practice: the
// phonetizer writes no mark on a madd letter and its runs are already counted once by
// normalizePhonemes, so the collapse only ever shortens heard text. The dagger alif (ٲ) is not
// in the madd set, so it is exempt (and rareMarks maps it to ء instead).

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

/// `text`'s characters after rareMarks, with each folded character's range in `text`.
private func applyRareMarks(_ text: String) -> ([Character], [Range<Int>]) {
  var scalars: [Unicode.Scalar] = []
  var owners: [Int] = []
  for (index, character) in Array(text).enumerated() {
    for scalar in character.unicodeScalars {
      scalars.append(ftRareMarks[scalar] ?? scalar)
      owners.append(index)
    }
  }
  // Re-segmenting: a swap can split or merge a Character (رـ → را), so offsets follow scalars.
  var folded: [Character] = []
  var offsets: [Range<Int>] = []
  var scalarIndex = 0
  for character in Array(String(String.UnicodeScalarView(scalars))) {
    let count = character.unicodeScalars.count
    folded.append(character)
    offsets.append(owners[scalarIndex]..<(owners[scalarIndex + count - 1] + 1))
    scalarIndex += count
  }
  return (folded, offsets)
}

/// `characters` with each run of one madd letter written once, marks on its members dropped.
private func collapseMaddRuns(
  _ characters: [Character], _ offsets: [Range<Int>]
) -> ([Character], [Range<Int>]) {
  var folded: [Character] = []
  var composed: [Range<Int>] = []
  var i = 0
  while i < characters.count {
    let scalar = characters[i].unicodeScalars.first!
    guard ftMaddLetters.contains(scalar) else {
      folded.append(characters[i])
      composed.append(offsets[i])
      i += 1
      continue
    }
    let start = i
    i += 1
    while i < characters.count, characters[i].unicodeScalars.first! == scalar { i += 1 }
    folded.append(Character(String(scalar)))
    composed.append(offsets[start].lowerBound..<offsets[i - 1].upperBound)
  }
  return (folded, composed)
}

/// `text` with the active FT folds applied, and each folded character's range in `text`.
func foldForFT(_ text: String) -> ([Character], [Range<Int>]) {
  var characters: [Character]
  var offsets: [Range<Int>]
  if ftFoldGroups.contains("rare_marks") {
    (characters, offsets) = applyRareMarks(text)
  } else {
    characters = Array(text)
    offsets = (0..<characters.count).map { $0..<($0 + 1) }
  }
  if ftFoldGroups.contains("madd_collapse") {
    (characters, offsets) = collapseMaddRuns(characters, offsets)
  }
  return (characters, offsets)
}

/// Muraja's normalizePhonemes, after the scoring's FT folds (empty: exactly Muraja's own).
func normalizePhonemes(_ text: String, keepingHaraka: Bool = false) -> PhonemeNormalization {
  guard !ftFoldGroups.isEmpty else {
    return shippedNormalizePhonemes(text, keepingHaraka: keepingHaraka)
  }
  let (characters, offsets) = foldForFT(text)
  let shipped = shippedNormalizePhonemes(String(characters), keepingHaraka: keepingHaraka)
  let composed = shipped.offsetMap.map { range in
    offsets[range.lowerBound].lowerBound..<offsets[range.upperBound - 1].upperBound
  }
  return PhonemeNormalization(normalized: shipped.normalized, offsetMap: composed)
}

/// `text` with rareMarks applied (all four swaps are one scalar for one, so the text keeps its
/// length), or exactly `text` when the group is off. Used before the engine reads either side:
/// a word's expected haraka is read off the raw character (`QuranFollowAlong+WordScoring.swift:
/// 603-640`), and the heard cleaning drops ؙ as noise before any normalization.
func ftText(_ text: String) -> String {
  guard ftFoldGroups.contains("rare_marks") else { return text }
  return String(applyRareMarks(text).0)
}

extension QuranDatabase {
  /// The reference phonemes after the rare-mark fold; the fold is length-preserving, so the
  /// context segments Muraja builds from this text keep their offsets.
  func phonemes(surah: Int, ayah: Int) -> String? {
    shippedPhonemes(surah: surah, ayah: ayah).map(ftText)
  }
}

extension QuranFollowAlong {
  static func cleanTranscription(_ text: String) -> String {
    shippedCleanTranscription(ftText(text))
  }

  static func transcription(ofQuery raw: String) -> HeardText {
    shippedTranscription(ofQuery: ftText(raw))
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
  }

  let name: String
  let mode: String
  let softPairsEnabled: Bool?
  let shaddahSuppression: Bool?
  /// Soft pairs ("x↔y") this scoring does not forgive; the others keep Muraja's rule.
  let softPairsDisabled: [String]?
  /// The FT grading folds this scoring normalizes with (training/muraja_policy.py's groups).
  let ftFolds: [String]?

  /// The mode, with this scoring's flags installed for every engine built from now on.
  func install() -> ScoringMode {
    softPairsOverride = softPairsEnabled
    shaddahSuppressionOverride = shaddahSuppression
    disabledSoftPairs = Set(softPairsDisabled ?? [])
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
