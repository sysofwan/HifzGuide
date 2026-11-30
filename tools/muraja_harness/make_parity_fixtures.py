"""Record Muraja's own sukun grades into ``sukun_parity_fixtures.json`` (#347).

The cells are the flag-on grading table of Muraja's ``SukunGradingTests`` (Muraja#296, squash
18d300b4): heard sukun at a sukun site, no reference mark and a heard sukun, an empty slot not
graded, ڇ as sukun evidence, the و ا ء ي exemption with lenient's forgiveness unchanged, and the
denominator rule (an empty mark slot scores as the mark heard does). Each runs through the harness
built from :data:`training.muraja_policy.SUKUN_COMMIT` with ``model_hears_sukun`` on, in strict,
balanced and lenient. ``test_muraja_sukun_harness.py`` replays every case and requires identical
output.

The module also holds the flag-off cases: GPT-6 Astra's counterexamples to the dropped Python
port of Muraja's grading (#123 review, round 1), moved onto a real ayah (2:80) so the real engine
can replay them; the soft-pair flag ADR-0012 switches; and one case per remaining cell of
ADR-0011 §2's amended table. Before #347 this module recorded those into
``parity_fixtures.json``. That file is now frozen — recorded at
:data:`training.muraja_policy.MURAJA_COMMIT` before the build record carried its protocol keys,
its bytes pinned by ``test_muraja_sukun_pin.py`` — and ``test_muraja_harness.py`` replays it at
the same pin. Only the flag-on cells are recorded here.

Usage (from ``tools/``, with the harness built by ``muraja_harness/build.sh``)::

    python -m muraja_harness.make_parity_fixtures
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from training.decoding import SAMPLE_RATE, clusters
from training.muraja_policy import SUKUN_COMMIT, require_harness, single_decode_checks

FIXTURES_PATH = Path(__file__).parent / "parity_fixtures.json"
#: The flag-on cells (#347), recorded at :data:`SUKUN_COMMIT`; the file above is frozen.
SUKUN_FIXTURES_PATH = Path(__file__).parent / "sukun_parity_fixtures.json"

#: 2:80's phoneme words as Muraja's quran.db holds them (1-based), joined without spaces as the
#: model emits them.
AYAH = (
    "وَقَاالُۥۥ لَںںں تَمَسسَنَ ننننَاارُ ءِللَاااا ءَييَاامَ ممممَعدُۥۥدَتَںںں قُل ءَتتَخَذتُم "
    "عِںںںدَ للَااهِ عَهدَںںں فَلَيي يُخلِفَ للَااهُ عَهدَهُۥۥۥۥ ءَم تَقُۥۥلُۥۥنَ عَلَ للَااهِ مَاا لَاا "
    "تَعلَمُۥۥن"
).split(" ")


#: 112:3's phoneme words as Muraja's quran.db holds them: the reference writes the qalqala as ڇ,
#: which Muraja's sukun grading reads as sukun evidence (#347).
AYAH_112_3 = "لَم يَلِدڇ وَلَم يُۥۥلَدڇ".split(" ")


def words(first: int, last: int, ayah: Sequence[str] = AYAH, **replaced: str) -> str:
    """Words ``first..last`` (1-based) of ``ayah`` run together, some replaced: ``w3="..."``."""
    return "".join(replaced.get(f"w{n}", ayah[n - 1]) for n in range(first, last + 1))


BALANCED = {"name": "balanced", "mode": "balanced"}
STRICT = {"name": "strict", "mode": "strict"}
ALLOWANCES_OFF = {"name": "allowances_off", "mode": "balanced", "soft_pairs_enabled": False, "shaddah_suppression": False}
SOFT_PAIRS_OFF = {"name": "soft_pairs_off", "mode": "balanced", "soft_pairs_enabled": False}
SHADDAH_OFF = {"name": "shaddah_off", "mode": "balanced", "shaddah_suppression": False}


#: Swift Characters the cadence spreads over one second when a case replays a whole decode;
#: about a reciter's pace in the staged clips.
CHARACTERS_PER_SECOND = 8


def recited(decode: str, pace: float = CHARACTERS_PER_SECOND) -> list[dict]:
    """The checks the app's cadence runs over ``decode`` recited at ``pace`` Characters a second
    (``single_decode_checks``)."""
    seconds = len(clusters(decode)) / pace
    return single_decode_checks(decode, round(seconds * SAMPLE_RATE))


def preview(text: str) -> dict:
    return {"hop": "", "overlap": text, "flush": False}


def flush(text: str) -> dict:
    return {"hop": text, "overlap": "", "flush": True}


BARE_DOUBLE = "تَمَسسنَ"  # the geminate decoded as a bare double, its fatha lost

CASES = [
    {
        # Astra P1-1: a geminate decoded as a bare double merges into one group, so a gap
        # discards the group's tashkeel; graded from Muraja's own alignment.
        "case": "bare_double_geminate",
        "item": "2:80 w3 bare double",
        "start_word": 1,
        "report_words": [3],
        "checks": recited(words(1, 7, w3=BARE_DOUBLE)),
        "scorings": [BALANCED, STRICT, SHADDAH_OFF],
    },
    {
        # Astra P1-2: a check that has heard only part of a word grades it as Muraja's overlap
        # and coverage say, and the end word holds a non-correct grade back.
        "case": "partial_word",
        "item": "2:80 half of w4",
        "start_word": 1,
        "report_words": [3, 4],
        # recited slowly, so the reader is placed before the session ends
        "checks": recited(words(1, 3) + "ننن", pace=3),
        "scorings": [BALANCED, STRICT],
    },
    {
        # Astra P1-3: placement keeps harakat; للَااهُ (w15) is not للَااهِ (w11, w20).
        "case": "placement_by_harakat",
        "item": "2:80 from w14",
        "start_word": 14,
        "report_words": [11, 15, 20],
        "checks": recited(words(14, 18)),
        "scorings": [BALANCED],
    },
    {
        # Astra P1-4: switching ADR-0012's allowances off keeps the protected exemptions: a
        # dropped haraka on an interior و stays unflagged.
        "case": "protected_waw_exemption",
        "item": "2:80 w1 bare waw",
        "start_word": 1,
        "report_words": [1],
        "checks": recited(words(1, 7, w1="وقَاالُۥۥ")),
        "scorings": [BALANCED, ALLOWANCES_OFF],
    },
    {
        # Astra P2-6: low grades wait in the hold buffer, and a held grade is replaced only by a
        # higher rank; the kept evidence is the engine's.
        "case": "hold_buffer",
        "item": "2:80 w9 heard wrong twice",
        "start_word": 1,
        "report_words": [9],
        # once the reader is placed, w9 is heard badly (wrong, score 0.235), then a little less
        # badly (wrong, 0.322) as the ayah goes on: wrong grades wait in the hold buffer and
        # the engine's skip marking replaces them
        "checks": recited(words(1, 8))[:-1] + [
            preview(words(5, 8) + "ءَسسَعَصطُن" + words(10, 10)),
            *(preview(words(5, 8) + "ءَتسَعَصطُن" + words(10, n)) for n in range(11, 15)),
            flush(words(5, 8) + "ءَتسَعَصطُن" + words(10, 15)),
        ],
        "scorings": [BALANCED],
    },
    {
        # ADR-0012's soft-pair flag: ذ heard as ز in ءَتتَخَذتُم, forgiven in balanced only
        # while softPairsEnabled holds.
        "case": "soft_pair_flag",
        "item": "2:80 w9 zay",
        "start_word": 1,
        "report_words": [9],
        "checks": recited(words(1, 12, w9="ءَتتَخَزتُم")),
        "scorings": [BALANCED, SOFT_PAIRS_OFF, STRICT],
    },
]


LENIENT = {"name": "lenient", "mode": "lenient"}
MODES = [STRICT, BALANCED, LENIENT]


def table_cell(case: str, word: int, heard: str) -> dict:
    """One cell of ADR-0011 §2's amended table: ``word`` heard as ``heard``, in every mode."""
    return {
        "case": case,
        "item": f"2:80 w{word} {case}",
        "start_word": 1,
        "report_words": [word],
        "checks": recited(words(1, min(word + 3, len(AYAH)), **{f"w{word}": heard})),
        "scorings": MODES,
    }


#: The other cells of the amended table (ADR-0011 §2, 2026-10-09).
CASES += [
    table_cell("missing_haraka", 3, "تمَسسَنَ"),
    table_cell("wrong_haraka", 3, "تِمَسسَنَ"),
    table_cell("haraka_added_at_sukun", 9, "ءَتتَخَذَتُم"),
    table_cell("word_initial_geminate_single", 11, "لَااهِ"),
    table_cell("single_decoded_double", 14, "يُخللِفَ"),
    table_cell("dhal_heard_as_zah", 9, "ءَتتَخَظتُم"),
]


#: The scoring each sukun cell asks for: a mode's own parameters with a 44-class head's sukun
#: evidence graded. Named by its mode, as ``SukunGradingTests`` names its cells.
SUKUN_SCORINGS = [
    {"name": mode, "mode": mode, "model_hears_sukun": True} for mode in ("strict", "balanced", "lenient")
]

#: The ayahs the sukun cells recite, as quran.db holds their phoneme words.
SUKUN_AYAHS = {(2, 80): AYAH, (112, 3): AYAH_112_3}

#: The sukun cells recite at half the module's pace, as ``partial_word`` recites slowly: a cell is
#: only a few words, and at a reciter's pace the cadence hands the whole item to one silence
#: flush, which grades nothing. Slower, the item spans several checks and the engine grades it.
SUKUN_PACE = CHARACTERS_PER_SECOND // 2


def sukun_cell(case: str, word: int, heard: str, surah: int = 2, ayah: int = 80) -> dict:
    """One cell of Muraja's sukun grading table: ``surah:ayah``'s ``word`` (1-based) heard as
    ``heard``, in every mode with ``model_hears_sukun`` on.

    The session starts on the cell's own word, so the cell grades that word alone: starting on
    word 1, a few words of cadence can settle the word ``correct`` before its last mark is heard,
    and the grade store keeps that verdict over the mark error the whole word shows."""
    reference = SUKUN_AYAHS[surah, ayah]
    return {
        "case": case,
        "item": f"{surah}:{ayah} w{word} {case}",
        "surah": surah,
        "ayah": ayah,
        "heard": heard,
        "start_word": word,
        "report_words": [word],
        "checks": recited(
            words(word, min(word + 3, len(reference)), reference, **{f"w{word}": heard}),
            pace=SUKUN_PACE,
        ),
        "scorings": SUKUN_SCORINGS,
    }


#: Muraja's sukun cells (#347): 2:80, and 112:3 for the reference's ڇ.
SUKUN_CASES = [
    # an empty tashkeel slot is not graded in any mode (the one cell the flag changes)
    sukun_cell("sukun_empty_slot", 3, "تمَسسَنَ"),
    sukun_cell("sukun_every_slot_empty", 14, "يخلف"),
    # a heard ْ or ڇ on a haraka slot is that vowel replaced, forgiven in lenient only
    sukun_cell("sukun_heard_on_haraka_slot", 3, "تْمَسسَنَ"),
    sukun_cell("sukun_qalqala_on_haraka_slot", 3, "تڇمَسسَنَ"),
    sukun_cell("sukun_heard_on_every_slot", 14, "يْخْلْفْ"),
    # a sukun site met empty, with ْ or with ڇ; a haraka there is an error in every mode
    sukun_cell("sukun_site_heard_empty", 9, "ءَتتَخَذتُم"),
    sukun_cell("sukun_site_heard_sukun", 9, "ءَتتَخَذْتُمْ"),
    sukun_cell("sukun_site_heard_qalqala", 9, "ءَتتَخَذڇتُم"),
    sukun_cell("sukun_site_heard_haraka", 9, "ءَتتَخَذَتُم"),
    # a bare run is no sukun site: a heard ْ there is no error, a haraka is (expecting nothing)
    sukun_cell("sukun_no_ref_mark_heard_sukun", 10, "عِںںںْدَ"),
    sukun_cell("sukun_no_ref_mark_heard_haraka", 10, "عِںںںَدَ"),
    # the و ا ء ي exemption covers a heard sukun, so those letters are no stricter than before
    sukun_cell("sukun_exempt_waw_bare", 1, "وقَاالُۥۥ"),
    sukun_cell("sukun_exempt_waw_sukun", 1, "وْقَاالُۥۥ"),
    sukun_cell("sukun_exempt_hamza_bare", 6, "ءييَاامَ"),
    sukun_cell("sukun_exempt_hamza_sukun", 6, "ءْييَاامَ"),
    # the reference's ڇ is sukun evidence: a fatha is an error, nothing or ْ or ڇ is a match
    sukun_cell("sukun_ref_qalqala_heard_haraka", 2, "يَلِدَ", surah=112, ayah=3),
    sukun_cell("sukun_ref_qalqala_heard_empty", 2, "يَلِد", surah=112, ayah=3),
    sukun_cell("sukun_ref_qalqala_heard_sukun", 2, "يَلِدْ", surah=112, ayah=3),
    sukun_cell("sukun_ref_qalqala_heard_qalqala", 2, "يَلِدڇ", surah=112, ayah=3),
    # the denominator rule: a tashkeel slot is never a term of the word score. The same word with
    # its س dropped (score 0.8) is heard twice, at the same mark slot — once empty, once with the
    # fatha — and must grade identically in quality, score and errors, as Muraja's
    # ``testAnEmptySlotLeavesTheWordExactlyAsGradedWithTheMarkHeard`` pins.
    sukun_cell("sukun_empty_slot_dropped_consonant", 3, "تمَسنَ"),
    sukun_cell("sukun_mark_heard_dropped_consonant", 3, "تَمَسنَ"),
]


def request(case: dict) -> dict:
    """The harness request for one case: 2:80 unless the case names its own ayah."""
    return {"surah": 2, "ayah": 80, **{key: value for key, value in case.items() if key != "case"}}


def main() -> None:
    """Record the flag-on cells through the harness built from :data:`SUKUN_COMMIT`."""
    requests = [request(case) for case in SUKUN_CASES]
    build, results = require_harness(SUKUN_COMMIT).run(requests)
    by_item: dict[str, list[dict]] = {}
    for result in results:
        by_item.setdefault(result["item"], []).append(result)
    fixtures = {
        "build": build,
        "cases": [
            {**asked, "case": case["case"], "expected": by_item[asked["item"]]}
            for case, asked in zip(SUKUN_CASES, requests)
        ],
    }
    SUKUN_FIXTURES_PATH.write_text(
        json.dumps(fixtures, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {SUKUN_FIXTURES_PATH}")


if __name__ == "__main__":
    main()
