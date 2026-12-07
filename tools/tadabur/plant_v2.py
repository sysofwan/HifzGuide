"""The whole-vowel plant pilot (#379): v1's crops missed most of the vowel.

#343's plants cropped the teacher's one 40 ms CTC step at the start of a vowel that sounds
for much longer, so a listener heard the haraka still there (0/116 pairs admitted). This
pilot crops the **whole voiced run** from C1's emission end to the voicing offset before C2,
found on a 5 ms hop from periodicity and energy, and keeps v1's decoy, crossfade, join and
pair invariants unchanged. It is a pilot: 20 pairs, one owner sitting, a fixed gate.

**Sites.** The population is #343's train-half pairs: :func:`tadabur.plant_sites.plan_plants`
on #88's train frame (its sukun oracle and its adjacent anchored vowel emission with join
clearance), kept when the *acoustic* C2 is voiceless (:data:`VOICELESS_C2`, tier 1) or breathy
(:data:`BREATHY_C2`, tier 2) and C2's emission is anchored, and C1 is neither qalqala nor a
sonorant. The acoustic sets are the architect's, not the tajweed ``hams`` flag: between vowels
ح and ه are often breathy-voiced, and today's recitation devoices ط and ق, so only an acoustic
edge ends the voicing reliably. Tier-2 sites rank after every tier-1 site and are used only
when tier 1 cannot fill the cut. Reciters with a ``not_hafs`` verdict anywhere are excluded
whole, as are :data:`PLANT_SITTING_NOT_HAFS` (the reciters #343's eval sittings named).

**The finder.** :func:`find_voicing_run` slides a 456-sample (28.5 ms, two periods at 70 Hz)
frame — the shortest window :func:`tadabur.waveform_edits.period` accepts — on the
:data:`HOP` grid inside ``[C1's emission end, C2's emission end]``. A frame is voiced when it
is periodic **and** its first and last 5 ms are energetic relative to the window's loudest
hop: periodicity rejects a loud consonant, and the two energy checks reject a faint but still
periodic vowel tail (the tail can otherwise extend the run far past the voicing offset). The
run is the longest contiguous stretch of voiced frames; its bounds are a frame start and a
frame end, so they carry the frame's 28.5 ms resolution, while the energy is measured per hop.

**The crop.** The run's ``(start, end)`` becomes a :class:`tadabur.plant_sites.PlantPair`
(prefix ``vowel_run:``) and :func:`tadabur.planted_edits.render_plant_pair` renders it
unchanged: the plant removes the whole run, the decoy the same start with ``⌊n/2⌋`` of its
``n`` periods plus the remainder, both with the 10 ms crossfade, the same join and the same
period estimate. Refusals are counted by reason (``no_voicing_run``, ``not_periodic``,
``too_few_periods``, ``does_not_fit``, ``cap``).

**The walk.** :func:`walk_pairs` takes the rank-ordered candidates (salted pair id, tier 1
then tier 2), at most one pair per recording and two per reciter, and stops at ``count``.
Taking a prefix never reorders an earlier one. The walked clip list is recorded.

**The instruments, never gates.** ``generate`` writes each render's residual voiced duration
between C1 and C2 into ``summary.json``. It is the coarse finder's measurement, so it cannot
resolve a residual shorter than that 456-sample frame: a reading of 0 means "below the
instrument's floor", not "no voicing". The base teacher's re-decode is a separate, optional
report; neither decides anything.

**The gate.** :func:`gate_passes` is #343's ruling 5 over the owner's verdicts: plants
admitted ≥ 14/20, pairs ≥ 12/20, at most 2 items heard unnatural. :func:`readout` applies it
through :mod:`tadabur.planted_edits_admission` (merged from ``agent/plant-verdicts``) and
refuses a population that is not the pilot's :data:`DEFAULT_COUNT`.

Usage (from ``tools/``; staging and the real run belong on ``cuda-dev`` or NAS scratch)::

  python -m tadabur.plant_v2 generate --timed <timed frames> --audio-dir <staged clips> \\
      --out-dir <run dir> --words <words.json> --verdicts <verdicts.jsonl> --count 20
  python -m tadabur.plant_v2 readout --verdicts <verdicts.jsonl> \\
      --worklist <run dir>/blind_check.jsonl --plants <run dir>/plants.jsonl \\
      --out <run dir>/readout.json

:mod:`tadabur.plant_v2_redecode` is the separate, optional base-teacher re-decode instrument.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from training.tashkeel_eval import write_text_atomically

from . import exclusions
from .plant_sites import PlantPair, plan_plants
from .planted_edits import (
    TRAIN,
    PlantRender,
    ayah_offsets,
    blind_check,
    blind_check_words,
    check_manifest,
    check_split,
    item_record,
    output_filename,
    read_items as _read_checked,
    read_timed_clips,
    render_plant_pair,
)
from .planted_edits_admission import read_admission_and_judged, unnatural_count
from .staged_audio import StagedClip, load_staged_clips, verify_staged
from .synthetic_edit_plan import DECOY, EDIT, TimedClip, rank, unique_recordings
from .synthetic_edits import Unusable, check_disjoint, write_item
from .truth_sites import SYNTHETIC_EDIT, write_truth_sites
from .waveform_edits import MIN_PITCH_HZ, period

SALT = "issue-379-plant-v2-v1"
#: The finder's hop: 5 ms at 16 kHz.
HOP = 80
#: The shortest window :func:`tadabur.waveform_edits.period` accepts (two periods at
#: :data:`tadabur.waveform_edits.MIN_PITCH_HZ`): 456 samples, 28.5 ms, so periodicity is not
#: decided on a slice too short to carry two pitches.
WINDOW = 2 * (16000 // MIN_PITCH_HZ)
#: A voiced frame's first and last hop must each hold this fraction of the window's loudest
#: hop energy: it keeps a faint periodic tail, already past the voicing offset, from extending
#: the run.
ENERGY_FRACTION = 0.1
#: Tier 1: the voiceless obstruents as recited today, ط and ق included.
VOICELESS_C2 = frozenset("تثخسشصفكطق")
#: Tier 2: often breathy-voiced between vowels, so their voicing offset is weak.
BREATHY_C2 = frozenset("حه")
#: C1 may not be a qalqala letter or a sonorant: the crop would be heard as a hold or blend.
QALQALA = frozenset("قطبجد")
SONORANTS = frozenset("لمنروي")
#: The reciters #343's eval sittings called "not hafs", from the six notes and #379.
PLANT_SITTING_NOT_HAFS = frozenset({32, 51, 78, 586})
#: At most one pair per recording (audio checksum) and two per reciter, applied in rank order.
MAX_PAIRS_PER_RECITER = 2
#: ``generate``'s default cut: the pilot's 20 pairs.
DEFAULT_COUNT = 20
#: The mining pool's committed manifest, architect r5 answer 4's second reciter source.
MINING_POOL_CLIPS = Path(__file__).parent / "mining_pool" / "clips.jsonl"

_AUDIO_NAME = re.compile(r":([^:#]+\.wav)#")
_SPEAKER = re.compile(r"spk(\d+)")


# --- the finder -----------------------------------------------------------------------


def find_voicing_run(x: np.ndarray, lo: int, hi: int) -> tuple[int, int] | None:
    """The voiced run inside ``[lo, hi)`` as ``(start, end)`` samples, or ``None``.

    Frames of :data:`WINDOW` samples start every :data:`HOP` from ``lo`` and stay inside
    ``[lo, hi)``. A frame is voiced when :func:`tadabur.waveform_edits.period` finds a pitch in
    it and both its first and last :data:`HOP` samples carry at least
    :data:`ENERGY_FRACTION` of the loudest hop's energy. The longest contiguous stretch of
    voiced frames is returned from its first frame's start to its last frame's end.
    """
    x = np.asarray(x)
    lo, hi = max(int(lo), 0), min(int(hi), len(x))
    starts = list(range(lo, hi - WINDOW + 1, HOP))
    if not starts:
        return None

    def energy(start: int) -> float:
        block = x[start:start + HOP]
        return float(np.dot(block, block))

    peak = max(energy(start) for start in starts)
    if peak == 0.0:
        return None
    voiced = [
        period(x[start:start + WINDOW]) is not None
        and energy(start) >= ENERGY_FRACTION * peak
        and energy(start + WINDOW - HOP) >= ENERGY_FRACTION * peak
        for start in starts
    ]
    best: tuple[int, int] | None = None
    first: int | None = None
    for i, is_voiced in enumerate([*voiced, False]):
        if is_voiced and first is None:
            first = i
        elif not is_voiced and first is not None:
            run = (starts[first], starts[i - 1] + WINDOW)
            if best is None or run[1] - run[0] > best[1] - best[0]:
                best = run
            first = None
    return best


def residual_voiced_samples(x: np.ndarray, lo: int, hi: int) -> int:
    """How many samples of ``[lo, hi)`` :func:`find_voicing_run` calls voiced: the residual
    vowel left between C1 and C2. Reported, never a gate.

    It is the same 28.5 ms-frame finder, so a residual shorter than :data:`WINDOW` samples
    reads 0: the reading is a floor, not a sample-exact count."""
    run = find_voicing_run(x, lo, hi)
    return 0 if run is None else run[1] - run[0]


# --- the site filter ------------------------------------------------------------------


def site_tier(reference: str, c1: int) -> int | None:
    """The tier of the plant site whose C1 is ``reference[c1]``: 1 for a voiceless C2, 2 for
    a breathy one, ``None`` when it is no site of this pilot (module docstring)."""
    if not 0 <= c1 < len(reference) - 2:
        return None
    if reference[c1] in QALQALA | SONORANTS:
        return None
    c2 = reference[c1 + 2]
    if c2 in VOICELESS_C2:
        return 1
    if c2 in BREATHY_C2:
        return 2
    return None


def _pool_reciters(path: Path = MINING_POOL_CLIPS) -> dict[str, int]:
    """The mining pool's clip name -> reciter, where its manifest is committed."""
    if not path.exists():
        return {}
    reciters = {}
    with open(path, encoding="utf-8") as f:
        for raw in f:
            row = json.loads(raw) if raw.strip() else None
            if row is not None and isinstance(row.get("reciter_id"), int):
                reciters[row["audio_filename"]] = row["reciter_id"]
    return reciters


def excluded_reciters(
    item_ids: Iterable[str], reciter_of: Mapping[str, int],
    pool: Mapping[str, int] | None = None,
) -> tuple[frozenset[int], list[str]]:
    """The reciters a set of ``not_hafs`` verdict ids excludes, and the ids that name none.

    An id names a file between its colon and ``#``; ``reciter_of`` (the staging registry)
    decides that file's reciter, then the mining pool's manifest (architect r5 answer 4), and
    a ``spkNNNN`` in the file name is the fallback. An id none of those names is reported,
    never guessed, and the whole set is recorded in the run's summary so the run reproduces
    after the verdicts file changes.
    """
    reciters = set(PLANT_SITTING_NOT_HAFS)
    unresolved = []
    for item_id in sorted(item_ids):
        match = _AUDIO_NAME.search(item_id)
        name = match.group(1) if match else None
        if name is not None and name in reciter_of:
            reciters.add(reciter_of[name])
            continue
        if name is not None:
            if pool is None:
                pool = _pool_reciters()
            if name in pool:
                reciters.add(pool[name])
                continue
        speaker = _SPEAKER.search(name or item_id)
        if speaker is None:
            unresolved.append(item_id)
        else:
            reciters.add(int(speaker.group(1)))
    return frozenset(reciters), unresolved


# --- the rank-ordered walk ------------------------------------------------------------


@dataclass
class Walk:
    """One cut of the rank-ordered candidates: the accepted pairs, their rendered roles,
    the refusals by reason, the clip visits and reads, and whether tier 2 was needed."""

    pairs: list[PlantPair] = field(default_factory=list)
    renders: dict[str, dict[str, PlantRender]] = field(default_factory=dict)
    refused: Counter = field(default_factory=Counter)
    #: Every candidate recording the walk reached, in walk order (a clip may repeat).
    walked_clips: list[str] = field(default_factory=list)
    #: The recordings the walk read, in first-read order (a ``cap`` refusal reads nothing).
    staged_clips: list[str] = field(default_factory=list)
    tier2_used: bool = False


def _pair_id(clip: TimedClip, c1: int) -> str:
    return f"vowel_run:{clip.audio_filename}:{c1}"


def walk_pairs(
    clips: Iterable[TimedClip], offsets: Mapping[str, Sequence[int]],
    audio: Callable[[str], np.ndarray], excluded: Iterable[int], count: int,
) -> Walk:
    """The first ``count`` pairs the rank-ordered, capped walk accepts (module docstring).

    Candidates are #343's :func:`tadabur.plant_sites.plan_plants` pairs, kept by
    :func:`site_tier` and by C2's emission being anchored. They are walked tier 1 then tier 2,
    each in salted rank order, with at most one pair per recording and
    :data:`MAX_PAIRS_PER_RECITER` per reciter; a skipped candidate is counted ``cap``. A
    candidate the finder or the render refuses is counted by its reason and the walk goes on.
    ``walked_clips`` records every candidate reached (refused ones included); ``staged_clips``
    the distinct recordings read.
    """
    excluded = frozenset(excluded)
    candidates: dict[int, list[tuple[TimedClip, int]]] = {1: [], 2: []}
    for clip in unique_recordings(clips):
        if clip.reciter_id in excluded:
            continue
        for pair in plan_plants(clip, offsets[clip.audio_filename]):
            c1 = pair.reference_index
            tier = site_tier(clip.reference, c1)
            if tier is None or c1 + 2 not in clip.anchors:
                continue
            candidates[tier].append((clip, c1))

    walk = Walk()
    recordings: set[str] = set()
    per_reciter: Counter = Counter()
    for tier in (1, 2):
        ordered = sorted(candidates[tier], key=lambda pair: rank(_pair_id(*pair), SALT))
        for clip, c1 in ordered:
            if len(walk.pairs) >= count:
                break
            walk.walked_clips.append(clip.audio_filename)
            if (clip.audio_sha256 in recordings
                    or per_reciter[clip.reciter_id] >= MAX_PAIRS_PER_RECITER):
                walk.refused["cap"] += 1
                continue
            if clip.audio_filename not in walk.staged_clips:
                walk.staged_clips.append(clip.audio_filename)
            run = find_voicing_run(audio(clip.audio_filename), clip.token(c1).end,
                                   clip.token(c1 + 2).end)
            if run is None:
                walk.refused["no_voicing_run"] += 1
                continue
            pair = PlantPair(clip.audio_filename, clip.audio_sha256, clip.reciter_id,
                             clip.reference, tuple(offsets[clip.audio_filename]), c1,
                             run[0], run[1], "vowel_run:")
            try:
                rendered = render_plant_pair(pair, audio(clip.audio_filename))
            except Unusable as refusal:
                walk.refused[refusal.reason] += 1
                continue
            walk.pairs.append(pair)
            walk.renders[pair.pair_id] = rendered
            recordings.add(clip.audio_sha256)
            per_reciter[clip.reciter_id] += 1
    walk.tier2_used = any(site_tier(pair.reference, pair.reference_index) == 2
                          for pair in walk.pairs)
    return walk


# --- the gate -------------------------------------------------------------------------


def gate_passes(plants_admitted: int, pairs_admitted: int, unnatural: int) -> bool:
    """#343's ruling 5: plants admitted ≥ 14/20, pairs ≥ 12/20, at most 2 unnatural."""
    return plants_admitted >= 14 and pairs_admitted >= 12 and unnatural <= 2


def readout(
    verdicts_path: Path, worklist_path: Path, plants_path: Path,
    count: int = DEFAULT_COUNT,
) -> dict:
    """The pilot's gate from the owner's verdicts, through the shared #343 admission.

    The pilot fixes its population at ``count`` pairs, so a run of any other size has no
    defined gate (14 of 19 would otherwise "pass") and is refused. Never a second admission
    reader: :func:`tadabur.planted_edits_admission.read_admission_and_judged` counts the train
    split under this work's salt, and :func:`unnatural_count` counts naturalness over the same
    validated items — independently of the mark heard, which the admission buckets stop at.
    """
    record, judged = read_admission_and_judged(verdicts_path, worklist_path, plants_path,
                                               TRAIN, SALT)
    made = record["pairs"]["pairs"]
    if made != count:
        raise ValueError(f"{plants_path}: {made} pairs, not the pilot's {count}")
    counts = {
        "plants": record["plants"]["admitted"],
        "pairs": record["pairs"]["admitted"],
        "unnatural": unnatural_count(judged),
    }
    return {"admission": record,
            "gate": {**counts,
                     "passes": gate_passes(counts["plants"], counts["pairs"],
                                           counts["unnatural"])}}


# --- the manifest ---------------------------------------------------------------------


def read_items(path: Path) -> list[dict]:
    """The run's manifest, checked by :func:`tadabur.planted_edits.check_manifest` under this
    pilot's salt."""
    return _read_checked(path, SALT)


def _offsets_by_clip(
    clips: Iterable[TimedClip], registry: Mapping[str, StagedClip], words: Path | None
) -> dict[str, tuple[int, ...]]:
    """Each clip's word offsets from its ayah's words (the v1 reader), by file name."""
    by_ayah = ayah_offsets(clips, registry, words)
    return {clip.audio_filename: by_ayah[registry[clip.audio_filename].surah_ayah]
            for clip in clips}


# --- the real run ---------------------------------------------------------------------


def _generate(args) -> None:
    """Walk the sites, render the pairs, and write the manifest, the worklist and its words,
    the summary and the audio into ``--out-dir``."""
    from .audio import read_audio

    registry = load_staged_clips()
    clips = read_timed_clips(args.timed)
    for clip in clips:
        if SYNTHETIC_EDIT not in registry[clip.audio_filename].uses:
            raise ValueError(f"{clip.audio_filename}: not staged for the train half")
    offsets = _offsets_by_clip(clips, registry, args.words)
    excluded, unresolved = excluded_reciters(
        exclusions.not_hafs_ids(args.verdicts),
        {name: clip.reciter_id for name, clip in registry.items()})
    cache: dict[str, np.ndarray] = {}

    def audio(name: str) -> np.ndarray:
        if name not in cache:
            verify_staged(registry[name], args.audio_dir)
            cache[name] = read_audio(args.audio_dir / name, dtype="float32")[0]
        return cache[name]

    walk = walk_pairs(clips, offsets, audio, excluded, args.count)
    audio_dir = args.out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    clips_by_name = {clip.audio_filename: clip for clip in clips}
    items: list[dict] = []
    for pair in walk.pairs:
        source = registry[pair.audio_filename]
        rendered_pair = walk.renders[pair.pair_id]
        for role in (EDIT, DECOY):
            item_id = f"{pair.pair_id}:{role}"
            rendered = rendered_pair[role]
            output = write_item(rendered.samples, audio_dir / output_filename(item_id, SALT))
            items.append(item_record(pair, role, source, rendered, output, TRAIN))
    if not items:
        raise SystemExit("no pair survived the walk")
    items.sort(key=lambda item: item["item_id"])
    check_manifest(items, SALT)
    check_split(items)
    check_disjoint(items)

    pairs_by_id = {pair.pair_id: pair for pair in walk.pairs}
    residual: dict[str, dict] = {}
    for item in items:
        pair = pairs_by_id[item["pair_id"]]
        clip = clips_by_name[pair.audio_filename]
        samples = residual_voiced_samples(
            walk.renders[pair.pair_id][item["role"]].samples,
            clip.token(pair.reference_index).end,
            clip.token(pair.reference_index + 2).end + item["length_change"])
        residual[item["item_id"]] = {"samples": samples,
                                     "periods": round(samples / item["render"]["period_samples"], 2)}

    with open(args.out_dir / "plants.jsonl", "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
    write_truth_sites(blind_check(items, SALT), args.out_dir / "blind_check.jsonl")
    write_text_atomically(args.out_dir / "words.json", json.dumps(
        {"ayahs": blind_check_words(items)}, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    summary = {
        "salt": SALT,
        "count": args.count,
        "pairs": len(walk.pairs),
        "items": len(items),
        "reciters": len({pair.reciter_id for pair in walk.pairs}),
        "tier2_used": walk.tier2_used,
        "walked_clips": walk.walked_clips,
        "staged_clips": walk.staged_clips,
        "refused": dict(sorted(walk.refused.items())),
        "excluded_reciters": sorted(excluded),
        "unresolved_not_hafs_ids": unresolved,
        "residual_voiced": residual,
    }
    write_text_atomically(args.out_dir / "summary.json", json.dumps(
        summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({key: summary[key] for key in ("pairs", "items", "tier2_used", "refused")},
                     indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="walk, render and write the run")
    generate.add_argument("--timed", type=Path, required=True,
                          help="timed clips of the train frame (synthetic_edits frame format)")
    generate.add_argument("--audio-dir", type=Path, required=True,
                          help="where the staged WAVs are")
    generate.add_argument("--out-dir", type=Path, required=True,
                          help="the run's own directory; audio goes to <out-dir>/audio")
    generate.add_argument("--words", type=Path, default=None,
                          help="the words of the frame's ayat (the edit-check words format); "
                               "default: phonetize with the installed quran-transcript")
    generate.add_argument("--verdicts", type=Path, default=exclusions.VERDICTS_PATH,
                          help="the verdicts the not_hafs reciters are read from")
    generate.add_argument("--count", type=int, default=DEFAULT_COUNT,
                          help="the number of pairs to cut (default: the pilot's 20)")
    readout_ = commands.add_parser(
        "readout", help="the sitting's gate through the shared #343 admission")
    readout_.add_argument("--verdicts", type=Path, required=True,
                          help="the owner's answers, copied beside this run after the sitting")
    readout_.add_argument("--worklist", type=Path, required=True,
                          help="the run's blind_check.jsonl")
    readout_.add_argument("--plants", type=Path, required=True,
                          help="the run's plants.jsonl")
    readout_.add_argument("--count", type=int, default=DEFAULT_COUNT,
                          help="the pilot's population (default: 20)")
    readout_.add_argument("--out", type=Path, default=None,
                          help="write the admission and gate record here")
    args = parser.parse_args()
    if args.command == "generate":
        _generate(args)
    elif args.command == "readout":
        record = readout(args.verdicts, args.worklist, args.plants, count=args.count)
        text = json.dumps(record, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        if args.out is not None:
            write_text_atomically(args.out, text)
        print(text, end="")


if __name__ == "__main__":
    main()
