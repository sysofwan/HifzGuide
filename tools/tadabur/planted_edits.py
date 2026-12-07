"""Planted dropped-vowel edits, their matched decoys and their split (#343).

The clean-tlog fine-tune (PRD #333) needs a real student mistake, a dropped vowel that turns
CV.CV into CVC.CV. This module plants it in real recitation audio: it crops the whole
emission of a short vowel at a :class:`tadabur.plant_sites.PlantSite`, so the consonant before
it is heard sakin, and labels the item ``sukun``. Every plant has a **decoy** made from the
same vowel at the same sample: the same crop, the same 10 ms crossfade and the same single
join, but only the first ``⌊n/2⌋`` of the vowel's ``n`` pitch periods (plus the remainder the
vowel carries past them, so both crops retime the same), so the vowel is shortened, not
removed, and is labelled ``unchanged``. Both renders take the periodic path with the period
estimated on the whole vowel, and the plant must be at least four periods long, or the pair is
refused and counted (:class:`tadabur.synthetic_edits.Unusable`). The plant and its decoy are
otherwise byte-equal left of the join and differ only in how much vowel follows it — no splice
artefact can tell a model "edited means sukun".

**v1 failed its admission (0/116 pairs, 2026-12-06).** The crop is the teacher's emission
step — one or two 40 ms CTC frames (7 of the 116 eval plants crop two) — not the acoustic
vowel: most of the vowel is still audible after it, so these plants are not training
material. ``planted_edits/EVAL_SITTING.md`` records the
result and why.

**The split.** ``planted_edit.train`` items come from #88's frame (``synthetic_edits
.timed_clips()``, audited clips of reciters no evaluation item uses); ``planted_edit.eval``
items come from clips staged for this work out of the ``h448``-unseen shards. :func:`check_split`
refuses a reciter or a recording (audio checksum) on both sides, a pair split apart, and an
eval clip from a trained shard or a train clip from an unseen one. ``planted_edit.eval`` is
barred from every training stream (:data:`tadabur.exposure.TRAINING_BARRED_USES`).

**The blind page.** :func:`blind_check` writes the owner's listen as truth-site skeletons
(``blind_check.jsonl``) plus the words of their references (``words.json``), which
``python -m tadabur.listening_session fetch --edit-check ... --edit-words ...`` copies and
``tadabur.tashkeel_audit_ui --edit-check --keep-edit-order`` serves. A row names the opaque
output file and the source's reference, carrier, mark and prescription — never the role, pair
or source clip — and a plant and its decoy sit half a list apart; the page must keep the
worklist's order (:func:`tadabur.edit_check.check_page_order` refuses it otherwise) or its
seeded shuffle would undo that. The owner's verdicts are committed after the sitting, not here.

Usage (from ``tools/``; ``stage`` and ``stage-train`` need the shard store and ``decode``
the GPU, so they run on ``cuda-dev`` or NAS scratch, never the Mac's disk)::

  python -m tadabur.planted_edits select --index stage/shard_index.jsonl \\
      --out tadabur/planted_edits/eval_clips.jsonl --count 400 \\
      --provenance tadabur/planted_edits/eval_selection.json
  python -m tadabur.planted_edits stage --index stage/shard_index.jsonl \\
      --clips tadabur/planted_edits/eval_clips.jsonl --audio-dir stage/clips \\
      --shard-cache stage/hf_cache
  python -m tadabur.planted_edits decode --clips tadabur/planted_edits/eval_clips.jsonl \\
      --audio-dir stage/clips --out stage/eval_frames.json
  python -m tadabur.planted_edits stage-train --index stage/full_index.jsonl \\
      --train-timed tadabur/synthetic_edits/base_frames.json \\
      --audio-dir stage/clips --shard-cache stage/hf_cache
  python -m tadabur.planted_edits generate --half eval \\
      --eval-timed stage/eval_frames.json --audio-dir stage/clips --out-dir stage/plants
  python -m tadabur.planted_edits generate \\
      --train-timed tadabur/synthetic_edits/base_frames.json \\
      --eval-timed stage/eval_frames.json --audio-dir stage/clips --out-dir stage/plants
  python -m tadabur.planted_edits blind-check   # redraw the worklist, no audio needed
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from training.tashkeel_eval import write_text_atomically

from .edit_check import PLANTED_BLIND_CHECK
from .exposure import (
    PLANTED_EDIT_EVAL,
    PLANTED_EDIT_TRAIN,
    TRAINING_BARRED_USES,
    ExposureRegistry,
    Source,
    barred_recordings,
    load_registry,
    unseen_barred_sources,
)
from .plant_sites import (
    PlantPair,
    PlantSite,
    drop_vowel,
    labelled_reference,
    plant_sites,
    plan_plants,
    planted_reference,
)
from .staged_audio import (
    PLANTED_EDIT,
    StagedClip,
    load_staged_clips,
    read_shard_index,
    stage_clips,
    verify_staged,
    write_staged_clips,
)
from .sukun_reference import MID_WORD, SukunSite, sukun_sites
from .synthetic_edit_plan import (
    AT_CARRIER,
    CROP,
    DECOY,
    EDIT,
    Change,
    TimedClip,
    rank,
    unique_recordings,
)
from .synthetic_edits import (
    PEAK_LIMIT,
    Unusable,
    check_disjoint,
    h448_unseen_shards,
    stage_in_parallel,
    timed_frames,
    write_item,
)
from .truth_sites import (
    HARAKA_CHARS,
    PENDING,
    SUKUN,
    SYNTHETIC_EDIT,
    TruthSite,
    write_truth_sites,
)

from .waveform_edits import (
    FADE,
    PERIODIC,
    DoesNotFit,
    Rendered,
    crop,
    period,
    whole_periods,
)

PLANTED_EDITS_DIR = Path(__file__).parent / "planted_edits"
PLANTS_PATH = PLANTED_EDITS_DIR / "plants.jsonl"
WORKLIST_PATH = PLANTED_EDITS_DIR / "blind_check.jsonl"
WORDS_PATH = PLANTED_EDITS_DIR / "words.json"
SUMMARY_PATH = PLANTED_EDITS_DIR / "summary.json"

SALT = "issue-343-planted-edits-v1"
#: The half a manifest item belongs to: #88's frame, or the ``h448``-unseen shards.
TRAIN, EVAL = "train", "eval"
SPLITS = (TRAIN, EVAL)
#: ``generate --half``'s value for both halves at once.
BOTH = "both"
#: The label of a decoy: the haraka at the carrier is still there.
UNCHANGED = "unchanged"
#: The shortest vowel a pair may crop: four pitch periods, so the decoy keeps two.
MIN_PERIODS = 4

#: The most eval clips the selector takes from one reciter, in salted rank order.
MAX_CLIPS_PER_RECITER = 3

SOURCE_FIELDS = ("audio_filename", "shard", "row_index", "reciter_id", "surah_ayah",
                 "num_samples", "audio_sha256")


# --- rendering -------------------------------------------------------------------------


@dataclass(frozen=True)
class PlantRender(Rendered):
    """One rendered item, and the source span it cropped."""

    change: Change


def render_plant_pair(pair: PlantPair, x: np.ndarray) -> dict[str, PlantRender]:
    """The plant and its decoy of ``pair`` from the source audio ``x``.

    The plant crops the vowel's whole span; the decoy crops the same start for the first
    ``⌊n/2⌋`` of its ``n`` pitch periods plus the remainder the vowel carries past them, so
    both crops remove whole periods and retime the same periods after the join by the same
    remainder. Both are rendered with the period estimated on the whole vowel, never a
    re-estimate of a crop: they may differ only in how much vowel follows the join, or the
    pair is :class:`Unusable`.
    """
    start, end = pair.start_sample, pair.end_sample
    length = end - start
    p = period(x[start:end])
    if p is None:
        raise Unusable("not_periodic", f"{pair.pair_id}: the vowel has no pitch period")
    periods, remainder = whole_periods(length, p)
    if periods < MIN_PERIODS:
        raise Unusable("too_few_periods",
                       f"{pair.pair_id}: {length} samples are {periods} periods of {p}")
    spans = {EDIT: (start, end),
             DECOY: (start, start + (periods // 2) * p + remainder)}
    try:
        rendered = {role: crop(x, span[0], span[1] - span[0], p)
                    for role, span in spans.items()}
    except DoesNotFit as error:
        raise Unusable("does_not_fit", f"{pair.pair_id}: {error}") from error
    return {
        role: PlantRender(item.samples, item.path, item.period, item.changed,
                          Change(AT_CARRIER, CROP, *spans[role], 0, None, None))
        for role, item in rendered.items()
    }


def render_plant_pairs(
    pairs: Iterable[PlantPair], audio: Callable[[str], np.ndarray]
) -> tuple[dict[str, dict[str, PlantRender]], Counter]:
    """Every pair's two renders by pair id, and the refusals counted by reason.

    ``audio(name)`` returns a staged clip's float32 samples. A refused pair is counted, never
    dropped silently."""
    rendered: dict[str, dict[str, PlantRender]] = {}
    refused: Counter = Counter()
    for pair in pairs:
        try:
            rendered[pair.pair_id] = render_plant_pair(pair, audio(pair.audio_filename))
        except Unusable as refusal:
            refused[refusal.reason] += 1
    return rendered, refused


# --- the manifest ----------------------------------------------------------------------


def opaque_id(item_id: str, salt: str = SALT) -> str:
    """A name for an item that says nothing about it: what the blind check sees."""
    return rank(item_id, salt)[:20]


def output_filename(item_id: str, salt: str = SALT) -> str:
    """The item's file name: the opaque id and a fixed extension.

    The extension is not the last letters of the digest, so a short source file name (a
    fixture's ``a.wav``) can never appear in it by coincidence: no name ending in ``.wav``
    is a substring of ``pe_<hash>.take.wav``."""
    return f"pe_{opaque_id(item_id, salt)}.take.wav"


def item_record(
    pair: PlantPair, role: str, source: StagedClip, rendered: PlantRender, output: dict,
    split: str,
) -> dict:
    """One manifest row: the item's provenance, the crop it made, and its label."""
    if split not in SPLITS:
        raise ValueError(f"{pair.pair_id}: {split!r} is not one of {SPLITS}")
    return {
        "item_id": f"{pair.pair_id}:{role}",
        "pair_id": pair.pair_id,
        "role": role,
        "split": split,
        "source": {name: getattr(source, name) for name in SOURCE_FIELDS},
        "reference": pair.reference,
        "word_offsets": list(pair.word_offsets),
        "reference_index": pair.reference_index,
        "label": SUKUN if role == EDIT else UNCHANGED,
        "labelled_reference": labelled_reference(pair, role),
        "change": asdict(rendered.change),
        "length_change": rendered.change.length_change,
        "render": {"path": rendered.path, "period_samples": rendered.period,
                   "changed_start": rendered.changed[0], "changed_end": rendered.changed[1]},
        "output": output,
    }


def _check_item(item: dict, salt: str = SALT) -> None:
    """The invariants one row must hold on its own: its id, label and output follow its
    change and its source."""
    item_id, role, reference = item["item_id"], item["role"], item["reference"]
    source = item["source"]
    if item_id != f"{item['pair_id']}:{role}":
        raise ValueError(f"{item_id}: the id does not name its pair and role")
    if role not in (EDIT, DECOY):
        raise ValueError(f"{item_id}: unknown role {role!r}")
    if item["split"] not in SPLITS:
        raise ValueError(f"{item_id}: unknown split {item['split']!r}")
    if item["label"] != (SUKUN if role == EDIT else UNCHANGED):
        raise ValueError(f"{item_id}: a {role} is not labelled {item['label']!r}")
    expected = (reference if role == DECOY
                else drop_vowel(reference, item["reference_index"] + 1))
    if item["labelled_reference"] != expected:
        raise ValueError(f"{item_id}: the labelled reference does not follow the crop")
    change, output = item["change"], item["output"]
    if change["kind"] != CROP or not (
            0 <= change["start_sample"] < change["end_sample"] <= source["num_samples"]):
        raise ValueError(f"{item_id}: the change is not a crop inside its source")
    if output["num_samples"] != source["num_samples"] + item["length_change"]:
        raise ValueError(f"{item_id}: output length does not follow the crop")
    if output["audio_filename"] != output_filename(item_id, salt):
        raise ValueError(f"{item_id}: output is not opaquely named")
    if output["peak"] > PEAK_LIMIT:
        raise ValueError(f"{item_id}: output clips")
    if output["audio_sha256"] == source["audio_sha256"]:
        raise ValueError(f"{item_id}: the output is its source, byte for byte")


def _check_pair(pair_id: str, edit: dict, decoy: dict) -> None:
    """The invariants a plant and its decoy hold together, and the #335 oracle on the
    source reference."""
    if any(edit[key] != decoy[key]
           for key in ("source", "reference", "word_offsets", "reference_index")):
        raise ValueError(f"{pair_id}: the plant and its decoy are not one source item")
    if edit["change"]["kind"] != CROP or decoy["change"]["kind"] != CROP:
        raise ValueError(f"{pair_id}: the pair is not cropped")
    if edit["change"]["start_sample"] != decoy["change"]["start_sample"]:
        raise ValueError(f"{pair_id}: the decoy is cropped at another sample")
    if edit["render"]["path"] != decoy["render"]["path"] or \
            edit["render"]["path"] != PERIODIC:
        raise ValueError(f"{pair_id}: the two renders do not share the periodic path")
    if not edit["length_change"] < decoy["length_change"] < 0:
        raise ValueError(f"{pair_id}: the decoy is not a shorter crop than the plant")
    # Both crops remove whole periods and retime the periods after the join by their
    # remainder: the same span, so the pitch right of the join is the same in both.
    retimed = {item["render"]["changed_end"] - item["change"]["start_sample"]
               + item["length_change"] for item in (edit, decoy)}
    if len(retimed) != 1:
        raise ValueError(f"{pair_id}: the two crops retime different spans after the join")
    reference = edit["reference"]
    offsets, index = tuple(edit["word_offsets"]), edit["reference_index"]
    if PlantSite(index) not in plant_sites(reference, offsets):
        raise ValueError(f"{pair_id}: C1 is no plant site")
    planted, planted_offsets = planted_reference(reference, offsets, PlantSite(index))
    if SukunSite(index, MID_WORD) not in sukun_sites(planted, planted_offsets):
        raise ValueError(f"{pair_id}: the planted reference gives C1 no mid-word sukun")
    if any(site.index == index for site in sukun_sites(reference, offsets)):
        raise ValueError(f"{pair_id}: the reference already prescribes sukun at C1")


def check_manifest(items: list[dict], salt: str = SALT) -> None:
    """Every pair invariant of the manifest, or ``ValueError``.

    One plant and one decoy per pair; the same source, reference and carrier; the same crop
    start and render path; the decoy shorter than the plant but longer than nothing; the plant
    labelled ``sukun`` and the decoy ``unchanged``, each with the labelled reference its role
    implies; outputs as long as the crop says, opaquely named, not clipping. The #335 rule is
    the oracle: the planted reference must give C1 a mid-word sukun and the source must not.
    """
    pairs: dict[str, dict[str, dict]] = {}
    for item in items:
        if item["role"] in pairs.setdefault(item["pair_id"], {}):
            raise ValueError(f"{item['item_id']}: duplicate role in its pair")
        pairs[item["pair_id"]][item["role"]] = item
        _check_item(item, salt)
    for pair_id, roles in sorted(pairs.items()):
        if set(roles) != {EDIT, DECOY}:
            raise ValueError(f"{pair_id}: has {sorted(roles)}, not one plant and one decoy")
        _check_pair(pair_id, roles[EDIT], roles[DECOY])


def read_items(path: Path | None = None, salt: str = SALT) -> list[dict]:
    """The committed plant manifest, checked."""
    with open(path if path is not None else PLANTS_PATH, encoding="utf-8") as f:
        items = [json.loads(raw) for raw in f if raw.strip()]
    check_manifest(items, salt)
    return items


# --- the split -------------------------------------------------------------------------


def check_split(items: list[dict]) -> None:
    """Fail unless the halves are disjoint by reciter and by recording, every pair sits
    whole in one half, and each clip is on the side its shard belongs to.

    The train half is audio ``h448`` trained on (so its plants add no new evaluation audio);
    the eval half is drawn from the 40 shards ``h448`` never saw. A recording is its audio
    checksum: Tadabur holds byte-identical clips under more than one file name and reciter id.
    A manifest generated for one half alone (``generate --half``) is checked the same way;
    the cross-half comparisons then have nothing on the other side.
    """
    unseen = set(h448_unseen_shards())
    halves: dict[str, list[dict]] = {split: [] for split in SPLITS}
    pair_splits: dict[str, set[str]] = {}
    for item in items:
        split, shard = item["split"], item["source"]["shard"]
        if split not in SPLITS:
            raise ValueError(f"{item['item_id']}: unknown split {split!r}")
        if (shard in unseen) != (split == EVAL):
            raise ValueError(f"{item['item_id']}: {split} plant on shard {shard}")
        halves[split].append(item)
        pair_splits.setdefault(item["pair_id"], set()).add(split)
    if split_apart := sorted(p for p, splits in pair_splits.items() if len(splits) != 1):
        raise ValueError(f"pairs on both sides of the split: {split_apart[:5]}")
    train, evaluation = halves[TRAIN], halves[EVAL]
    for name, key in (("reciter", ("reciter_id",)), ("recording", ("audio_sha256",)),
                      ("shard row", ("shard", "row_index"))):
        shared = {tuple(item["source"][k] for k in key) for item in train} & {
            tuple(item["source"][k] for k in key) for item in evaluation}
        if shared:
            raise ValueError(f"{name}(s) {sorted(shared)[:5]} are on both sides of the split")


#: Why an eval source is barred, keyed by :meth:`EvalSourceBans.refusal`'s reason.
REFUSAL_MESSAGES = {
    "another_use": "its recording is another use's",
    "h448_trained": "its recording is audio h448 trained on",
}


@dataclass(frozen=True)
class EvalSourceBans:
    """What no evaluation source may be, read once from the staging and exposure registries.

    :func:`check_unused_eval_sources` refuses an item on one of these rows, and
    :func:`select_eval_clips` drops such a row before it can be chosen, so the selector and
    the check cannot drift apart.
    """

    #: The ``(shard, row_index)`` of another use's recording, or of a row the registry ties to
    #: one (a checksum alias or a probable copy).
    other_uses: frozenset[Source]
    #: The audio checksums of :attr:`other_uses`, which refuse a staged row by its checksum.
    other_checksums: frozenset[str]
    #: ``(shard, row_index)`` of a row tied to a recording ``h448`` trained on.
    trained_rows: frozenset[Source]
    #: Every shard ``h448`` trained on.
    trained_shards: frozenset[int]

    @classmethod
    def read(
        cls, registry: ExposureRegistry, staged: Mapping[str, StagedClip]
    ) -> "EvalSourceBans":
        """The bans of a registry pair: every other use's recordings, and ``h448``'s audio."""
        elsewhere = [clip for clip in staged.values() if PLANTED_EDIT not in clip.uses]
        rows: set[Source] = set()
        for clip in elsewhere:
            rows |= registry.same_recording((clip.shard, clip.row_index))
        checksums = {clip.audio_sha256 for clip in elsewhere}
        barred_uses = [use for use in TRAINING_BARRED_USES if use != PLANTED_EDIT_EVAL]
        rows |= set(barred_recordings(barred_uses, registry))
        checksums |= {row.audio_sha256 for use in barred_uses
                      for row in registry.recordings.get(use, ()) if row.audio_sha256}
        trained_rows, trained_shards = unseen_barred_sources(registry)
        return cls(frozenset(rows), frozenset(checksums), trained_rows,
                   frozenset(trained_shards))

    def refusal(self, shard: int, row_index: int, checksum: str | None = None) -> str | None:
        """Why an eval source on that row is barred, as a key of :data:`REFUSAL_MESSAGES`, or
        ``None``. ``checksum`` is the row's audio checksum where one is known (a staged row
        has one; an index row has not)."""
        if (shard, row_index) in self.other_uses or (
                checksum is not None and checksum in self.other_checksums):
            return "another_use"
        if shard in self.trained_shards or (shard, row_index) in self.trained_rows:
            return "h448_trained"
        return None


def check_unused_eval_sources(
    items: list[dict], staged: Mapping[str, StagedClip] | None = None
) -> None:
    """Fail if an eval plant sits on a recording another use has, or on audio ``h448``
    trained on.

    The eval half must measure the model on audio no training or evaluation stream has taken:
    a recording of the frozen ``decode_evalset``, the sealed panel, a truth site or a mining
    pool clip would inflate or double-count it, and one of ``h448``'s shards -- or a row the
    registry ties to one, by a checksum alias or a probable copy -- is audio the warm start
    already trained on, whatever use lists it. Every comparison goes through the registry's
    recording relations (:meth:`tadabur.exposure.ExposureRegistry.same_recording`), so a
    re-staged recording under another row is the same audio. :func:`select_eval_clips` reads
    the same bans (:class:`EvalSourceBans`), so the selector never offers a refused row.
    """
    staged = staged if staged is not None else load_staged_clips()
    bans = EvalSourceBans.read(load_registry(), staged)
    for item in items:
        if item["split"] != EVAL:
            continue
        source = item["source"]
        if why := bans.refusal(source["shard"], source["row_index"], source["audio_sha256"]):
            raise ValueError(f"{item['item_id']}: {REFUSAL_MESSAGES[why]}")


# --- the exposure registry -------------------------------------------------------------


EXPOSURE_FIELDS = ("audio_filename", "shard", "row_index", "reciter_id", "start_sample",
                   "end_sample", "audio_sha256")


def exposure_rows(items: list[dict]) -> dict[str, list[dict]]:
    """This work's rows for the exposure registry (#89), per use: every source clip whole,
    its split's use. Each row is the registry's ``Exposure`` shape."""
    use = {TRAIN: PLANTED_EDIT_TRAIN, EVAL: PLANTED_EDIT_EVAL}
    rows: dict[str, set[tuple]] = {name: set() for name in use.values()}
    for item in items:
        if item["split"] not in SPLITS:
            raise ValueError(f"{item['item_id']}: unknown split {item['split']!r}")
        source = item["source"]
        rows[use[item["split"]]].add((
            source["audio_filename"], source["shard"], source["row_index"],
            source["reciter_id"], None, None, source["audio_sha256"],
        ))
    return {name: [dict(zip(EXPOSURE_FIELDS, row)) for row in sorted(rows[name], key=str)]
            for name in use.values()}


# --- the blind check -------------------------------------------------------------------


def _first_role(pair_id: str, salt: str = SALT) -> str:
    """The role a pair's first item has: a salted hash of the pair id, which never reaches
    the page."""
    return EDIT if int(rank(f"{pair_id}:role", salt), 16) % 2 == 0 else DECOY


def _blind_order(items: list[dict], salt: str = SALT) -> list[dict]:
    """The worklist order: the pairs' first items in salted order, then their second items in
    the same order, so a plant and its decoy are ``len(pairs)`` items apart and never tellable
    apart by adjacency. Three pairs are the fewest that keep two items between a pair, so a
    smaller manifest is refused rather than served with the two side by side."""
    by_pair: dict[str, dict[str, dict]] = {}
    for item in items:
        by_pair.setdefault(item["pair_id"], {})[item["role"]] = item
    for pair_id, roles in by_pair.items():
        if set(roles) != {EDIT, DECOY}:
            raise ValueError(f"{pair_id}: has {sorted(roles)}, not one plant and one decoy")
    if len(by_pair) < 3:
        raise ValueError(f"{len(by_pair)} pairs: a plant and its decoy would be "
                         f"{len(by_pair)} items apart, and three pairs is the fewest that "
                         "keeps two items between them")
    ordered = sorted(by_pair, key=lambda pair_id: rank(pair_id, salt))
    halves = ([], [])
    for pair_id in ordered:
        first = _first_role(pair_id, salt)
        halves[0].append(by_pair[pair_id][first])
        halves[1].append(by_pair[pair_id][DECOY if first == EDIT else EDIT])
    return [*halves[0], *halves[1]]


def _mark(item: dict) -> str:
    char = item["reference"][item["reference_index"] + 1]
    return next(name for name, value in HARAKA_CHARS.items() if value == char)


def blind_check(items: list[dict], salt: str = SALT) -> list[TruthSite]:
    """The owner's blind listen: one truth-site skeleton per item, in :func:`_blind_order`.

    A row names the opaque output file and the source's reference, carrier, mark and
    prescription, which a plant and its decoy share; ``heard`` is ``pending`` until the owner
    answers. It never names the pair, the role or the source clip.
    """
    sites = []
    for item in _blind_order(items, salt):
        mark = _mark(item)
        sites.append(TruthSite(
            site_id=f"{SYNTHETIC_EDIT}:{opaque_id(item['item_id'], salt)}",
            source=SYNTHETIC_EDIT,
            assumes_competent_reciter=False,
            audio_filename=item["output"]["audio_filename"],
            shard=item["source"]["shard"],
            start_sample=0,
            end_sample=item["output"]["num_samples"],
            audio_sha256=item["output"]["audio_sha256"],
            surah_ayah=item["source"]["surah_ayah"],
            reference=item["reference"],
            reference_index=item["reference_index"],
            mark=mark,
            prescribed=mark,
            heard=PENDING,
            stratum=PLANTED_BLIND_CHECK,
            stratum_population=len(items),
        ))
    return sites


def blind_check_words(items: list[dict]) -> dict[str, dict]:
    """Each item's ayah with the reference and word offsets its reference was read with."""
    words: dict[str, dict] = {}
    for item in items:
        entry = {"reference": item["reference"],
                 "word_offsets": list(item["word_offsets"])}
        key = item["source"]["surah_ayah"]
        if words.setdefault(key, entry) != entry:
            raise ValueError(f"{key}: items disagree on its reference or word offsets")
    return dict(sorted(words.items()))


def write_blind_check(items: list[dict]) -> list[TruthSite]:
    """Write the worklist and its words, and return the sites."""
    sites = blind_check(items)
    write_truth_sites(sites, WORKLIST_PATH)
    write_text_atomically(WORDS_PATH, json.dumps(
        {"ayahs": blind_check_words(items)}, ensure_ascii=False, indent=1, sort_keys=True
    ) + "\n")
    return sites


# --- the real run: staging, timing, generation ------------------------------------------


def requested_clips(path: Path) -> list[str]:
    """The ``audio_filename``s of a selection JSONL (any rows that name a clip)."""
    with open(path, encoding="utf-8") as f:
        return sorted({json.loads(raw)["audio_filename"] for raw in f if raw.strip()})


def carrier_clips(
    clips: Iterable[TimedClip], registry: Mapping[str, StagedClip],
    words_path: Path | None = None,
) -> list[str]:
    """The timed clips that carry at least one candidate pair, sorted by file name.

    :func:`plan_half` plans from the reference and the base teacher's step grid alone, never
    from audio, so the train half's staging can read only the shards those clips sit on:
    #88's 600 frame clips are spread one or two per shard, and most carry no site.
    """
    return sorted({pair.audio_filename for pair in plan_half(clips, registry, words_path)})


def _select_eval_clips(
    rows: Iterable[IndexRow], count: int | None
) -> tuple[list[IndexRow], Counter]:
    """:func:`select_eval_clips`'s selection and the rows it dropped, counted by rule."""
    import generate_phonemes
    from training.decode_evalset import MAX_CLIP_SECONDS, MIN_CLIP_SECONDS

    staged = load_staged_clips()
    bans = EvalSourceBans.read(load_registry(), staged)
    unseen = set(h448_unseen_shards())
    frame_reciters = {clip.reciter_id for clip in staged.values() if SYNTHETIC_EDIT in clip.uses}
    chosen: list[IndexRow] = []
    per_reciter: Counter = Counter()
    excluded: Counter = Counter()
    for row in sorted(rows, key=lambda r: (rank(r.audio_filename, SALT), r.audio_filename)):
        if count is not None and len(chosen) >= count:
            break
        clip = staged.get(row.audio_filename)
        if row.shard not in unseen:
            excluded["not_unseen_shard"] += 1
        elif row.reciter_id in frame_reciters:
            excluded["frame_reciter"] += 1
        elif not MIN_CLIP_SECONDS <= row.duration_s <= MAX_CLIP_SECONDS:
            excluded["duration"] += 1
        elif row.surah_ayah in generate_phonemes.FALLBACK_PHONEMES:
            excluded["phonetizer_unsupported"] += 1
        elif why := bans.refusal(row.shard, row.row_index,
                                 clip.audio_sha256 if clip is not None else None):
            excluded[why] += 1
        elif per_reciter[row.reciter_id] >= MAX_CLIPS_PER_RECITER:
            excluded["reciter_cap"] += 1
        else:
            per_reciter[row.reciter_id] += 1
            chosen.append(row)
    return chosen, excluded


def select_eval_clips(rows: Iterable[IndexRow], count: int | None = None) -> list[IndexRow]:
    """The eval half's clips, in selection order: eligible rows of the ``h448``-unseen
    shards, salted-ranked by file name and capped at :data:`MAX_CLIPS_PER_RECITER` per
    reciter; ``count`` cuts a prefix.

    A row is eligible when it sits on an unseen shard, lasts 1.5-50 s
    (``decode_evalset``'s bounds), has a phonetizable ayah, and is not an audio
    :class:`EvalSourceBans` bars, nor staged for another use. Reciters of #88's frame -- the
    clips staged with use ``synthetic_edit`` -- are left out whole, so the two halves share
    no reciter (:func:`check_split`). The cap is applied in salted order and ``count`` only
    cuts, so selecting more later adds tail clips and changes no earlier one.

    A staged row is checked by its checksum as well; an index row not yet staged has none,
    so a byte-identical copy of another use's audio is only caught once it is staged
    (:func:`check_unused_eval_sources` refuses it at ``generate``).
    """
    return _select_eval_clips(rows, count)[0]


def _select(args) -> None:
    """Write the eval half's selection -- the unseen shards' index, filtered and ordered by
    :func:`select_eval_clips`, as the JSONL ``stage`` and ``decode`` read back -- and, with
    ``--provenance``, how it was made: the index's checksum, the salt and cap, the count, the
    exclusion counts and the selection's own checksum, so a later run can be checked against
    it and the eval half regenerated from a pinned index."""
    rows = read_shard_index(args.index)
    chosen, excluded = _select_eval_clips(rows.values(), args.count)
    selection = "".join(json.dumps(asdict(row), ensure_ascii=False, sort_keys=True) + "\n"
                        for row in chosen)
    write_text_atomically(args.out, selection)
    if args.provenance is not None:
        record = {
            "salt": SALT,
            "max_clips_per_reciter": MAX_CLIPS_PER_RECITER,
            "count": args.count,
            "index_sha256": hashlib.sha256(args.index.read_bytes()).hexdigest(),
            "index_rows": len(rows),
            "selection_sha256": hashlib.sha256(selection.encode("utf-8")).hexdigest(),
            "selected": len(chosen),
            "reciters": len({row.reciter_id for row in chosen}),
            "excluded": dict(sorted(excluded.items())),
        }
        write_text_atomically(args.provenance, json.dumps(
            record, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"Selected {len(chosen)} eval clips into {args.out}")


def _stage_shards(
    requests: Mapping[str, frozenset[str]], index: Mapping[str, IndexRow], args,
    known: Mapping[str, StagedClip], write: Callable[[dict[str, StagedClip]], None],
) -> tuple[dict[str, StagedClip], list[str]]:
    """Stage ``requests`` from the shards ``index`` names: ``--workers`` shards at a time,
    each read once and deleted with only the requested rows materialized, and ``write``
    called after every shard with the clips it has staged so far."""
    from .shard_reader import iter_selected_rows

    wanted: dict[int, set[int]] = {}
    for name in requests:
        wanted.setdefault(index[name].shard, set()).add(index[name].row_index)
    groups: dict[int, dict[str, frozenset[str]]] = {}
    for name in sorted(requests):
        groups.setdefault(index[name].shard % args.workers, {})[name] = requests[name]

    def shard_rows(shard: int):
        return iter_selected_rows(shard, wanted[shard], cache_dir=args.shard_cache,
                                  columns=["audio", "reciter_id"])

    def run(group, checkpoint):
        return stage_clips(group, index, args.audio_dir, shard_rows, known,
                           on_shard_done=checkpoint)

    return stage_in_parallel([groups[k] for k in sorted(groups)], dict(known), run, write,
                             args.workers)


def _stage(args) -> None:
    """Stage named clips of the ``h448``-unseen shards for the eval half, and register them
    with use :data:`tadabur.staged_audio.PLANTED_EDIT`.

    Which clips is ``select``'s decision (#343), not this function's: it stages the names
    it is given, refusing one already registered for another use. The shards are read
    ``--workers`` at a time and each once, and the registry is rewritten after every shard
    (:func:`tadabur.synthetic_edits.stage_in_parallel`), so a resumed run re-verifies what
    it staged rather than re-downloading it.
    """
    index = read_shard_index(args.index)
    requests = {name: frozenset({PLANTED_EDIT}) for name in requested_clips(args.clips)}
    if unknown := sorted(set(requests) - set(index)):
        raise SystemExit(f"{len(unknown)} requested clips are in no indexed shard, e.g. "
                         f"{unknown[0]}")
    registry = load_staged_clips()
    others = {n: c for n, c in registry.items() if PLANTED_EDIT not in c.uses}
    if taken := sorted(set(requests) & set(others)):
        raise SystemExit(f"{taken[0]} is already registered for another use")
    known = {n: c for n, c in registry.items() if PLANTED_EDIT in c.uses}

    def write(entries: dict[str, StagedClip]) -> None:
        write_staged_clips([*others.values(), *entries.values()])
        print(f"  {len(entries)} planted-edit clips registered", flush=True)

    staged, _ = _stage_shards(requests, index, args, known, write)
    print(f"Staged {len(staged)} planted-edit clips into {args.audio_dir}")


def _stage_train(args) -> None:
    """Stage only the train half's clips that carry a candidate pair, from #88's frame.

    The frame's clips are spread one or two per Tadabur shard, so staging all of them reads
    every shard they touch; :func:`carrier_clips` needs no audio, so the shards whose clips
    carry no pair are never read: the rest are read one at a time and each cut and deleted
    (architect r8 ruling 4; ``--workers 1`` because the box SIGKILLs multi-shard staging).

    No registry row is written. #88 already recorded every frame clip's checksum and length,
    and :func:`tadabur.staged_audio.stage_clips` refuses a clip whose re-staged bytes differ
    from the registry's, so the audio on disk is exactly the audio the registry names.
    """
    registry = load_staged_clips()
    carriers = carrier_clips(read_timed_clips(args.train_timed), registry, args.words)
    if wrong := sorted(n for n in carriers if SYNTHETIC_EDIT not in registry[n].uses):
        raise SystemExit(f"{wrong[0]} is not staged for the train half")
    requests = {name: frozenset(registry[name].uses) for name in carriers}
    index = read_shard_index(args.index)
    if unknown := sorted(set(requests) - set(index)):
        raise SystemExit(f"{len(unknown)} pair-bearing frame clips are in no indexed "
                         f"shard, e.g. {unknown[0]}")

    def report(entries: dict[str, StagedClip]) -> None:
        # ``entries`` also carries the requested clips still waiting on a later shard (the
        # checkpoint's contract), so count what is on disk rather than what it holds.
        done = sum((args.audio_dir / name).exists() for name in requests)
        print(f"  {done} of {len(requests)} frame clips on disk", flush=True)

    staged, unlocatable = _stage_shards(requests, index, args, registry, report)
    if unlocatable:
        raise SystemExit(f"{len(unlocatable)} frame clips are in no indexed shard")
    print(f"Staged {len(staged)} of {len(requests)} pair-bearing frame clips into "
          f"{args.audio_dir}")


def _decode(args) -> None:
    """Time the staged eval clips whole with the base teacher, into the frame format
    :func:`read_timed_clips` reads (the same shape as ``synthetic_edits/base_frames.json``).
    A CUDA device needs the GPU (and queues behind the box's lock); ``--device cpu`` runs
    at fp32, which is how the eval half is timed while another job holds the GPU."""
    clips = {name: clip for name, clip in load_staged_clips().items()
             if PLANTED_EDIT in clip.uses}
    names = requested_clips(args.clips) if args.clips else sorted(clips)
    if unknown := sorted(set(names) - set(clips)):
        raise SystemExit(f"{unknown[0]} is not a staged planted-edit clip")
    record = timed_frames({name: clips[name] for name in names}, args.audio_dir, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8")
    print(f"Decoded {len(record['clips'])} clips into {args.out}")


def read_timed_clips(path: Path) -> list[TimedClip]:
    """A timed-clip file (``synthetic_edits`` frame format), checked against the registry."""
    registry = load_staged_clips()
    record = json.loads(path.read_text(encoding="utf-8"))
    if unknown := sorted(set(record["clips"]) - set(registry)):
        raise ValueError(f"{path}: {unknown[0]} is not in the staging registry")
    return [
        TimedClip.from_steps(name, registry[name].audio_sha256, registry[name].reciter_id,
                             registry[name].num_samples, frame["reference"],
                             [tuple(step) for step in frame["steps"]])
        for name, frame in sorted(record["clips"].items()) if frame["reference"] is not None
    ]


def ayah_offsets(
    clips: Iterable[TimedClip], registry: Mapping[str, StagedClip],
    words_path: Path | None = None,
) -> dict[str, tuple[int, ...]]:
    """Each clip's ayah word offsets, refusing a reference the committed timing was not taken
    against. The ayah is the staged clip's (``registry``), since a timed clip carries no
    ``surah_ayah`` of its own.

    ``words_path`` is a words file (``tadabur.edit_check``'s format) from the same phonetizer
    revision the references were read with; without one the ayat are phonetized now, which
    pins the run to the installed ``quran-transcript``.
    """
    clips = list(clips)
    ayahs = {clip.audio_filename: registry[clip.audio_filename].surah_ayah for clip in clips}
    if words_path is not None:
        from .edit_check import read_words

        words = read_words(words_path)
        if missing := sorted(set(ayahs.values()) - set(words)):
            raise ValueError(f"{words_path} has no words for {missing[0]}")
    else:
        from .waqf_segments import hafs_segment_reference, uthmani_words

        reference_of = hafs_segment_reference()
    offsets: dict[str, tuple[int, ...]] = {}
    for clip in clips:
        ayah = ayahs[clip.audio_filename]
        if ayah in offsets:
            continue
        if words_path is not None:
            reference, word_offsets = words[ayah]
        else:
            reference, word_offsets = reference_of(uthmani_words(ayah))
        if reference != clip.reference:
            raise ValueError(f"{clip.audio_filename}: {ayah} has another reference than its "
                             "timing was taken against")
        offsets[ayah] = tuple(word_offsets)
    return offsets


def plan_half(clips: Iterable[TimedClip], registry: Mapping[str, StagedClip],
              words_path: Path | None = None) -> list[PlantPair]:
    """Every plant every distinct recording of one half allows."""
    distinct = unique_recordings(clips)
    offsets = ayah_offsets(distinct, registry, words_path)
    return [pair for clip in distinct
            for pair in plan_plants(clip, offsets[registry[clip.audio_filename].surah_ayah])]


def _generate(args) -> None:
    """Plan, render and check the requested half(s); write the manifest, the summary, the
    worklist and its words. The audio goes to ``--out-dir/audio`` and stays there.

    ``--half`` renders one half alone -- the eval half first, so its page is served before
    #88's frame is staged -- and its items are the bytes a full run gives them: item ids are
    salted per pair, and neither half's planning or rendering reads the other.
    """
    from .audio import read_audio

    splits = SPLITS if args.half == BOTH else (args.half,)
    timed_paths = {TRAIN: args.train_timed, EVAL: args.eval_timed}
    if missing := [split for split in splits if timed_paths[split] is None]:
        raise SystemExit(f"--{missing[0]}-timed is required with --half {args.half}")
    registry = load_staged_clips()
    halves = {split: read_timed_clips(timed_paths[split]) for split in splits}
    expected_use = {TRAIN: SYNTHETIC_EDIT, EVAL: PLANTED_EDIT}
    for split, clips in halves.items():
        for clip in clips:
            if expected_use[split] not in registry[clip.audio_filename].uses:
                raise ValueError(f"{clip.audio_filename}: not staged for the {split} half")
    cache: dict[str, np.ndarray] = {}

    def audio(name: str) -> np.ndarray:
        if name not in cache:
            verify_staged(registry[name], args.audio_dir)
            cache[name] = read_audio(args.audio_dir / name, dtype="float32")[0]
        return cache[name]

    out_dir = args.out_dir / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    refused: Counter = Counter()
    for split, clips in halves.items():
        pairs = plan_half(clips, registry, args.words)
        rendered, refused_here = render_plant_pairs(pairs, audio)
        refused.update({f"{split} {reason}": count for reason, count in refused_here.items()})
        for pair in pairs:
            for role, plant in rendered.get(pair.pair_id, {}).items():
                item_id = f"{pair.pair_id}:{role}"
                output = write_item(plant.samples, out_dir / output_filename(item_id))
                items.append(item_record(pair, role, registry[pair.audio_filename], plant,
                                         output, split))
    if not items:
        raise SystemExit("no pair survived rendering")
    check_manifest(items)
    check_split(items)
    if TRAIN in halves:
        check_disjoint([item for item in items if item["split"] == TRAIN])
    check_unused_eval_sources(items, registry)

    items.sort(key=lambda item: item["item_id"])
    with open(PLANTS_PATH, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
    sites = write_blind_check(items)
    summary = {
        "salt": SALT,
        "fade_samples": FADE,
        "min_periods": MIN_PERIODS,
        "halves": {
            split: {
                "clips": len(unique_recordings(clips)),
                "timed_clips": len(clips),
                "pairs": len({item["pair_id"] for item in items if item["split"] == split}),
                "items": sum(item["split"] == split for item in items),
                "reciters": len({item["source"]["reciter_id"]
                                 for item in items if item["split"] == split}),
            }
            for split, clips in halves.items()
        },
        "refused": dict(sorted(refused.items())),
        "render_paths": dict(sorted(Counter(
            f"{item['role']} {item['render']['path']}" for item in items).items())),
        "output_seconds": round(sum(i["output"]["num_samples"] for i in items) / 16000, 1),
        "blind_check": dict(sorted(Counter(
            f"{i['label']} {i['split']}" for i in items).items())),
        "max_peak": max(item["output"]["peak"] for item in items),
    }
    write_text_atomically(SUMMARY_PATH, json.dumps(
        summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({**summary, "blind_check": len(sites)}, indent=2, ensure_ascii=False))


def _blind_check(args) -> None:
    """Redraw the worklist and its words from the committed manifest (no audio needed)."""
    items = read_items()
    check_split(items)
    sites = write_blind_check(items)
    print(json.dumps({"items": len(sites), "stratum_population": len(items)}))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select", help="choose the eval half's clips from the "
                                                "unseen shards' index")
    select.add_argument("--index", type=Path, required=True,
                        help="shard index of the h448-unseen shards")
    select.add_argument("--out", type=Path, required=True,
                        help="the selection JSONL (stage and decode --clips)")
    select.add_argument("--count", type=int, default=None,
                        help="how many clips to keep (default: every eligible clip); a "
                             "longer selection only adds tail clips")
    select.add_argument("--provenance", type=Path, default=None,
                        help="a JSON record of the selection's inputs and exclusion counts")
    stage = commands.add_parser("stage", help="stage unseen-shard clips for the eval half")
    stage.add_argument("--index", type=Path, required=True,
                       help="shard index of the h448-unseen shards")
    stage.add_argument("--clips", type=Path, required=True,
                       help="JSONL of the selected clips (rows with audio_filename)")
    stage.add_argument("--audio-dir", type=Path, required=True)
    stage.add_argument("--shard-cache", type=Path, required=True)
    stage.add_argument("--workers", type=int, default=4,
                       help="shards read at once (each 2.4 GB one is read once)")
    stage_train = commands.add_parser("stage-train", help="stage only the frame clips that "
                                                          "carry a candidate pair")
    stage_train.add_argument("--index", type=Path, required=True,
                             help="the shard index the frame's clips are looked up in")
    stage_train.add_argument("--train-timed", type=Path, required=True,
                             help="#88's timed frame clips (synthetic_edits/base_frames.json)")
    stage_train.add_argument("--audio-dir", type=Path, required=True)
    stage_train.add_argument("--shard-cache", type=Path, required=True)
    stage_train.add_argument("--workers", type=int, default=1,
                             help="shards read at once; the box killed multi-shard staging "
                                  "with exit 137, so one")
    stage_train.add_argument("--words", type=Path, default=None,
                             help="the words of the frame's ayat (the edit-check words "
                                  "format); default: phonetize them with the installed "
                                  "quran-transcript")
    decode = commands.add_parser("decode", help="time the staged eval clips (GPU, or CPU at "
                                                "fp32)")
    decode.add_argument("--clips", type=Path, default=None,
                        help="the clips to decode (default: every staged planted-edit clip)")
    decode.add_argument("--audio-dir", type=Path, required=True)
    decode.add_argument("--out", type=Path, required=True)
    decode.add_argument("--device", default="cuda")
    generate = commands.add_parser("generate", help="render a half or both, with the manifest "
                                                   "and the worklist")
    generate.add_argument("--half", choices=(*SPLITS, BOTH), default=BOTH,
                          help="render one half alone (the eval half can be served before "
                               "#88's frame is staged) or both")
    generate.add_argument("--train-timed", type=Path, default=None,
                          help="#88's timed frame clips (synthetic_edits/base_frames.json); "
                               "needed with --half train or both")
    generate.add_argument("--eval-timed", type=Path, default=None,
                          help="the eval half's timed clips (decode --out); needed with "
                               "--half eval or both")
    generate.add_argument("--audio-dir", type=Path, required=True,
                          help="where both halves' staged WAVs are")
    generate.add_argument("--out-dir", type=Path, required=True,
                          help="the run's own directory; rendered audio goes to "
                               "<out-dir>/audio")
    generate.add_argument("--words", type=Path, default=None,
                          help="the words of the ayat (the edit-check words format); default: "
                               "phonetize them with the installed quran-transcript")
    commands.add_parser("blind-check", help="redraw the worklist from the manifest")
    args = parser.parse_args()
    commands_by_name = {"select": _select, "stage": _stage, "stage-train": _stage_train,
                        "decode": _decode, "generate": _generate, "blind-check": _blind_check}
    commands_by_name[args.command](args)


if __name__ == "__main__":
    main()
