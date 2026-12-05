"""Fixture recitations for the planted dropped-vowel edits' tests (#343).

A fixture recitation is a one-word reference in which every character is a burst of its own
pure tone, centred in a slot of silence, and the teacher "emitted" each character over
exactly its burst. So "is the vowel still there" can be read off the samples (the tone of
its pitch), and the vowel's emission is the span a plant removes whole. The haraka is the
lowest tone (100 Hz, a 160-sample pitch period); every other character is at least 25 Hz
away from it and from its neighbours.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .plant_sites import PlantPair, plan_plants
from .planted_edits import item_record, output_filename, render_plant_pair
from .staged_audio import StagedClip
from .synthetic_edit_plan import TimedClip, Token
from .truth_panel_worklist import PanelText, without_tashkeel

FATHA = "َ"
#: Character order fixes the pitch: 100 Hz for the fatha, then 25 Hz more per character.
CHARS = FATHA + "بكتردمنل"
#: Samples per character slot (0.2 s) and per burst, centred in it: so a burst is always at
#: least 800 samples from either neighbour's burst.
SLOT = 3200
BURST = 1600
RECITER = 7
#: A shard ``h448`` trained on, and one of the 40 it never saw.
TRAINED_SHARD, UNSEEN_SHARD = 100, 5

#: Every site of this reference: C1 at 2, 4, 6, 8, 10 and 12 (the first letter is
#: word-initial, the last has no C2 after it).
REFERENCE = "لَمَنَكَتَبَرَدَ"
SITES = [2, 4, 6, 8, 10, 12]
OFFSETS = [0, len(REFERENCE)]


def hexdigest(name: str) -> str:
    """A stand-in audio checksum: one recording per file name."""
    return hashlib.sha256(name.encode("utf-8")).hexdigest()


def pitch(char: str) -> float:
    return 100.0 + 25.0 * CHARS.index(char)


def recitation(
    name: str, reference: str = REFERENCE, reciter: int = RECITER, vowel_burst: int = BURST,
    noise: str = "", audio_sha256: str | None = None,
) -> tuple[TimedClip, np.ndarray]:
    """A clip of ``reference`` (one word, no spaces) and its audio.

    A character of ``noise`` is a burst of seeded white noise, not a tone; the fatha's burst
    is ``vowel_burst`` samples long, every other character's is :data:`BURST`. Every
    reference position is anchored, as a perfect decode would leave it."""
    rng = np.random.default_rng(0)
    slots, tokens = [], []
    for i, char in enumerate(reference):
        length = vowel_burst if char == FATHA else BURST
        start = i * SLOT + (SLOT - length) // 2
        t = (np.arange(length) + start) / 16000.0
        burst = (rng.uniform(-1, 1, length) if char in noise
                 else np.sin(2 * np.pi * pitch(char) * t))
        slot = np.zeros(SLOT)
        slot[(SLOT - length) // 2:(SLOT + length) // 2] = 0.3 * burst
        slots.append(slot)
        tokens.append(Token(char, start, start + length))
    samples = np.concatenate(slots).astype(np.float32)
    clip = TimedClip(name, audio_sha256 or hexdigest(name), reciter, len(samples), reference,
                     tuple(tokens), {i: i for i in range(len(reference))})
    return clip, samples


def plant_pair(name: str = "a.wav", site: int = 6, **recitation_args) -> tuple[PlantPair, np.ndarray]:
    """The planned pair at C1 index ``site`` of a fixture recitation, and its audio."""
    clip, x = recitation(name, **recitation_args)
    (pair,) = [p for p in plan_plants(clip, OFFSETS) if p.reference_index == site]
    return pair, x


def plant_items(
    name: str = "a.wav", split: str = "train", reciter: int = RECITER,
    shard: int = TRAINED_SHARD, site: int = 6, sha: str | None = None,
) -> list[dict]:
    """The two manifest rows of one pair, built the way the generator builds them."""
    pair, x = plant_pair(name, site, reciter=reciter, audio_sha256=sha)
    source = StagedClip(name, shard, 1, reciter, "2:2", len(x), sha or hexdigest(name),
                        ("planted_edit.train",))
    items = []
    for role, rendered in render_plant_pair(pair, x).items():
        y = rendered.samples
        item_id = f"{pair.pair_id}:{role}"
        output = {"audio_filename": output_filename(item_id), "num_samples": len(y),
                  "audio_sha256": hashlib.sha256(y.tobytes()).hexdigest(),
                  "peak": float(np.max(np.abs(y)))}
        items.append(item_record(pair, role, source, rendered, output, split))
    return items


def tone_level(samples: np.ndarray, start: int, end: int, char: str) -> float:
    """The amplitude of ``char``'s tone in ``samples[start:end]``: about 0.3 inside a full
    burst of it, about 0 in silence or another pitch."""
    t = np.arange(end - start) / 16000.0
    return float(abs(np.dot(samples[start:end], np.exp(-2j * np.pi * pitch(char) * t)))
                 / (end - start) * 2)


def fixture_text(item) -> PanelText:
    """The page text of a fixture edit-check item: its one-word reference unvocalized, the
    carrier its letter. The fixture's reference is no phonetization of its ``2:2`` label, so
    the production provider (:func:`tadabur.edit_check.edit_text`) cannot place it; the page
    tests give each item this text instead."""
    reference, index = item.site.reference, item.site.reference_index
    return PanelText((without_tashkeel(reference),),
                     (0, len(without_tashkeel(reference[:index]))))
