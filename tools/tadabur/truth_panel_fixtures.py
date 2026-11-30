"""A synthetic look slice for the truth-panel tests (#339): shaped like #337's ``look.jsonl``, never real.

Forty clips in twenty leakage groups (clips ``2k`` and ``2k + 1`` share group ``g<k>``). Every clip
recites the same two-word reference, :data:`REFERENCE`, which holds on each clip:

* one mid-word sukun site (the ``ك`` of ``يَكذِب``), reference index 5;
* two mid-word haraka sites (the fatha on ``ي``, index 3, and the kasra on ``ذ``, index 6);
* one word with no mid-word site (``وَ``), the word item, word index 0;
* a waqf-final sukun (the ``ب``, index 8), which is no item.

So a clip yields four items and the frame :data:`CLIPS` * 4. A clip whose index is a multiple of
three has a teacher decode that differs from the reference (the "flagged" ones); the others match it.
Every flagged decode carries :data:`TEACHER_SENTINEL`, which must never reach the page.
"""

from __future__ import annotations

import bisect
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from tadabur.tlog_tranches import MANIFEST_FIELDS
from tadabur.truth_panel_worklist import PanelText, without_tashkeel

CLIPS = 40
#: The synthetic amendment SHA-256 a synthetic ``meta.json`` records: bound to no committed document.
SYNTHETIC_AMENDMENT_SHA256 = "a" * 64
REFERENCE = "وَ يَكذِب"
OFFSETS = [0, 3, 9]
TANWEEN = [False, False]
TEACHER_SENTINEL = "TEACHERSECRET"
CONFIRM_SENTINEL = "SEALEDCONFIRM"
SHARD = "clean-00000-of-00411"


def reference_of(row) -> tuple[str, list[int], list[bool]]:
    """What the draw's reference provider returns for every synthetic row."""
    return REFERENCE, list(OFFSETS), list(TANWEEN)


def panel_text(row):
    """The page's words for a synthetic row: its reference words, marks stripped, and where
    the questioned place sits in them.

    The fixture's reference is not a phonetization of its ``1:1`` label, so the production
    provider (:func:`tadabur.truth_panel_worklist.panel_text`) cannot locate it in the ayah;
    the page tests give each row its own text instead."""
    offsets = row.word_offsets
    words = tuple(without_tashkeel(row.site.reference[first:last].strip())
                  for first, last in zip(offsets, offsets[1:]))
    if row.word_index is not None:
        return PanelText(words, None)
    index = row.site.reference_index
    word = bisect.bisect_right(offsets, index) - 1
    carrier = len(without_tashkeel(row.site.reference[offsets[word]:index]))
    return PanelText(words, (word, carrier))


def key(row) -> tuple[str, str, int]:
    return row["split"], row["shard_file"], row["row"]


def clip_bytes(n: int) -> bytes:
    buffer = io.BytesIO()
    samples = np.linspace(-0.5, 0.5, 1600 + 16 * n, dtype=np.float32)
    sf.write(buffer, samples, 16000, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def is_flagged_clip(n: int) -> bool:
    return n % 3 == 0


def look_rows() -> list[dict]:
    """The synthetic ``look.jsonl`` rows: :data:`tadabur.tlog_tranches.MANIFEST_FIELDS` plus ``u``."""
    rows = []
    for n in range(CLIPS):
        derived = {
            "split": "clean", "shard_file": SHARD, "row": n,
            "audio_path": f"{1 + n % 5}_1_{n:09d}.flac",
            "audio_sha256": hashlib.sha256(clip_bytes(n)).hexdigest(),
            "group_key": f"g{n // 2}", "filename_label": f"{1 + n % 5}:1",
            "assigned_label": f"{1 + n % 5}:1", "label_source": "both", "straddles": False,
            "decode_mode": "whole_clip", "id_floor_ok": True, "stratum": "gating"}
        rows.append({**{field: derived[field] for field in MANIFEST_FIELDS}, "u": n * 7})
    return rows


def decodes() -> dict[tuple[str, str, int], str]:
    """The teacher's decode per row: the reference where it passed, a differing text where it did not."""
    return {key(row): (REFERENCE if not is_flagged_clip(row["row"])
                       else f"{TEACHER_SENTINEL}{REFERENCE}") for row in look_rows()}


def is_flagged(item) -> bool:
    """The synthetic flag rule: the teacher's decode of the item's clip differs from its reference."""
    return item["teacher"] != item["reference"]


def write_fresh_dir(fresh_dir: Path, *, amendment_sha256: str = SYNTHETIC_AMENDMENT_SHA256) -> Path:
    """A ``tlog/fresh``-shaped directory: ``look.jsonl``, ``meta.json`` and, sealed, the confirm manifests."""
    fresh_dir.mkdir(parents=True)
    (fresh_dir / "look.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in look_rows()),
        encoding="utf-8")
    (fresh_dir / "meta.json").write_text(json.dumps(
        {"salt": "test-salt-not-a-real-salt", "bounds": ["1/5", "1/2", "4/5"],
         "amendment_sha256": amendment_sha256}), encoding="utf-8")
    for name in ("confirm.1.jsonl", "confirm.2.jsonl"):
        (fresh_dir / name).write_text(CONFIRM_SENTINEL + "\n", encoding="utf-8")
    return fresh_dir


def write_clip_cache(cache: Path) -> Path:
    """The look clip cache: each clip's source bytes as ``<audio_sha256>.audio``."""
    cache.mkdir(parents=True)
    for n, row in enumerate(look_rows()):
        (cache / f"{row['audio_sha256']}.audio").write_bytes(clip_bytes(n))
    return cache


# --- a real #337-shaped carve on the synthetic pool (phase 1's positive gate case) -------------

#: The carve's salt and bounds for the synthetic pool: a real carve's shape, not a test marker.
CARVE_SALT = "panel-carve-2026-12"
CARVE_BOUNDS = ("1/5", "1/2", "4/5")


def is_flagged_site(item) -> bool:
    """A per-item rule: the site on the sukun carrier, wherever its clip's decode stands."""
    return item["kind"] == "site" and item["reference_index"] == 5


def write_carved_fresh_dir(fresh_dir: Path, *, amendment_sha256: str,
                           salt: str = CARVE_SALT) -> Path:
    """A fresh slice produced by :func:`tadabur.tlog_fresh.carve` on the synthetic pool.

    The groups are drawn by the carve's own ``u'`` rule under ``salt`` and :data:`CARVE_BOUNDS`,
    so every look row's ``u`` is its real draw and lies in the look interval; the provenance is
    the carve's record for this look file. A ``salt`` that names itself a test yields a slice
    that is only ever a synthetic draw, however consistently it is recorded.
    """
    from fractions import Fraction

    from tadabur import tlog_fresh, tlog_ident
    from tadabur.tlog_index import sha256_file
    from training import lineage

    bounds = [Fraction(bound) for bound in CARVE_BOUNDS]
    pool = []
    for row in look_rows():
        pool.append({**row, "role": "train", "usable": True, "duration_s": 1.0})
    carved = tlog_fresh.carve(pool, [], salt=salt, bounds=bounds)
    look_groups = {row["group_key"] for row in carved[tlog_fresh.FRESH_ROLES[0]]}
    draws = {row["group_key"]: row["u"] for row in carved[tlog_fresh.FRESH_ROLES[0]]}
    rows = [dict(row, u=draws[row["group_key"]]) for row in look_rows()
            if row["group_key"] in look_groups]
    if not rows:
        raise ValueError(f"{salt} puts no synthetic group in the look slice")
    fresh_dir.mkdir(parents=True)
    (fresh_dir / "look.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8")
    carve = {"salt": salt, "bounds": list(CARVE_BOUNDS),
             "amendment_sha256": amendment_sha256,
             "training_v2": {"count": len(pool) - sum(len(found) for found in carved.values()),
                             "rows_sha256": "0" * 64}}
    (fresh_dir / "meta.json").write_text(json.dumps(carve), encoding="utf-8")
    (fresh_dir / lineage.FILENAME).write_text(json.dumps({
        "kind": "label", "source": "tlog",
        "parents": [lineage.base_parent(tlog_ident.BASE_REVISION)],
        "data_slices": [carve],
        "label_files": [{"path": str((fresh_dir / "look.jsonl").resolve()),
                         "sha256": sha256_file(fresh_dir / "look.jsonl")}],
    }, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return fresh_dir
