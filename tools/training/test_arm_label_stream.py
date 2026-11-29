"""The arms' label stream (PRD #333 S4, issue #346), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* ``training.distill_labels.LabelJoin(manifest_path, terms)`` joins a ``tlog-labels/1`` set
  (:mod:`training.tlog_labels`) to training windows by row key. ``terms`` is an arm's
  ``tlog_labels.ARM_TERMS`` entry; an unknown term, a manifest of another format and a shard that
  no longer matches its digest are ``ValueError``. It reads a shard only when a window of it is
  asked for (``load_label_shard``), never the whole set.
* ``distill_mixed.MixedWindowDataset(..., labels=LabelJoin | None)``. Without ``labels`` the items
  are the 3-tuples they have always been. With it every item is
  ``(teacher, student, source, labels, mask)``: ``labels`` an int64 ``[125]`` and ``mask`` a bool
  ``[125]`` (``DEPLOYED_LOGIT_FRAMES``), cut from the clip's record by
  ``tlog_labels.window_labels`` at the window's start sample. Tadabur windows carry
  ``IGNORE_INDEX`` and an all-False mask. The stream itself (order, shuffle, composition) is the
  labelless stream's, item for item.
* A tlog row the schedule streams that has **no record** in the set raises ``ValueError`` (the
  join would lie); a row whose record is ``skipped`` yields an all-False mask and trains KL only.
* At a hop of 2.56 s (40,960 samples = 64 frames, a multiple of 40 ms) window frame ``k`` of the
  window starting at ``64 w`` is exactly clip frame ``64 w + k``: the hand-computed frames below
  pin the mapping.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tadabur.phoneme_vocab import PHONEME_PAD_ID, STUDENT_CHAR_TO_ID, SUKUN_ID  # noqa: E402
from training import distill_mixed as dm  # noqa: E402
from training import distill_stream as ds  # noqa: E402
from training import tlog_labels as tl  # noqa: E402
from training.distill_labels import LabelJoin  # noqa: E402
from training.distill_loss import IGNORE_INDEX  # noqa: E402
from training.distill_student import DEPLOYED_LOGIT_FRAMES  # noqa: E402
from training.tashkeel_eval import SHORT_VOWELS  # noqa: E402
from training.test_distill_mixed import (  # noqa: E402,F401
    CLEAN_A,
    CLEAN_B,
    SR,
    FakeTlog,
    _big_tlog,
    _clip_of,
    _tadabur,
    tadabur_shards,
)
from training.test_tlog_label_set import BASE, COMMIT, INPUTS, PARAMETERS  # noqa: E402

SMALL_MIX = dm.Mix(tlog=3, tadabur=1)
HOP_SECONDS = 2.56
HOP_SAMPLES = 40_960  # 64 frames of 640 samples
HARAKAT = sorted(STUDENT_CHAR_TO_ID[char] for char in SHORT_VOWELS)[:3]


def _small_tlog() -> FakeTlog:
    """Twelve clips, 48 windows: ``SMALL_MIX`` consumes every one of them."""
    return FakeTlog({("clean", CLEAN_A): 6, ("clean", CLEAN_B): 6})


def _frames(fake: FakeTlog) -> int:
    return tl.lattice_frames(int(fake.seconds * SR))


def _terms_of(row: int) -> dict:
    """Row ``r``'s runs, shifted ``r`` frames so rows differ: the row-0 runs are the hand ones."""
    return {
        "sukun": [[64 + row, 2, SUKUN_ID]],
        "sub": [[130 + row, 1, HARAKAT[row % 3]]],
        "blank": [[200 + row, 2, PHONEME_PAD_ID]],
    }


def _record(fake: FakeTlog, row: dict, *, skipped: bool = False) -> dict:
    key = {"split": row["split"], "shard_file": row["shard_file"], "row": row["row"]}
    samples, frames = int(fake.seconds * SR), _frames(fake)
    if skipped:
        return tl.skipped_record(key, "cd" * 32, frames=frames, samples=samples,
                                 reason="not_identified")
    body = {"status": "labelled", "skip_reason": None, "frames": frames, "words": [],
            "terms": _terms_of(row["row"])}
    return tl.make_record(key, "ab" * 32, body, reference="", offsets=[], pauses=[], span=None,
                          samples=samples)


def _write_set(tmp_path, fake: FakeTlog, *, drop=(), skip=()):
    """A real label set over the fake tlog's rows, minus ``drop`` and skipping ``skip``."""
    shards: dict[str, list] = {}
    for row in sorted(fake.rows, key=lambda r: (r["split"], r["shard_file"], r["row"])):
        key = (row["split"], row["shard_file"], row["row"])
        if key in drop:
            continue
        path = tl.label_shard_path(row["split"], row["shard_file"])
        shards.setdefault(path, []).append(_record(fake, row, skipped=key in skip))
    return tl.write_label_set(
        tmp_path / "labels", shards, parents=[BASE],
        parameters={**PARAMETERS, "flip_recipe": "none"}, inputs=INPUTS, code_commit=COMMIT)


def _dataset(tmp_path, fake, manifest, arm, **overrides) -> dm.MixedWindowDataset:
    arguments = dict(
        mix=dm.Mix(24, 8), schedule=fake.schedule, cache_dir=tmp_path / "cache",
        run_log=tmp_path / "consumed.jsonl.gz", rows=fake.rows, stream=fake.stream,
        load_audio=fake.load_audio,
        labels=None if arm is None else LabelJoin(manifest, tl.ARM_TERMS[arm]))
    arguments.update(overrides)
    return dm.MixedWindowDataset(_tadabur(hop_seconds=HOP_SECONDS), **arguments)


def _start_of(window, fake: FakeTlog) -> int:
    """The sample a fake tlog window starts at: its first value is the clip's base plus the
    fraction of the clip elapsed, and starts are multiples of the hop."""
    split, shard, row = _clip_of(window, fake)
    base = fake.base[f"{split}:{shard}:{row}"]
    elapsed = (float(window[0]) - base) * 2 * int(fake.seconds * SR)
    return round(elapsed / HOP_SAMPLES) * HOP_SAMPLES


def _expected(row: int, start: int, terms) -> tuple[np.ndarray, np.ndarray]:
    """The window's labels by the definition: clip frame ``start / 640 + k`` for frame ``k``."""
    labels = np.full(DEPLOYED_LOGIT_FRAMES, IGNORE_INDEX, dtype=np.int64)
    mask = np.zeros(DEPLOYED_LOGIT_FRAMES, dtype=bool)
    for term, runs in _terms_of(row).items():
        if term not in terms:
            continue
        for first, length, class_id in runs:
            for clip_frame in range(first, first + length):
                k = clip_frame - start // 640
                if 0 <= k < DEPLOYED_LOGIT_FRAMES:
                    labels[k], mask[k] = class_id, True
    return labels, mask


# --- the join through the mixed stream ----------------------------------------------------------


@pytest.mark.parametrize("arm", ["labels", "labels_sukun"])
def test_every_tlog_window_carries_the_labels_of_its_clip_at_the_exact_frames(
        tmp_path, tadabur_shards, arm):
    fake = _big_tlog()
    items = list(_dataset(tmp_path, fake, _write_set(tmp_path, fake), arm))

    tlog_items = [item for item in items if int(item[2]) == dm.SOURCE_TLOG]
    assert len(tlog_items) >= 100
    seen_labelled = 0
    for teacher, student, source, labels, mask in tlog_items:
        _, _, row = _clip_of(teacher, fake)
        want_labels, want_mask = _expected(row, _start_of(teacher, fake), tl.ARM_TERMS[arm])
        assert labels.dtype == torch.int64 and mask.dtype == torch.bool
        assert tuple(labels.shape) == tuple(mask.shape) == (DEPLOYED_LOGIT_FRAMES,)
        np.testing.assert_array_equal(labels.numpy(), want_labels)
        np.testing.assert_array_equal(mask.numpy(), want_mask)
        seen_labelled += int(mask.any())
    assert seen_labelled > 40  # the comparison is not vacuous


@pytest.mark.parametrize("arm,frames", [
    ("labels", {0: [], 40_960: [66], 81_920: [2], 122_880: []}),
    ("labels_sukun", {0: [64, 65], 40_960: [0, 1, 66], 81_920: [2, 72, 73], 122_880: [8, 9]}),
])
def test_the_64_frame_hop_maps_clip_frames_onto_window_frames_exactly(
        tmp_path, tadabur_shards, arm, frames):
    """Row 0's runs: sukun at clip frames 64-65, ``sub`` at 130, blank at 200-201; a window at
    sample ``40960 w`` starts at clip frame ``64 w``, so frame ``k`` is clip frame ``64 w + k``."""
    fake = _small_tlog()
    items = list(_dataset(tmp_path, fake, _write_set(tmp_path, fake), arm, mix=SMALL_MIX))

    found = {}
    for teacher, _, source, _, mask in items:
        if int(source) == dm.SOURCE_TLOG and _clip_of(teacher, fake) == ("clean", CLEAN_A, 0):
            found[_start_of(teacher, fake)] = np.flatnonzero(mask.numpy()).tolist()
    assert found == frames


def test_tadabur_windows_carry_no_labels(tmp_path, tadabur_shards):
    fake = _big_tlog()
    items = list(_dataset(tmp_path, fake, _write_set(tmp_path, fake), "labels_sukun"))

    tadabur = [item for item in items if int(item[2]) == dm.SOURCE_TADABUR]
    assert len(tadabur) >= 30
    for *_, labels, mask in tadabur:
        assert not mask.any()
        assert (labels == IGNORE_INDEX).all()


def test_labels_do_not_change_the_stream(tmp_path, tadabur_shards):
    fake = _big_tlog()
    labelled = list(_dataset(tmp_path / "a", fake, _write_set(tmp_path, fake), "labels_sukun"))
    plain = list(_dataset(tmp_path / "b", fake, None, None))

    assert len(labelled) == len(plain)
    for with_labels, without in zip(labelled, plain):
        assert len(without) == 3 and len(with_labels) == 5
        assert torch.equal(with_labels[0], without[0]) and torch.equal(with_labels[1], without[1])
        assert int(with_labels[2]) == int(without[2])


def test_the_mixing_ratio_is_the_datasets_parameter(tmp_path, tadabur_shards):
    fake = _big_tlog()
    mix = SMALL_MIX
    items = list(_dataset(tmp_path, fake, _write_set(tmp_path, fake), "labels", mix=mix))

    assert len(items) >= 4 * 10
    for first in range(0, len(items) - mix.size + 1, mix.size):
        batch = items[first:first + mix.size]
        dm.check_batch_composition(torch.tensor([int(item[2]) for item in batch]), mix)
        assert [bool(item[4].any()) for item in batch if int(item[2]) == dm.SOURCE_TADABUR] == [False]


# --- the row-key join's guards ------------------------------------------------------------------


def test_a_scheduled_tlog_row_with_no_label_record_is_refused(tmp_path, tadabur_shards):
    fake = _small_tlog()
    manifest = _write_set(tmp_path, fake, drop={("clean", CLEAN_B, 2)})

    with pytest.raises(ValueError):
        list(_dataset(tmp_path, fake, manifest, "labels_sukun", mix=SMALL_MIX))


def test_a_skipped_record_trains_kl_only(tmp_path, tadabur_shards):
    fake = _small_tlog()
    skipped = ("clean", CLEAN_B, 2)
    items = list(_dataset(tmp_path, fake, _write_set(tmp_path, fake, skip={skipped}),
                          "labels_sukun", mix=SMALL_MIX))

    by_clip = {}
    for teacher, _, source, labels, mask in items:
        if int(source) == dm.SOURCE_TLOG:
            by_clip.setdefault(_clip_of(teacher, fake), []).append((labels, mask))
    assert len(by_clip[skipped]) >= 1
    assert all(not mask.any() and (labels == IGNORE_INDEX).all()
               for labels, mask in by_clip[skipped])
    assert any(mask.any() for labels, mask in by_clip[("clean", CLEAN_B, 3)])


def test_a_label_shard_that_no_longer_matches_its_digest_is_refused(tmp_path, tadabur_shards):
    fake = _small_tlog()
    manifest = _write_set(tmp_path, fake)
    shard = manifest.parent / tl.label_shard_path("clean", CLEAN_A)
    shard.write_bytes(shard.read_bytes() + b"\n")

    with pytest.raises(ValueError):
        list(_dataset(tmp_path, fake, manifest, "labels", mix=SMALL_MIX))


def test_a_term_that_is_not_a_label_term_is_refused(tmp_path):
    manifest = _write_set(tmp_path, FakeTlog({("clean", CLEAN_A): 2}))

    with pytest.raises(ValueError):
        LabelJoin(manifest, ("omit",))


def test_a_manifest_of_another_format_is_refused(tmp_path):
    manifest = _write_set(tmp_path, FakeTlog({("clean", CLEAN_A): 2}))
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["format"] = "tlog-labels/2"
    manifest.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        LabelJoin(manifest, tl.ARM_TERMS["labels"])
