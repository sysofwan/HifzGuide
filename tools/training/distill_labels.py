"""Join a ``tlog-labels/1`` set to the mixed stream's tlog windows (#346, PRD #333 S4).

The arms train a frame cross-entropy on the labeller's labels (:func:`training.distill_loss.
sukun_frame_ce`), and those labels live in a label set (:mod:`training.tlog_labels`) keyed by
the row that produced them -- ``(split, shard_file, row)``. The mixed stream
(:class:`training.distill_mixed.MixedWindowDataset`) already walks exactly those rows, so the
join is a lookup by that key at the window's start sample.

**A shard is read once, on first use**, and kept for the run: the schedule replays a shard's
rows together, so one read per shard is the whole cost, and no caller ever holds the set in
memory. ``load_label_shard`` verifies the shard against the manifest's digest, so a label file
that changed after the set was published refuses the run rather than training on it.

**A scheduled row with no record raises.** The schedule and the label set must name the same
row set -- ``tlog.training.v2`` for both -- and a row the labeller never saw means the two were
built from different rows, which a silent all-False mask would hide while training the KL only.
A record whose ``status`` is ``skipped`` is different: the labeller saw the row and declined it,
so its terms are empty and the window trains the KL alone.

Tadabur windows carry no labels at all; :meth:`LabelJoin.none` is the pair they get.
"""

from __future__ import annotations

from pathlib import Path

import torch

from training import tlog_labels as tl
from training.distill_student import DEPLOYED_LOGIT_FRAMES


class LabelJoin:
    """Window labels from a label set, by the training window's row key.

    ``terms`` is an arm's :data:`training.tlog_labels.ARM_TERMS` entry: only the terms it names
    are cut into the labels, so the ``labels`` arm reads ``sub`` frames and the ``labels_sukun``
    arm all three. An unknown term, a manifest of another format and a shard that no longer
    matches its digest are ``ValueError``.
    """

    def __init__(self, manifest_path: Path, terms) -> None:
        unknown = [term for term in terms if term not in tl.TERMS]
        if unknown:
            raise ValueError(f"{unknown} are not label terms; the terms are {list(tl.TERMS)}")
        self.manifest_path = Path(manifest_path)
        self.terms = tuple(terms)
        # The format and term channels are checked once, here, before any audio is decoded.
        tl.read_label_manifest(self.manifest_path)
        self._shards: dict[tuple[str, str], dict[int, dict]] = {}

    def _records(self, split: str, shard_file: str) -> dict[int, dict]:
        key = (split, shard_file)
        records = self._shards.get(key)
        if records is None:
            records = self._shards[key] = tl.load_label_shard(
                self.manifest_path, split, shard_file
            )
        return records

    def window(
        self, key: tuple[str, str, int], start_sample: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One tlog window's ``(labels int64[125], mask bool[125])``, cut at its start.

        ``key`` is the reader's ``(split, shard_file, row)`` and ``start_sample`` the window's
        start in the clip. At a hop that is a whole number of frames the window's frame ``k``
        is clip frame ``start_sample / 640 + k``, which is what ``window_labels`` reads.
        """
        split, shard_file, row = key
        records = self._records(split, shard_file)
        record = records.get(row)
        if record is None:
            raise ValueError(
                f"the schedule streams tlog row {split}:{shard_file}:{row}, which "
                f"{self.manifest_path} has no label record for: the label set and the "
                "schedule name different row sets"
            )
        labels, mask = tl.window_labels(
            record, start_sample, DEPLOYED_LOGIT_FRAMES, self.terms
        )
        return torch.from_numpy(labels), torch.from_numpy(mask)

    @staticmethod
    def none() -> tuple[torch.Tensor, torch.Tensor]:
        """The unlabelled pair: ``IGNORE_INDEX`` under an all-False mask."""
        return (
            torch.full((DEPLOYED_LOGIT_FRAMES,), tl.IGNORE_INDEX, dtype=torch.int64),
            torch.zeros(DEPLOYED_LOGIT_FRAMES, dtype=torch.bool),
        )
