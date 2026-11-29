"""The arms' loss side (PRD #333 S4, issue #346), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* ``distill_loss.sukun_frame_ce`` takes **43- or 44-way** logits: the labels arm trains a 43-class
  student on the ``sub`` frames (ids below 43), the labels + sukun arm a 44-class one. Any other
  width is refused, and a label under the mask that the head cannot emit (class 43 on a 43-way
  head) is a ``ValueError``, not a device-side index error. The 44-way behaviour (#344) is unchanged.
* A 43-way student with ``sukun_ce_weight`` takes the plain KL plus that CE.
* On a 44-way student the diagnostics and the optional terms read the **folded** posterior, the
  teacher's own space (sukun's mass joined to blank): ``breakout_stats``, ``hard_label_ce`` and
  ``ctc_anchor_loss`` of the 44-way logits equal the same function of the folded log-probabilities
  taken as 43-way logits (a log-probability vector is its own log-softmax). The 43-way outputs do
  not change.
* ``distill_mixed.per_source_stats`` accepts a 44-way student: its per-source KL is the folded KL.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from tadabur.phoneme_vocab import (  # noqa: E402
    NUM_PHONEME_CLASSES,
    NUM_STUDENT_CLASSES,
    PHONEME_PAD_ID,
    SUKUN_ID,
)
from training import distill_loss as dl  # noqa: E402
from training import distill_mixed as dm  # noqa: E402

BATCH, FRAMES = 2, 16


def _random(classes: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(BATCH, FRAMES, classes, generator=generator)


def _sukun_heavy_student(seed: int = 0) -> torch.Tensor:
    """A 44-way student whose sukun class holds real mass, so folding and not folding differ."""
    student = _random(NUM_STUDENT_CLASSES, seed)
    student[..., SUKUN_ID] += 3.0
    return student


def _teacher() -> torch.Tensor:
    """A confident teacher alternating blank and a letter: every CTC target is satisfiable."""
    ids = torch.tensor([PHONEME_PAD_ID if frame % 2 == 0 else 3 + frame % 5
                        for frame in range(FRAMES)])
    return F.one_hot(ids, NUM_PHONEME_CLASSES).float().expand(BATCH, FRAMES, -1) * 6.0


def _folded(student: torch.Tensor) -> torch.Tensor:
    """The student's folded log-probabilities, which are also logits of the same distribution."""
    return dl.fold_to_teacher_log_probs(student)


def _sub_labels(seed: int = 7) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(1, NUM_PHONEME_CLASSES, (BATCH, FRAMES), generator=generator)


def _mask(*labelled: tuple[int, int]) -> torch.Tensor:
    mask = torch.zeros(BATCH, FRAMES, dtype=torch.bool)
    for batch, frame in labelled:
        mask[batch, frame] = True
    return mask


# --- the frame CE on a 43-way student -----------------------------------------------------------


def test_the_frame_ce_of_a_43_way_student_is_the_mean_cross_entropy_on_the_labelled_frames():
    student, labels = _random(NUM_PHONEME_CLASSES, seed=1), _sub_labels()
    mask = _mask((0, 2), (0, 3), (1, 9))

    loss = dl.sukun_frame_ce(student, labels, mask)

    expected = F.cross_entropy(student[mask], labels[mask])
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)


def test_the_frame_ce_reads_no_frame_under_a_false_mask_bit_on_a_43_way_student():
    student, labels = _random(NUM_PHONEME_CLASSES, seed=2).requires_grad_(True), _sub_labels()
    mask = _mask((0, 4))
    labels[~mask] = dl.IGNORE_INDEX

    dl.sukun_frame_ce(student, labels, mask).backward()

    assert student.grad[mask].abs().sum() > 0
    assert student.grad[~mask].abs().sum() == 0


def test_an_all_masked_43_way_batch_is_a_finite_zero_that_still_backpropagates():
    student = _random(NUM_PHONEME_CLASSES, seed=3).requires_grad_(True)

    loss = dl.sukun_frame_ce(student, _sub_labels(), _mask())
    loss.backward()

    assert loss.item() == 0.0 and torch.isfinite(student.grad).all()


def test_sukun_is_not_a_class_of_a_43_way_head():
    labels, mask = _sub_labels(), _mask((0, 1))
    labels[0, 1] = SUKUN_ID

    with pytest.raises(ValueError, match="class ids"):
        dl.sukun_frame_ce(_random(NUM_PHONEME_CLASSES, seed=4), labels, mask)


def test_a_head_that_is_neither_43_nor_44_way_is_refused_by_the_frame_ce():
    with pytest.raises(ValueError):
        dl.sukun_frame_ce(_random(NUM_STUDENT_CLASSES + 1, seed=5), _sub_labels(), _mask((0, 0)))


def test_a_44_way_student_keeps_its_frame_ce():
    student, labels = _random(NUM_STUDENT_CLASSES, seed=6), _sub_labels()
    labels[0, 1] = SUKUN_ID
    mask = _mask((0, 1), (1, 2))

    loss = dl.sukun_frame_ce(student, labels, mask)

    assert loss.item() == pytest.approx(F.cross_entropy(student[mask], labels[mask]).item(),
                                        rel=1e-6)


def test_a_43_way_student_with_a_ce_weight_takes_the_plain_kl_plus_the_ce():
    student, teacher = _random(NUM_PHONEME_CLASSES, seed=8), _teacher()
    labels, mask = _sub_labels(), _mask((0, 1), (1, 5))
    projector = dl.FeatureProjector(4, 4, num_taps=len(dl.DEFAULT_TAP_LAYERS))

    output = dl.distillation_loss(
        student, teacher, (), (), projector, dl.DistillLossConfig(sukun_ce_weight=0.25),
        labels=labels, label_mask=mask)

    kl = dl.weighted_kl(student, teacher, dl.frame_weights(teacher))
    ce = dl.sukun_frame_ce(student, labels, mask)
    assert output.total.item() == pytest.approx((kl + 0.25 * ce).item(), rel=1e-5)
    assert output.as_dict()["sukun_ce_loss"] == pytest.approx(round(ce.item(), 5))


# --- the folded argmax on a 44-way student ------------------------------------------------------


def test_breakout_stats_of_a_44_way_student_are_those_of_its_folded_posterior():
    student, teacher = _sukun_heavy_student(seed=10), _teacher()

    got = dl.breakout_stats(student, teacher)

    assert got == dl.breakout_stats(_folded(student), teacher)
    assert got != dl.breakout_stats(student[..., :NUM_PHONEME_CLASSES], teacher)  # not a slice


def test_breakout_blank_probability_counts_sukun_as_blank():
    student, teacher = _sukun_heavy_student(seed=11), _teacher()
    nonblank = teacher.argmax(dim=-1) != PHONEME_PAD_ID

    got = dl.breakout_stats(student, teacher).blank_prob

    expected = _folded(student).exp()[..., PHONEME_PAD_ID][nonblank].mean().item()
    assert got == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("weighted", [False, True])
def test_hard_label_ce_of_a_44_way_student_is_taken_on_the_folded_posterior(weighted):
    student, teacher = _sukun_heavy_student(seed=12), _teacher()
    weights = dl.frame_weights(teacher) if weighted else None

    got = dl.hard_label_ce(student, teacher, weights)

    assert got.item() == pytest.approx(
        dl.hard_label_ce(_folded(student), teacher, weights).item(), rel=1e-5)
    unfolded = F.cross_entropy(student.flatten(0, 1), teacher.argmax(dim=-1).flatten())
    assert abs(got.item() - unfolded.item()) > 1e-3  # a raw 44-way CE would push sukun down


def test_hard_label_ce_still_refuses_a_teacher_of_another_frame_grid():
    with pytest.raises(ValueError):
        dl.hard_label_ce(_sukun_heavy_student(), _teacher()[:, :-1])


def test_hard_label_ce_leaves_the_blank_sukun_split_to_the_frame_ce():
    """The folded CE moves blank and sukun together, in proportion to their own mass."""
    student = _sukun_heavy_student(seed=13).requires_grad_(True)

    dl.hard_label_ce(student, _teacher()).backward()

    grad = student.grad
    blank_frames = _teacher().argmax(dim=-1) == PHONEME_PAD_ID
    ratio = grad[..., SUKUN_ID][blank_frames] / grad[..., PHONEME_PAD_ID][blank_frames]
    probs = F.softmax(student.detach(), dim=-1)
    expected = (probs[..., SUKUN_ID] / probs[..., PHONEME_PAD_ID])[blank_frames]
    assert torch.allclose(ratio, expected, rtol=1e-3)


def test_ctc_anchor_loss_of_a_44_way_student_is_taken_on_the_folded_posterior():
    student, teacher = _sukun_heavy_student(seed=14), _teacher()

    got = dl.ctc_anchor_loss(student, teacher)

    expected = dl.ctc_anchor_loss(_folded(student), teacher)
    assert got.item() > 0
    assert got.item() == pytest.approx(expected.item(), rel=1e-5)


def test_the_optional_terms_of_a_44_way_student_add_to_the_folded_kl():
    student, teacher = _sukun_heavy_student(seed=15), _teacher()
    projector = dl.FeatureProjector(4, 4, num_taps=len(dl.DEFAULT_TAP_LAYERS))
    config = dl.DistillLossConfig(hard_weight=0.5, ctc_weight=0.1)

    output = dl.distillation_loss(student, teacher, (), (), projector, config)

    weights = dl.frame_weights(teacher)
    expected = (dl.folded_weighted_kl(student, teacher, weights)
                + 0.5 * dl.hard_label_ce(_folded(student), teacher, weights)
                + 0.1 * dl.ctc_anchor_loss(_folded(student), teacher))
    assert output.total.item() == pytest.approx(expected.item(), rel=1e-5)


def test_the_43_way_diagnostics_are_unchanged():
    student, teacher = _random(NUM_PHONEME_CLASSES, seed=16), _teacher()
    probs = F.softmax(student, dim=-1)
    nonblank = teacher.argmax(dim=-1) != PHONEME_PAD_ID

    assert dl.breakout_stats(student, teacher).blank_prob == pytest.approx(
        probs[..., PHONEME_PAD_ID][nonblank].mean().item(), rel=1e-5)
    assert dl.hard_label_ce(student, teacher).item() == pytest.approx(
        F.cross_entropy(student.flatten(0, 1), teacher.argmax(dim=-1).flatten()).item(), rel=1e-6)


# --- the per-source log line --------------------------------------------------------------------


def test_per_source_stats_accept_a_44_way_student_and_report_the_folded_kl():
    student, teacher = _sukun_heavy_student(seed=17), _teacher()
    sources = torch.tensor([dm.SOURCE_TLOG, dm.SOURCE_TADABUR])
    config = dl.DistillLossConfig()

    stats = dm.per_source_stats(student, teacher, sources, config)

    for index, name in dm.SOURCE_NAMES.items():
        row = sources == index
        expected = dl.folded_weighted_kl(
            student[row], teacher[row],
            dl.frame_weights(teacher[row], nonblank_weight=config.nonblank_weight,
                             confirm_timesteps=config.confirm_timesteps,
                             confirm_weight=config.confirm_weight),
            temperature=config.temperature)
        assert stats[f"kl_{name}"] == pytest.approx(expected.item(), rel=1e-5)
        assert 0.0 <= stats[f"student_blank_ratio_{name}"] <= 1.0
