"""Tests for the student's 44-way distillation loss (PRD #333, issue #344).

The student has 44 classes (class 43 = sukun) and the base teacher 43. The loss therefore

- folds the student's posterior into the teacher's space (sukun's mass joins blank) and takes
  the KL there, so the teacher -- which has no sukun -- is indifferent to how the student
  splits "blank or sukun" between its two classes; and
- adds a frame cross-entropy over all 44 classes against the labeller's frame labels, on the
  labelled frames only.

Fixture label format: per window, ``labels`` is an int64 ``[B, T]`` of class ids 0-43 and
``label_mask`` a bool ``[B, T]``, True where the frame is labelled --
``training.tlog_labels.window_labels`` cuts exactly this pair from a ``tlog-labels/1`` record.
``labels`` at unlabelled frames is ignored whatever it holds (``dl.IGNORE_INDEX``, the
conventional ``-100``, is what a labeller writes there).

Everything is synthetic logits; the vocabulary sizes come from ``tadabur.phoneme_vocab``.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from tadabur.phoneme_vocab import (
    NUM_PHONEME_CLASSES,
    NUM_STUDENT_CLASSES,
    PHONEME_PAD_ID,
    SUKUN_ID,
    fold_to_teacher,
)
from training import distill_loss as dl

BATCH, FRAMES = 2, 16


def _logits(classes, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(BATCH, FRAMES, classes, generator=generator)


def _student(seed=0):
    return _logits(NUM_STUDENT_CLASSES, seed)


def _teacher(seed=100):
    return _logits(NUM_PHONEME_CLASSES, seed)


def _with_blank_sukun_split(logits, blank_share, temperature):
    """``logits`` with blank/sukun re-split so their combined posterior mass is unchanged.

    The mass is ``exp(z_blank / T) + exp(z_sukun / T)``; ``blank_share`` of it goes to blank.
    """
    mass = (
        torch.exp(logits[..., PHONEME_PAD_ID] / temperature)
        + torch.exp(logits[..., SUKUN_ID] / temperature)
    )
    split = logits.clone()
    split[..., PHONEME_PAD_ID] = temperature * torch.log(blank_share * mass)
    split[..., SUKUN_ID] = temperature * torch.log((1.0 - blank_share) * mass)
    return split


def _grad_of_folded_kl(student_logits, teacher_logits, temperature, weights=None):
    student_logits = student_logits.clone().requires_grad_(True)
    loss = dl.folded_weighted_kl(
        student_logits, teacher_logits, weights, temperature=temperature
    )
    loss.backward()
    return loss.detach(), student_logits.grad


# --- The torch fold ---------------------------------------------------------------------


def test_the_torch_fold_matches_the_numpy_fold_the_decode_uses():
    """One fold, two implementations: they must not drift (the numpy one is #336's)."""
    logits = _student(seed=1)

    folded = dl.fold_to_teacher_log_probs(logits, temperature=1.0)

    assert folded.shape == (BATCH, FRAMES, NUM_PHONEME_CLASSES)
    for row in range(BATCH):
        expected = fold_to_teacher(logits[row].numpy())
        np.testing.assert_allclose(folded[row].numpy(), expected, atol=1e-5)


def test_the_fold_at_a_temperature_is_the_fold_of_the_scaled_logits():
    logits = _student(seed=2)

    folded = dl.fold_to_teacher_log_probs(logits, temperature=2.0)

    expected = dl.fold_to_teacher_log_probs(logits / 2.0, temperature=1.0)
    assert torch.allclose(folded, expected, atol=1e-6)


def test_the_fold_is_a_distribution_over_the_teacher_classes():
    folded = dl.fold_to_teacher_log_probs(_student(seed=3), temperature=2.0)

    assert torch.allclose(folded.exp().sum(dim=-1), torch.ones(BATCH, FRAMES))


def test_the_fold_rejects_anything_but_44_student_classes():
    with pytest.raises(ValueError):
        dl.fold_to_teacher_log_probs(_teacher(), temperature=1.0)


# --- Folded KL: the teacher cannot tell sukun from blank --------------------------------


def test_folded_kl_is_zero_when_the_folded_student_matches_the_teacher():
    student = _student(seed=4)
    # Logits whose T=2 softmax is exactly the student's folded posterior.
    teacher = dl.fold_to_teacher_log_probs(student, temperature=2.0) * 2.0

    loss = dl.folded_weighted_kl(student, teacher, temperature=2.0)

    assert loss.item() == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("blank_share", [0.01, 0.5, 0.99])
def test_folded_kl_does_not_see_how_blank_and_sukun_split_their_mass(blank_share):
    student, teacher = _student(seed=5), _teacher()
    temperature = dl.DEFAULT_TEMPERATURE
    reference, _ = _grad_of_folded_kl(student, teacher, temperature)

    split, _ = _grad_of_folded_kl(
        _with_blank_sukun_split(student, blank_share, temperature), teacher, temperature
    )

    assert split.item() == pytest.approx(reference.item(), rel=1e-4)


def test_folded_kl_gradient_on_the_letters_is_indifferent_to_the_split():
    student, teacher = _student(seed=6), _teacher()
    temperature = dl.DEFAULT_TEMPERATURE
    _, grad_even = _grad_of_folded_kl(
        _with_blank_sukun_split(student, 0.5, temperature), teacher, temperature
    )
    _, grad_skewed = _grad_of_folded_kl(
        _with_blank_sukun_split(student, 0.95, temperature), teacher, temperature
    )

    letters = slice(1, NUM_PHONEME_CLASSES)
    assert torch.allclose(grad_even[..., letters], grad_skewed[..., letters], atol=1e-6)


@pytest.mark.parametrize("blank_share", [0.05, 0.5, 0.95])
def test_folded_kl_gradient_never_pushes_along_the_blank_sukun_split(blank_share):
    """The loss depends on the pair only through ``exp(z_b/T) + exp(z_s/T)``.

    So the two partial derivatives are in the ratio ``exp(z_b/T) : exp(z_s/T)`` -- the
    gradient moves the folded mass and has no component that re-splits it.
    """
    temperature = dl.DEFAULT_TEMPERATURE
    split = _with_blank_sukun_split(_student(seed=7), blank_share, temperature)

    _, grad = _grad_of_folded_kl(split, _teacher(), temperature)

    blank = grad[..., PHONEME_PAD_ID] / torch.exp(split[..., PHONEME_PAD_ID] / temperature)
    sukun = grad[..., SUKUN_ID] / torch.exp(split[..., SUKUN_ID] / temperature)
    assert grad[..., PHONEME_PAD_ID].abs().sum() > 0
    assert torch.allclose(blank, sukun, rtol=1e-3, atol=1e-6)


def test_folded_kl_with_no_sukun_mass_is_the_plain_kl_on_the_43_columns():
    """The fold must reduce to the existing loss, weights and all, when sukun is never right."""
    student, teacher = _student(seed=8), _teacher()
    student[..., SUKUN_ID] = -1e4
    weights = dl.frame_weights(teacher)

    folded = dl.folded_weighted_kl(student, teacher, weights)

    plain = dl.weighted_kl(student[..., :NUM_PHONEME_CLASSES], teacher, weights)
    assert folded.item() == pytest.approx(plain.item(), rel=1e-4)


def test_folded_kl_follows_the_frame_weights():
    student, teacher = _student(seed=9), _teacher()
    weights = torch.zeros(BATCH, FRAMES)
    weights[0, 3] = 1.0

    only_one_frame = dl.folded_weighted_kl(student, teacher, weights)

    one_frame = dl.folded_weighted_kl(student[:1, 3:4], teacher[:1, 3:4])
    assert only_one_frame.item() == pytest.approx(one_frame.item(), rel=1e-4)


def test_folded_kl_is_computed_in_float32_whatever_the_input_dtype():
    loss = dl.folded_weighted_kl(_student(seed=10).bfloat16(), _teacher().bfloat16())

    assert loss.dtype == torch.float32


def test_folded_kl_rejects_a_student_that_is_not_44_way_and_a_teacher_that_is_not_43():
    with pytest.raises(ValueError):
        dl.folded_weighted_kl(_teacher(), _teacher())
    with pytest.raises(ValueError):
        dl.folded_weighted_kl(_student(), _student())


# --- Sukun/blank frame CE: only on labelled frames --------------------------------------


def _labels(seed=11):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, NUM_STUDENT_CLASSES, (BATCH, FRAMES), generator=generator)


def _mask(*labelled):
    mask = torch.zeros(BATCH, FRAMES, dtype=torch.bool)
    for batch, frame in labelled:
        mask[batch, frame] = True
    return mask


def _grad_of_ce(student_logits, labels, mask):
    student_logits = student_logits.clone().requires_grad_(True)
    loss = dl.sukun_frame_ce(student_logits, labels, mask)
    loss.backward()
    return loss.detach(), student_logits.grad


def test_ce_is_the_mean_cross_entropy_over_the_labelled_frames():
    student, labels = _student(seed=12), _labels()
    mask = _mask((0, 2), (0, 3), (1, 9))

    loss = dl.sukun_frame_ce(student, labels, mask)

    expected = F.cross_entropy(student[mask], labels[mask])
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)


def test_ce_lands_only_on_the_labelled_frames():
    labelled = [(0, 2), (1, 9)]
    _, grad = _grad_of_ce(_student(seed=13), _labels(), _mask(*labelled))

    touched = grad.abs().sum(dim=-1) > 0
    assert touched.equal(_mask(*labelled))


def test_a_masked_frame_gets_no_hard_loss_whatever_its_label_says():
    student, mask = _student(seed=14), _mask((0, 2), (1, 9))
    labels = _labels()
    other = labels.clone()
    other[~mask] = dl.IGNORE_INDEX

    loss, grad = _grad_of_ce(student, labels, mask)
    other_loss, other_grad = _grad_of_ce(student, other, mask)

    assert other_loss.item() == pytest.approx(loss.item(), rel=1e-6)
    assert torch.equal(grad, other_grad)


def test_a_masked_word_contributes_nothing_to_the_loss_or_the_gradient():
    """A word the labeller could not call is masked over its whole span of frames."""
    student, labels = _student(seed=15), _labels()
    mask = torch.ones(BATCH, FRAMES, dtype=torch.bool)
    mask[:, 4:9] = False  # one word, five frames

    _, grad = _grad_of_ce(student, labels, mask)

    assert torch.count_nonzero(grad[:, 4:9]) == 0
    assert torch.count_nonzero(grad[:, :4]) > 0


def test_ce_with_nothing_labelled_is_a_finite_zero_that_still_backpropagates():
    loss, grad = _grad_of_ce(_student(seed=16), _labels(), _mask())

    assert loss.item() == 0.0
    assert torch.count_nonzero(grad) == 0


def test_ce_trains_the_sukun_class_and_the_blank_class_they_are_labelled_with():
    student = _student(seed=17)
    labels = torch.zeros(BATCH, FRAMES, dtype=torch.long)
    labels[0, 1], labels[0, 2] = SUKUN_ID, PHONEME_PAD_ID

    _, grad = _grad_of_ce(student, labels, _mask((0, 1), (0, 2)))

    assert grad[0, 1, SUKUN_ID] < 0  # descent raises the labelled class's logit
    assert grad[0, 2, PHONEME_PAD_ID] < 0
    assert grad[0, 1, PHONEME_PAD_ID] > 0


def test_ce_is_over_all_44_classes_so_it_can_split_blank_from_sukun():
    """Unlike the folded KL, the CE separates the pair: a sukun label beats a blank frame."""
    student = _student(seed=18)
    student[0, 0, PHONEME_PAD_ID] = student[0, 0, SUKUN_ID] = 5.0
    labels = torch.zeros(BATCH, FRAMES, dtype=torch.long)
    labels[0, 0] = SUKUN_ID

    _, grad = _grad_of_ce(student, labels, _mask((0, 0)))

    assert grad[0, 0, SUKUN_ID] < 0 < grad[0, 0, PHONEME_PAD_ID]


def test_ce_rejects_a_mask_or_labels_of_the_wrong_shape_and_a_head_of_another_width():
    student, labels = _student(), _labels()
    with pytest.raises(ValueError):
        dl.sukun_frame_ce(student, labels[:, :-1], _mask())
    with pytest.raises(ValueError):
        dl.sukun_frame_ce(student, labels, _mask()[:, :-1])
    # 43-way is legal now (#346's labels arm) and 44-way always was; neither of these is.
    with pytest.raises(ValueError):
        dl.sukun_frame_ce(_logits(NUM_STUDENT_CLASSES + 1, seed=101), labels, _mask())


def test_a_label_sentinel_under_the_mask_is_refused():
    """``label_mask`` is the authority: an ``IGNORE_INDEX`` where it says "labelled" is a
    labeller bug, and must not degrade into a device-side index error in ``cross_entropy``.
    """
    labels, mask = _labels(), _mask((0, 0))
    labels[0, 0] = dl.IGNORE_INDEX

    with pytest.raises(ValueError, match="class ids"):
        dl.sukun_frame_ce(_student(), labels, mask)


def test_ce_is_float32_whatever_the_input_dtype():
    loss = dl.sukun_frame_ce(_student().bfloat16(), _labels(), _mask((0, 0)))

    assert loss.dtype == torch.float32


# --- The assembled objective ------------------------------------------------------------


def _assemble(config, student, labels=None, label_mask=None, teacher=None):
    projector = dl.FeatureProjector(4, 4, num_taps=len(dl.DEFAULT_TAP_LAYERS))
    return dl.distillation_loss(
        student,
        _teacher().float() if teacher is None else teacher,
        (),
        (),
        projector,
        config,
        labels=labels,
        label_mask=label_mask,
    )


def test_the_sukun_ce_term_is_off_by_default():
    """Existing configs, and the control arm, must be unchanged (ADR-0010's pure KL)."""
    assert dl.DistillLossConfig().sukun_ce_weight == 0.0


def test_a_ce_only_objective_is_a_valid_config():
    dl.DistillLossConfig(logit_weight=0.0, sukun_ce_weight=1.0)


def test_a_44_way_student_trains_on_the_folded_kl_by_default():
    student, teacher = _student(seed=19).float(), _teacher().float()

    output = _assemble(dl.DistillLossConfig(), student, teacher=teacher)

    weights = dl.frame_weights(teacher)
    expected = dl.folded_weighted_kl(student, teacher, weights)
    assert output.total.item() == pytest.approx(expected.item(), rel=1e-5)
    assert output.as_dict()["sukun_ce_loss"] is None


def test_the_total_adds_the_weighted_ce_to_the_weighted_kl():
    student, teacher = _student(seed=20).float(), _teacher().float()
    labels, mask = _labels(), _mask((0, 1), (1, 5), (1, 6))
    config = dl.DistillLossConfig(logit_weight=1.5, sukun_ce_weight=0.25)

    output = _assemble(config, student, labels, mask, teacher=teacher)

    kl = dl.folded_weighted_kl(student, teacher, dl.frame_weights(teacher))
    ce = dl.sukun_frame_ce(student, labels, mask)
    assert output.total.item() == pytest.approx((1.5 * kl + 0.25 * ce).item(), rel=1e-5)
    assert output.as_dict()["sukun_ce_loss"] == pytest.approx(round(ce.item(), 5))


def test_the_total_backpropagates_to_a_44_way_student():
    student = _student(seed=21).float().requires_grad_(True)
    output = _assemble(
        dl.DistillLossConfig(sukun_ce_weight=1.0), student, _labels(), _mask((0, 1))
    )

    output.total.backward()

    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert student.grad[..., SUKUN_ID].abs().sum() > 0


def test_agreement_is_scored_in_the_teachers_space_not_on_the_raw_student_argmax():
    """A frame whose raw argmax is sukun still agrees with a blank teacher frame."""
    teacher = torch.full((1, 4, NUM_PHONEME_CLASSES), -5.0)
    teacher[..., PHONEME_PAD_ID] = 5.0
    student = torch.full((1, 4, NUM_STUDENT_CLASSES), -5.0)
    student[..., SUKUN_ID] = 5.0  # sukun wins the raw argmax, and the fold calls it blank

    output = _assemble(dl.DistillLossConfig(), student, teacher=teacher)

    assert output.stats.overall_agreement == 1.0
    assert output.stats.student_blank_ratio == 1.0


def test_a_ce_weight_without_labels_is_refused():
    with pytest.raises(ValueError):
        _assemble(dl.DistillLossConfig(sukun_ce_weight=1.0), _student().float())


def test_a_head_that_is_neither_vocabulary_is_refused():
    """A third width is a wiring bug, not something to dispatch on silently."""
    student = _logits(NUM_STUDENT_CLASSES + 1, seed=24).float()

    with pytest.raises(ValueError, match="teacher vocabulary"):
        _assemble(dl.DistillLossConfig(), student)


def test_a_43_way_student_still_takes_the_existing_path():
    student, teacher = _teacher(seed=22).float(), _teacher(seed=23).float()

    output = _assemble(dl.DistillLossConfig(), student, teacher=teacher)

    expected = dl.weighted_kl(student, teacher, dl.frame_weights(teacher))
    assert output.total.item() == pytest.approx(expected.item(), rel=1e-5)
