"""The init and overfit probes measure a 44-class student in the teacher's space (#361).

``teacher_init.initial_agreement`` and ``distill_overfit`` (``term_gradient_shares``,
``decoded_agreement``) took ``weighted_kl`` and a raw argmax on the student's logits. A 44-class
student (class 43 = sukun) crashed the KL against the 43-class teacher, and a raw argmax reads a
frame the student calls "blank or sukun" as a disagreement whenever sukun is the larger half. Both
go through the folding helpers the training loss already uses (``kl_to_teacher``,
``teacher_space_logits``), so a 43-class student is unchanged and nothing new folds.

Everything is synthetic logits and stub models; no GPU, no checkpoint.

Locked: later turns may add tests but never weaken or rewrite these.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES, NUM_STUDENT_CLASSES, SUKUN_ID
from training import distill_loss as dl
from training import distill_overfit, teacher_init

pytestmark = pytest.mark.filterwarnings("ignore:CUDA is not available")

STEPS = 50
BATCH = 2


def teacher_logits() -> torch.Tensor:
    """Blank-heavy teacher logits with two confident letter runs inside the confirmed span."""
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(BATCH, STEPS, NUM_PHONEME_CLASSES, generator=generator) * 0.5
    logits[..., dl.BLANK_ID] += 3.0
    logits[:, 5:13, 7] += 8.0
    logits[:, 15:23, 9] += 8.0
    return logits


def split_student(teacher: torch.Tensor, blank_share: float = 0.3) -> torch.Tensor:
    """A 44-class student whose fold is exactly ``teacher`` while sukun beats blank on every frame.

    The combined blank-or-sukun mass, at the loss's temperature, is the teacher's blank mass;
    ``blank_share`` of it stays on blank, so with 0.3 the raw argmax is sukun wherever the
    teacher's is blank.
    """
    temperature = dl.DEFAULT_TEMPERATURE
    student = torch.cat([teacher, torch.full_like(teacher[..., :1], -30.0)], dim=-1)
    blank = teacher[..., dl.BLANK_ID]
    student[..., dl.BLANK_ID] = blank + temperature * math.log(blank_share)
    student[..., SUKUN_ID] = blank + temperature * math.log(1.0 - blank_share)
    return student


class Head:
    """A stub model returning fixed phoneme logits in the shape the real ones do."""

    def __init__(self, logits: torch.Tensor):
        self.logits = logits

    def __call__(self, features, return_dict=True, **_):
        return {"logits": {"phonemes": self.logits}, "hidden_states": ()}


# --- teacher_init.initial_agreement -------------------------------------------------------


def test_the_init_probe_reads_a_split_sukun_student_as_the_teacher():
    teacher = teacher_logits()
    student = split_student(teacher)
    assert student.argmax(-1).eq(SUKUN_ID).any()  # a raw argmax would disagree on blank frames

    report = teacher_init.initial_agreement(Head(student), Head(teacher), [torch.zeros(1)])

    assert report["decoded_agreement"] == 1.0
    assert report["confirmed_agreement"] == 1.0
    assert report["kl"] == pytest.approx(0.0, abs=1e-3)


def test_the_init_probe_kl_is_the_folded_kl_the_training_loss_takes():
    teacher = teacher_logits()
    student = torch.randn(BATCH, STEPS, NUM_STUDENT_CLASSES, generator=torch.Generator().manual_seed(1))

    report = teacher_init.initial_agreement(Head(student), Head(teacher), [torch.zeros(1)])

    expected = dl.kl_to_teacher(student, teacher, dl.frame_weights(teacher), dl.DEFAULT_TEMPERATURE)
    assert report["kl"] == pytest.approx(round(float(expected), 4), abs=1e-4)
    assert report["kl"] > 0.0


def test_a_43_class_student_keeps_the_plain_kl_in_the_init_probe():
    teacher = teacher_logits()
    student = teacher + torch.randn_like(teacher) * 0.3

    report = teacher_init.initial_agreement(Head(student), Head(teacher), [torch.zeros(1)])

    expected = dl.weighted_kl(student, teacher, dl.frame_weights(teacher))
    assert report["kl"] == pytest.approx(round(float(expected), 4), abs=1e-4)


# --- distill_overfit ----------------------------------------------------------------------


def test_the_overfit_probe_reads_a_split_sukun_student_as_the_teacher():
    teacher = teacher_logits()

    assert distill_overfit.decoded_agreement(split_student(teacher), teacher) == 1.0


def test_the_overfit_probe_decoded_agreement_of_a_43_class_student_is_unchanged():
    teacher = teacher_logits()

    assert distill_overfit.decoded_agreement(teacher.clone(), teacher) == 1.0
    wrong = teacher.clone()
    wrong[:, 5:13, 7] -= 20.0
    assert distill_overfit.decoded_agreement(wrong, teacher) < 1.0


def test_the_gradient_shares_take_the_folded_kl_of_a_44_class_student():
    teacher = teacher_logits()
    parameter = torch.nn.Parameter(torch.randn(
        BATCH, STEPS, NUM_STUDENT_CLASSES, generator=torch.Generator().manual_seed(2)))
    hidden = (torch.zeros(1, 1),)

    shares = distill_overfit.term_gradient_shares(
        parameter, teacher, hidden, hidden, lambda tap, states: states, [parameter],
        dl.DistillLossConfig(tap_layers=(0,)),
    )

    assert shares["grad_share_kl"] == 1.0
    assert all(shares[f"grad_share_{name}"] == 0.0 for name in ("feature", "ctc", "hard"))
