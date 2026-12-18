"""Widen a 43-class student's phoneme head to the clean-tlog 44-class one (#344).

The student emits one class the base teacher cannot: sukun (id 43, ``tadabur.phoneme_vocab``,
#336). Warm-starting that student from a 43-class checkpoint such as h448 therefore needs
exactly one change -- the output layer gains a row -- and :func:`expand_phoneme_head` makes
it on a state dict, so every other tensor, including h448's trained head, arrives untouched:

- **the new weight row is blank's**, so the sukun logit is the blank logit shifted by a
  constant on *every* frame -- ``z_sukun = z_blank - SUKUN_MARGIN`` -- whatever the input;
- **the new bias is blank's bias minus** :data:`SUKUN_MARGIN`, so the sukun gate
  ``sigmoid(z_sukun - z_blank)`` is ``sigmoid(-margin)`` at step 0: shut on every frame, and
  the fold's ``exp(-margin)`` of blank's mass cannot overtake a letter.

The result is a model whose two-step decode (``phoneme_vocab.two_step_decode``) equals the
43-class model's greedy decode for any ``tau_s``: warm-starting changes nothing until
training moves the new row. Both facts are asserted by ``test_sukun_head.py``.

The margin has to be small enough that the row can still *train*. Adam moves a bias by at
most its learning rate, and the run uses ``lr = 1e-4`` (``distill_train.py``), so a sentinel
far from zero (``-1e4``) sits below float32's ULP and AdamW's decoupled decay
(``lr * wd * |bias|``) pushes it further out every step -- the class would never learn.
``-30`` is 1.9e-6 ULP at this lr, but it starts the sukun CE at ~30 nats and clips the
gradient every step in the 2026-12-18 timing (``arm_timing/2026-12-18/readout.md``).

The margin is 8: ``sigmoid(-8) ≈ 3.4e-4`` is below the smallest locked sukun gate
``tau_s = 0.0025 = sigmoid(-6)``, so the gate stays shut on every frame and the fold's
``exp(-8) ≈ 3.4e-4`` of blank's mass is too small to change the letter/haraka decode at
step 0, while leaving the logit inside float32's steppable range and the CE unsaturated.

Usage::

    state = expand_phoneme_head(torch.load(checkpoint)["student"])
    student = build_student(spec, num_classes=NUM_STUDENT_CLASSES)
    student.load_state_dict(state)
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES, PHONEME_PAD_ID
from training.distill_student import PHONEME_LEVEL

HEAD_PREFIX = f"level_to_lm_head.{PHONEME_LEVEL}"
HEAD_WEIGHT = f"{HEAD_PREFIX}.weight"
HEAD_BIAS = f"{HEAD_PREFIX}.bias"

# How far below blank the new class starts: ``sigmoid(-8) ≈ 3.4e-4`` is below the smallest
# locked gate ``tau_s = 0.0025``, and ``exp(-8)`` leaves the letter/haraka decode unchanged
# at step 0, while ``-30`` saturated the sukun CE at ~30 nats and clipped every step.
SUKUN_MARGIN = 8.0


def expand_phoneme_head(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return ``state_dict`` with the phoneme head widened from 43 to 44 classes.

    Every key and every other tensor is returned as-is (the mapping is copied, the state it
    was given is not modified); the head's weight gains a copy of blank's row and its bias
    one entry :data:`SUKUN_MARGIN` below blank's, both keeping the original dtype and
    device. Refuses a head that is not the 43-class teacher vocabulary, so it cannot be
    applied twice or to a head of unknown width.
    """
    weight, bias = state_dict[HEAD_WEIGHT], state_dict[HEAD_BIAS]
    if weight.shape[0] != NUM_PHONEME_CLASSES or bias.shape != (NUM_PHONEME_CLASSES,):
        raise ValueError(
            f"expected a {NUM_PHONEME_CLASSES}-class phoneme head, got weight "
            f"{tuple(weight.shape)} and bias {tuple(bias.shape)}"
        )

    grown = dict(state_dict)
    grown[HEAD_WEIGHT] = torch.cat(
        [weight, weight[PHONEME_PAD_ID : PHONEME_PAD_ID + 1]], dim=0
    )
    grown[HEAD_BIAS] = torch.cat(
        [bias, bias[PHONEME_PAD_ID : PHONEME_PAD_ID + 1] - SUKUN_MARGIN], dim=0
    )
    return grown
