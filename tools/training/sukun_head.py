"""Widen a 43-class student's phoneme head to the clean-tlog 44-class one (#344).

The student emits one class the base teacher cannot: sukun (id 43, ``tadabur.phoneme_vocab``,
#336). Warm-starting that student from a 43-class checkpoint such as h448 therefore needs
exactly one change -- the output layer gains a row -- and :func:`expand_phoneme_head` makes
it on a state dict, so every other tensor, including h448's trained head, arrives untouched:

- **the new weight row is blank's**, so the sukun logit is the blank logit shifted by a
  constant on *every* frame -- ``z_sukun = z_blank - SUKUN_MARGIN`` -- whatever the input;
- **the new bias is blank's bias minus** :data:`SUKUN_MARGIN`, so the sukun gate
  ``sigmoid(z_sukun - z_blank)`` is ``sigmoid(-margin)`` at step 0; it stays shut only for
  ``tau_s >= sigmoid(-margin)``, and the fold raises blank's logit by
  ``log1p(exp(-margin))``, which can flip a near-tie within that gap.

For any ``tau_s >= sigmoid(-SUKUN_MARGIN)`` -- including every locked gate, whose smallest
is ``tau_s = 0.0025 = sigmoid(-6)`` -- the gate never opens and the two-step decode
(``phoneme_vocab.two_step_decode``) equals the 43-class greedy decode on the fixture, away
from near-ties within the fold's ``log1p(exp(-margin))`` perturbation. This is fixture
parity, not universal parity: a blank/sukun pair with a letter logit within that gap of
blank decodes differently, and a ``tau_s`` below ``sigmoid(-margin)`` opens the gate on
blank frames. Both step-0 facts are asserted by ``test_sukun_head.py``.

The margin has to be small enough that the row can still *train*. Adam moves a bias by at
most its learning rate, and the ``labels_sukun`` arm runs at ``lr = 5e-5``
(``arms/labels_sukun.json``), so a sentinel far from zero (``-1e4``, where float32's ULP is
~9.8e-4) cannot take a representable gradient step: Adam's updates round away, and AdamW's
decoupled decay only pulls the bias toward zero by ``lr * wd * |bias|`` per step, too slow
to thaw the class in a run's horizon. ``-30`` is representable (ULP ~1.9e-6), but it starts
the sukun CE at ~30 nats and clips the gradient every step in the 2026-12-18 timing
(``arm_timing/2026-12-18/readout.md``).

The margin is 8: ``sigmoid(-8) ≈ 3.4e-4`` is below the smallest locked gate, shutting the
gate on every frame, and the fold perturbation ``log1p(exp(-8)) ≈ 3.4e-4`` nats leaves the
fixture's letter/haraka decode unchanged, while keeping the logit in float32's steppable
range. It lowers the initial sukun CE floor from ~30 to ~8 nats; desaturation is left to
the 600-step timing (window 500-600).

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
# locked gate ``tau_s = 0.0025``, keeping the gate shut at step 0; the fold shifts blank by
# ``log1p(exp(-8)) ≈ 3.4e-4`` nats, so fixture decode is unchanged but near-ties within
# that gap can flip. ``-30`` started the sukun CE at ~30 nats and clipped every step;
# margin 8 lowers the initial floor to ~8 nats, leaving desaturation to the 600-step
# timing (window 500-600).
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
