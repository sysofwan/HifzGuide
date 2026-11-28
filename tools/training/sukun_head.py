"""Widen a 43-class student's phoneme head to the clean-tlog 44-class one (#344).

The student emits one class the base teacher cannot: sukun (id 43, ``tadabur.phoneme_vocab``,
#336). Warm-starting that student from a 43-class checkpoint such as h448 therefore needs
exactly one change -- the output layer gains a row -- and :func:`expand_phoneme_head` makes
it on a state dict, so every other tensor, including h448's trained head, arrives untrained
by the widening:

- **the new weight row is zero**, so the sukun logit is input-independent: whatever the
  hidden state, its logit is the bias;
- **the new bias is very negative** (:data:`SUKUN_INITIAL_BIAS`), so at step 0 the sukun
  gate ``sigmoid(z_sukun - z_blank)`` is essentially zero on every frame and the fold
  (sukun's mass joins blank) cannot steal a letter frame.

The result is a model whose two-step decode (``phoneme_vocab.two_step_decode``) equals the
43-class model's greedy decode for any ``tau_s``: warm-starting changes nothing until
training moves the new row. Both facts are asserted by ``test_sukun_head.py``.

Usage::

    state = expand_phoneme_head(torch.load(checkpoint)["student"])
    student = build_student(spec, num_classes=NUM_STUDENT_CLASSES)
    student.load_state_dict(state)
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES
from training.distill_student import PHONEME_LEVEL

HEAD_PREFIX = f"level_to_lm_head.{PHONEME_LEVEL}"
HEAD_WEIGHT = f"{HEAD_PREFIX}.weight"
HEAD_BIAS = f"{HEAD_PREFIX}.bias"

# The new row's logit is this value on every frame. Any real logit in a trained or
# randomly-initialised student is within a few hundred of zero, so this is "off" for the
# argmax, for the fold, and for a gate as permissive as ``tau_s = 0.0025`` -- without
# being ``-inf``, which would produce a NaN gradient the moment the row trains.
SUKUN_INITIAL_BIAS = -1e4


def expand_phoneme_head(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return ``state_dict`` with the phoneme head widened from 43 to 44 classes.

    Every key and every other tensor is returned as-is (the mapping is copied, the state it
    was given is not modified); the head's weight gains one zero row and its bias one
    :data:`SUKUN_INITIAL_BIAS` entry, both keeping the original dtype and device. Refuses a
    head that is not the 43-class teacher vocabulary, so it cannot be applied twice or to a
    head of unknown width.
    """
    weight, bias = state_dict[HEAD_WEIGHT], state_dict[HEAD_BIAS]
    if weight.shape[0] != NUM_PHONEME_CLASSES or bias.shape != (NUM_PHONEME_CLASSES,):
        raise ValueError(
            f"expected a {NUM_PHONEME_CLASSES}-class phoneme head, got weight "
            f"{tuple(weight.shape)} and bias {tuple(bias.shape)}"
        )

    grown = dict(state_dict)
    grown[HEAD_WEIGHT] = torch.cat(
        [weight, weight.new_zeros(1, weight.shape[1])], dim=0
    )
    grown[HEAD_BIAS] = torch.cat(
        [bias, bias.new_full((1,), SUKUN_INITIAL_BIAS)], dim=0
    )
    return grown
