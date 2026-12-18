"""Tests for the h448 + sukun head (PRD #333, issue #344).

``training.sukun_head.expand_phoneme_head`` turns a 43-class student's state dict into a
44-class one: the phoneme head gains one output row (class 43 = sukun) and nothing else
changes, so warm-starting from h448 changes nothing until training moves the new row.

The contract: at step 0 the expanded model's two-step decode (``tadabur.phoneme_vocab``,
#336) equals the 43-class greedy decode of the model it came from, whatever ``tau_s`` the
arm picks -- the new row is too low to steal a letter frame through the fold or to open the
sukun gate on a blank one.

The models are real students at a toy width (the same builder as h448), with the head scaled
up so frame argmaxes are confident and vary; random-init logits are near-uniform and would
make an identity of decodes trivially true.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tadabur.muaalem")

from tadabur import phoneme_vocab
from tadabur.phoneme_vocab import (
    NUM_PHONEME_CLASSES,
    NUM_STUDENT_CLASSES,
    PHONEME_PAD_ID,
    SUKUN_CHAR,
    SUKUN_ID,
    greedy_ctc_decode,
    two_step_decode,
)
from training import distill_loss as dl
from training import distill_student as ds
from training.sukun_head import SUKUN_MARGIN, expand_phoneme_head

HEAD_WEIGHT = f"level_to_lm_head.{ds.PHONEME_LEVEL}.weight"
HEAD_BIAS = f"level_to_lm_head.{ds.PHONEME_LEVEL}.bias"

HEAD_DIM = 8

TOY = ds.StudentSpec("toy", hidden_size=128, intermediate_size=256, num_attention_heads=2, num_hidden_layers=2)

# Spans the practical range of an arm's gate, including one so permissive that any sukun
# logit within e**-6 of blank would be promoted.
TAU_S = (0.0025, 0.1, 0.5, 0.9)


@pytest.fixture(scope="module")
def base():
    """A 43-class toy student with confident, varied per-frame argmaxes, and its features."""
    torch.manual_seed(0)
    model = ds.build_student(TOY).eval()
    with torch.no_grad():
        model.state_dict()[HEAD_WEIGHT].mul_(40.0)
        model.state_dict()[HEAD_BIAS].normal_(0.0, 4.0)
    features = torch.randn(3, ds.DEPLOYED_FEATURE_FRAMES, ds.FEATURE_INPUT_DIM)
    return model, features


@pytest.fixture(scope="module")
def expanded(base):
    model, _ = base
    student = ds.build_student(TOY, num_classes=NUM_STUDENT_CLASSES).eval()
    student.load_state_dict(expand_phoneme_head(model.state_dict()))
    return student


def _logits(model, features):
    with torch.no_grad():
        return model(features, return_dict=True)["logits"][ds.PHONEME_LEVEL]


# --- build_student takes the class count -------------------------------------------------


def test_build_student_defaults_to_the_43_class_teacher_vocabulary(base):
    model, features = base

    assert _logits(model, features).shape[-1] == NUM_PHONEME_CLASSES


def test_build_student_builds_a_44_class_head_on_request(expanded, base):
    _, features = base

    logits = _logits(expanded, features)

    assert logits.shape == (3, ds.DEPLOYED_LOGIT_FRAMES, NUM_STUDENT_CLASSES)


def test_the_student_module_does_not_define_its_own_class_count():
    """One source of truth: ``distill_student`` takes 43 from ``tadabur.phoneme_vocab``."""
    tree = ast.parse(Path(ds.__file__).read_text(encoding="utf-8"))
    literals = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "NUM_PHONEME_CLASSES" for t in node.targets)
        and isinstance(node.value, ast.Constant)
    ]

    assert not literals
    assert ds.NUM_PHONEME_CLASSES == phoneme_vocab.NUM_PHONEME_CLASSES


# --- The expansion changes only the head, by one row -------------------------------------


def test_the_expansion_adds_exactly_one_row_to_the_phoneme_head(base):
    model, _ = base
    state = model.state_dict()

    grown = expand_phoneme_head(state)

    assert grown[HEAD_WEIGHT].shape == (NUM_STUDENT_CLASSES, TOY.hidden_size)
    assert grown[HEAD_BIAS].shape == (NUM_STUDENT_CLASSES,)
    assert torch.equal(grown[HEAD_WEIGHT][:NUM_PHONEME_CLASSES], state[HEAD_WEIGHT])
    assert torch.equal(grown[HEAD_BIAS][:NUM_PHONEME_CLASSES], state[HEAD_BIAS])
    # The new row's *values* are the step-0 guarantee: blank's row, one fixed margin lower.
    assert torch.equal(grown[HEAD_WEIGHT][SUKUN_ID], state[HEAD_WEIGHT][PHONEME_PAD_ID])
    assert grown[HEAD_BIAS][SUKUN_ID].item() == pytest.approx(
        state[HEAD_BIAS][PHONEME_PAD_ID].item() - SUKUN_MARGIN
    )


def test_the_expansion_leaves_every_other_tensor_alone(base):
    model, _ = base
    state = model.state_dict()

    grown = expand_phoneme_head(state)

    assert set(grown) == set(state)
    for name in set(state) - {HEAD_WEIGHT, HEAD_BIAS}:
        assert torch.equal(grown[name], state[name]), name


def test_the_expansion_does_not_modify_the_state_it_was_given(base):
    model, _ = base
    state = model.state_dict()
    before = {name: tensor.clone() for name, tensor in state.items()}

    expand_phoneme_head(state)

    assert all(torch.equal(state[name], before[name]) for name in before)


def test_the_expansion_refuses_a_head_that_is_not_the_43_class_teacher_vocabulary(base):
    model, _ = base
    grown = expand_phoneme_head(model.state_dict())

    with pytest.raises(ValueError):
        expand_phoneme_head(grown)


# --- Step 0: the expanded model decodes exactly like h448 --------------------------------


def test_the_expanded_model_gives_the_same_logits_on_the_teacher_classes(base, expanded):
    model, features = base

    old, new = _logits(model, features), _logits(expanded, features)

    assert torch.allclose(new[..., :NUM_PHONEME_CLASSES], old, atol=1e-5)


def test_the_sukun_logit_is_the_blank_logit_a_fixed_margin_below(base, expanded):
    """Input-independent, so the identity below holds on h448's audio, not just here.

    The new row is blank's row, so every frame's sukun logit is that frame's blank logit
    minus ``SUKUN_MARGIN``. No feature vector can close the gap, which is what makes the
    step-0 decode identity a property of the initialisation rather than of these features.
    """
    model, features = base

    old, new = _logits(model, features), _logits(expanded, features)

    assert torch.allclose(
        new[..., SUKUN_ID], old[..., PHONEME_PAD_ID] - SUKUN_MARGIN, atol=1e-3
    )


def test_the_initial_sukun_gate_is_below_the_smallest_locked_gate():
    """Margin 8: ``sigmoid(-8) ≈ 3.4e-4`` stays under the smallest ``tau_s`` (0.0025)."""
    assert 1.0 / (1.0 + math.exp(SUKUN_MARGIN)) < min(TAU_S)


def test_the_new_row_sits_far_below_the_winning_class_on_every_frame(base, expanded):
    """The row that keeps the fold from stealing a frame: sukun is nowhere near the argmax."""
    _, features = base

    logits = _logits(expanded, features)

    winner = logits[..., :NUM_PHONEME_CLASSES].max(dim=-1).values
    assert (winner - logits[..., phoneme_vocab.SUKUN_ID]).min().item() > 10.0


@pytest.mark.parametrize("tau_s", TAU_S)
def test_the_two_step_decode_of_the_expanded_model_equals_the_base_decode(base, expanded, tau_s):
    model, features = base
    old, new = _logits(model, features), _logits(expanded, features)

    for window in range(features.shape[0]):
        base_decode = greedy_ctc_decode(old[window].argmax(dim=-1).tolist())
        step_zero = two_step_decode(new[window].numpy().astype(np.float64), tau_s=tau_s)

        assert step_zero == base_decode
        assert SUKUN_CHAR not in step_zero


def test_the_fixture_decodes_are_not_trivially_empty(base):
    """Guards the identity above: it is only evidence if the strings say something."""
    model, features = base
    decoded = [
        greedy_ctc_decode(row.argmax(dim=-1).tolist()) for row in _logits(model, features)
    ]

    assert all(len(text) >= 5 for text in decoded)
    assert len(set(decoded)) == len(decoded)


# --- Step 0 must not be a dead end: the new row has to train -----------------------------

# ``distill_train``'s optimiser, and the horizon a few hundred steps gives.
LEARNING_RATE = 1e-4
STEPS = 400


def test_the_new_class_is_trainable_at_the_runs_learning_rate():
    """The init must sit inside float32's steppable range at ``distill_train``'s lr.

    Adam moves a bias by at most ``lr = 1e-4`` per step. At ``-1e4`` float32's ULP is
    9.8e-4, so every gradient step rounds away and the class never learns -- the CE's only
    visible effect would be flattening the other 43 logits. Measured on the head alone,
    whose CE gradient on a sukun frame is ``p_sukun - 1`` on the shut logit.

    Weight decay is off so the measurement is the *gradient's* movement: at this margin the
    run's 0.01 decay adds a further ~3e-5/step, while at ``-1e4`` the decay's representable
    steps are the only movement the bias ever gets -- toward zero at 9.8e-3/step, so ~10^6
    steps to thaw the class.
    """
    torch.manual_seed(0)
    base_head = torch.nn.Linear(HEAD_DIM, NUM_PHONEME_CLASSES)
    grown = expand_phoneme_head(
        {
            HEAD_WEIGHT: base_head.weight.detach().clone(),
            HEAD_BIAS: base_head.bias.detach().clone(),
        }
    )
    head = torch.nn.Linear(HEAD_DIM, NUM_STUDENT_CLASSES)
    with torch.no_grad():
        head.weight.copy_(grown[HEAD_WEIGHT])
        head.bias.copy_(grown[HEAD_BIAS])

    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    features = torch.randn(1, HEAD_DIM)
    labels = torch.full((1, 1), SUKUN_ID)
    mask = torch.ones(1, 1, dtype=torch.bool)
    before = head.bias[SUKUN_ID].item()

    for _ in range(STEPS):
        loss = dl.sukun_frame_ce(head(features).unsqueeze(0), labels, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    moved = head.bias[SUKUN_ID].item() - before
    assert moved == pytest.approx(STEPS * LEARNING_RATE, rel=0.1), moved
