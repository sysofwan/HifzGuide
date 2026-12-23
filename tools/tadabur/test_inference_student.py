"""``MuaalemPhonemeModel`` decodes a 44-class head, and still a 43-class one unchanged (#361).

``load`` accepted only the teacher's 43-class phoneme head and ``decode_batch`` mapped ids through
the 43-entry table, so an arm's checkpoint was refused (and its sukun id would have raised). A
44-class head decodes with the two-step decode (``tadabur.phoneme_vocab.student_frame_ids``) and
**requires ``tau_s``**: each arm's sukun rate is an explicit choice. A 43-class head ignores it.

The model, extractor and config are stubs: no hub, no GPU.

Locked: later turns may add tests but never weaken or rewrite these.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tadabur import inference
from tadabur.inference import PHONEME_LEVEL, MuaalemPhonemeModel
from tadabur.phoneme_vocab import (
    NUM_PHONEME_CLASSES,
    NUM_STUDENT_CLASSES,
    STUDENT_ID_TO_CHAR,
    SUKUN_CHAR,
    SUKUN_ID,
    greedy_ctc_decode,
)

BA, TA = 2, 3
HEAD_FRAMES = 4  # the head's frames per clip; the extractor's feature frames are twice that
CLIP = np.zeros(1600, dtype=np.float32)


def head_logits(classes: int) -> torch.Tensor:
    """Frames: ب, a blank-winning frame with sukun gate 0.9, ت, blank (sukun gate ~0 on a 44-class head)."""
    logits = torch.full((HEAD_FRAMES, classes), -30.0)
    logits[0, BA], logits[2, TA], logits[3, 0] = 10.0, 10.0, 0.0
    logits[1, 0] = 0.0
    if classes == NUM_STUDENT_CLASSES:
        logits[1, SUKUN_ID] = float(np.log(0.9 / 0.1))
        logits[3, SUKUN_ID] = -30.0
    else:
        logits[1, 0] = 5.0
    return logits


class StubModel:
    def __init__(self, classes: int):
        self.logits = head_logits(classes)

    def __call__(self, input_features, attention_mask):
        batch = input_features.shape[0]
        return types.SimpleNamespace(logits={PHONEME_LEVEL: self.logits.expand(batch, -1, -1)})

    @staticmethod
    def _get_feat_extract_output_lengths(lengths):
        return torch.full_like(lengths, HEAD_FRAMES)


class StubExtractor:
    sampling_rate = 16_000

    def __call__(self, waveforms, sampling_rate, return_tensors, padding):
        batch = len(waveforms)
        return types.SimpleNamespace(
            input_features=torch.zeros(batch, 2 * HEAD_FRAMES, 4),
            attention_mask=torch.ones(batch, 2 * HEAD_FRAMES, dtype=torch.long)
        )


def phoneme_model(classes: int, **settings) -> MuaalemPhonemeModel:
    return MuaalemPhonemeModel(
        StubModel(classes), StubExtractor(), torch.device("cpu"), torch.float32, **settings
    )


def test_a_44_class_head_decodes_sukun_where_the_gate_clears_tau_s():
    decoded = phoneme_model(NUM_STUDENT_CLASSES, tau_s=0.5).decode(CLIP, 16_000)

    assert decoded.class_ids == (BA, SUKUN_ID, TA, 0)
    assert decoded.phonemes == STUDENT_ID_TO_CHAR[BA] + SUKUN_CHAR + STUDENT_ID_TO_CHAR[TA]


def test_a_stricter_tau_s_reads_the_same_frame_as_blank():
    decoded = phoneme_model(NUM_STUDENT_CLASSES, tau_s=0.95).decode(CLIP, 16_000)

    assert decoded.class_ids == (BA, 0, TA, 0)
    assert SUKUN_CHAR not in decoded.phonemes


def test_a_44_class_head_without_tau_s_is_refused():
    with pytest.raises(ValueError, match="tau_s"):
        phoneme_model(NUM_STUDENT_CLASSES).decode(CLIP, 16_000)


@pytest.mark.parametrize("settings", [{}, {"tau_s": 0.5}], ids=["no tau_s", "tau_s ignored"])
def test_a_43_class_head_decodes_as_before_and_ignores_tau_s(settings):
    decoded = phoneme_model(NUM_PHONEME_CLASSES, **settings).decode(CLIP, 16_000)

    assert decoded.class_ids == (BA, 0, TA, 0)
    assert decoded.phonemes == greedy_ctc_decode([BA, 0, TA, 0])


@pytest.fixture
def stubbed_hub(monkeypatch):
    """``load`` reads the head width from the config and builds the model and extractor from stubs."""
    config = types.SimpleNamespace(level_to_vocab_size={PHONEME_LEVEL: NUM_STUDENT_CLASSES})

    class Loaded(StubModel):
        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(
        inference.Wav2Vec2BertForMultilevelCTCConfig, "from_pretrained", classmethod(lambda cls, *a, **k: config)
    )
    monkeypatch.setattr(
        inference.Wav2Vec2BertForMultilevelCTC, "from_pretrained",
        classmethod(lambda cls, *a, **k: Loaded(config.level_to_vocab_size[PHONEME_LEVEL])),
    )
    monkeypatch.setattr(
        inference.SeamlessM4TFeatureExtractor, "from_pretrained", classmethod(lambda cls, *a, **k: StubExtractor())
    )
    return config


def test_load_accepts_a_44_class_head_and_carries_tau_s_to_the_decode(stubbed_hub):
    model = MuaalemPhonemeModel.load("arm", device="cpu", dtype=torch.float32, tau_s=0.5)

    assert SUKUN_ID in model.decode(CLIP, 16_000).class_ids


def test_load_still_refuses_a_head_that_is_neither_43_nor_44_class(stubbed_hub):
    stubbed_hub.level_to_vocab_size[PHONEME_LEVEL] = 45

    with pytest.raises(ValueError, match="45"):
        MuaalemPhonemeModel.load("arm", device="cpu", dtype=torch.float32, tau_s=0.5)
