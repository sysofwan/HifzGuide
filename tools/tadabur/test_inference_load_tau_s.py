"""``MuaalemPhonemeModel.load`` refuses a 44-class head without ``tau_s`` (#361).

The two-step decode needs the signed sukun gate, so loading a 44-class head with no
``tau_s`` must fail before any weight is loaded.
"""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from tadabur import inference
from tadabur.inference import PHONEME_LEVEL, MuaalemPhonemeModel
from tadabur.phoneme_vocab import NUM_STUDENT_CLASSES


def test_load_refuses_a_44_class_head_without_tau_s(monkeypatch):
    config = types.SimpleNamespace(level_to_vocab_size={PHONEME_LEVEL: NUM_STUDENT_CLASSES})
    monkeypatch.setattr(
        inference.Wav2Vec2BertForMultilevelCTCConfig,
        "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: config),
    )

    with pytest.raises(ValueError, match="tau_s"):
        MuaalemPhonemeModel.load("arm", device="cpu", dtype=torch.float32)
