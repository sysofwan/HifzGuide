"""One gate for takes recorded in a browser, wherever they are stored.

The recording UIs (`tadabur.counterfactual_record_ui`, `tadabur.deliberate_takes_ui`) both
accept a WAV the browser encoded itself, and both must reject what the pipeline could not
read *before* writing it. This module owns that gate once: the duration bounds, the decode
through the pipeline's own loader (:func:`tadabur.audio.decode_to_mono_16k`), and the strict
16 kHz mono header the deliberate-takes page promises. A fix to the gate lands in every UI.
"""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf

from .audio import TARGET_SAMPLE_RATE, decode_to_mono_16k
from .panel_seal import SealedPanelError

# A take shorter than this is a mis-click, not a recitation; anything longer is a recorder
# left running. Both are refused before the bytes are written.
MIN_TAKE_SECONDS = 0.5
MAX_TAKE_SECONDS = 150.0


def decode_take(data: bytes) -> np.ndarray:
    """The take as 16 kHz mono float32, decoded by the scorer's own loader.

    Bytes the loader cannot read are a :class:`ValueError` the reciter can act on; a seal
    violation propagates untouched, because it is never a corrupt input.
    """
    if not data:
        raise ValueError("empty upload")
    try:
        return decode_to_mono_16k(data)
    except SealedPanelError:
        raise
    except Exception as exc:  # soundfile raises its own error types for every bad container
        raise ValueError(
            f"the pipeline cannot decode this audio ({exc}); it must be a WAV file") from exc


def take_seconds(data: bytes) -> float:
    """The take's duration in seconds, or a :class:`ValueError` naming why it is unusable."""
    seconds = len(decode_take(data)) / TARGET_SAMPLE_RATE
    if seconds < MIN_TAKE_SECONDS:
        raise ValueError(f"take is only {seconds:.2f}s long; recite the whole phrase")
    if seconds > MAX_TAKE_SECONDS:
        raise ValueError(f"take is {seconds:.0f}s long; the recorder was probably left running")
    return seconds


def require_16_khz_mono_wav(data: bytes) -> None:
    """Refuse anything but a 16 kHz mono WAV: the page's own encoder's contract.

    The page writes RIFF at :data:`~tadabur.audio.TARGET_SAMPLE_RATE` itself, so a take at
    another rate or with a second channel means the encoder drifted or a file was uploaded
    by hand — both are refused rather than silently resampled to something else.
    """
    if not data:
        raise ValueError("empty upload")
    try:
        info = sf.info(io.BytesIO(data))
    except SealedPanelError:
        raise
    except Exception as exc:  # soundfile raises its own error types for every bad container
        raise ValueError(
            f"the pipeline cannot read this audio ({exc}); it must be a WAV file") from exc
    if info.format != "WAV" or info.samplerate != TARGET_SAMPLE_RATE or info.channels != 1:
        raise ValueError(
            f"the take must be a 16 kHz mono WAV, not {info.samplerate} Hz x {info.channels}")
