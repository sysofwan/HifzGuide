"""The deliberate-takes take log (#341): append-only rows, audio out of git.

A take is one recording the owner keeps or redoes. The log is ``takes.jsonl`` in the capture's
output directory: one row per keep or redo, never rewritten, so the history of a redo stays
readable. Its fields are exactly :data:`ROW_FIELDS`; :func:`validate_row` is the schema and
:func:`check_complete` finishes a sitting only when every site has exactly one kept
``correct`` and one kept ``drop`` take.

**Every** take's audio is kept on disk and listed in ``SHA256SUMS`` (``sha256sum`` format,
sorted by file name), even one the owner redid: deleting it would lose the evidence the redo
happened. :func:`verify_sums` is what proves a copy — the Mac's own backup or the NAS — is
whole.

The audio never goes into this public repository: :class:`TakeStore` refuses an ``out_dir``
inside the checkout, the capture writes to :data:`DEFAULT_OUT_DIR` outside it, and the owner
rsyncs each sitting to :data:`NAS_DIR` as the second independent copy.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import soundfile as sf

from .audio import TARGET_SAMPLE_RATE, decode_to_mono_16k
from .deliberate_sites import INTENTS, STRATA
from .panel_seal import SealedPanelError

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Where the Mac's capture writes: outside the checkout, a different device from the NAS.
DEFAULT_OUT_DIR = Path.home() / "HifzGuide-backups" / "deliberate-takes"
#: The NAS copy the owner rsyncs each sitting to, verified against ``SHA256SUMS``.
NAS_DIR = Path("/Volumes/NetBackup/HifzGuide/deliberate-takes")

#: The take log's row, in the architect's field order.
ROW_FIELDS = ("site_id", "intent", "order", "take_n", "device", "sha256", "duration",
              "kept", "audio_filename", "recorded_at")

# A take shorter than this is a mis-click, not a phrase; anything longer is a recorder left
# running. Both reject before the audio is written, so a bad take leaves no trace.
MIN_TAKE_SECONDS = 0.5
MAX_TAKE_SECONDS = 150.0

_SITE_ID = re.compile(rf"^(?:{'|'.join(STRATA)}):\d+:\d+:\d+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _stamp(now: datetime) -> str:
    """``now`` as UTC ISO-8601; a naive clock is read as UTC rather than as local time."""
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc).isoformat()


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_utc_stamp(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timedelta(0)


def validate_row(row: Mapping[str, object]) -> None:
    """Enforce the row schema, raising :class:`ValueError` with the field and value named."""
    missing = [name for name in ROW_FIELDS if name not in row]
    if missing:
        raise ValueError(f"missing field(s): {', '.join(missing)}")
    extra = [name for name in row if name not in ROW_FIELDS]
    if extra:
        raise ValueError(f"extra field(s): {', '.join(extra)}")
    if not (isinstance(row["site_id"], str) and _SITE_ID.match(row["site_id"])):
        raise ValueError(f"site_id is not <stratum>:<surah>:<ayah>:<c1_index>: "
                         f"{row['site_id']!r}")
    if row["intent"] not in INTENTS:
        raise ValueError(f"intent is not one of {INTENTS}: {row['intent']!r}")
    if not _is_int(row["order"]) or row["order"] not in (1, 2):
        raise ValueError(f"order is not 1 or 2: {row['order']!r}")
    if not _is_int(row["take_n"]) or row["take_n"] < 1:
        raise ValueError(f"take_n is not a positive integer: {row['take_n']!r}")
    if not (isinstance(row["device"], str) and row["device"].strip()):
        raise ValueError(f"device is empty: {row['device']!r}")
    if not (isinstance(row["sha256"], str) and _SHA256.match(row["sha256"])):
        raise ValueError(f"sha256 is not lowercase hex: {row['sha256']!r}")
    duration = row["duration"]
    if not (isinstance(duration, (int, float)) and not isinstance(duration, bool)
            and math.isfinite(duration) and duration > 0):
        raise ValueError(f"duration is not positive seconds: {duration!r}")
    if not isinstance(row["kept"], bool):
        raise ValueError(f"kept is not a boolean: {row['kept']!r}")
    name = row["audio_filename"]
    if not (isinstance(name, str) and name.endswith(".wav") and Path(name).name == name):
        raise ValueError(f"audio_filename is not a plain .wav name: {name!r}")
    if not _is_utc_stamp(row["recorded_at"]):
        raise ValueError(f"recorded_at is not a UTC ISO-8601 stamp: {row['recorded_at']!r}")


def validate_take(data: bytes) -> float:
    """The take's duration in seconds, or a :class:`ValueError` the owner can read.

    The bytes must be a 16 kHz mono WAV the pipeline can decode with the *same*
    :func:`~tadabur.audio.decode_to_mono_16k` the scorer uses: the browser encodes RIFF
    itself, and this is the gate that keeps a mislabelled or unreadable take out of the log
    instead of discovering it after the sitting.
    """
    if not data:
        raise ValueError("empty upload")
    try:
        info = sf.info(io.BytesIO(data))
    except SealedPanelError:  # a seal violation is never a corrupt input
        raise
    except Exception as exc:  # soundfile raises its own error types for every bad container
        raise ValueError(
            f"the pipeline cannot read this audio ({exc}); it must be a WAV file") from exc
    if info.format != "WAV" or info.samplerate != TARGET_SAMPLE_RATE or info.channels != 1:
        raise ValueError(
            f"the take must be a 16 kHz mono WAV, not {info.samplerate} Hz x {info.channels}")
    try:
        waveform = decode_to_mono_16k(data)
    except SealedPanelError:
        raise
    except Exception as exc:
        raise ValueError(f"the pipeline cannot decode this audio ({exc})") from exc
    seconds = len(waveform) / TARGET_SAMPLE_RATE
    if seconds < MIN_TAKE_SECONDS:
        raise ValueError(f"take is only {seconds:.2f}s long; recite the whole phrase")
    if seconds > MAX_TAKE_SECONDS:
        raise ValueError(f"take is {seconds:.0f}s long; the recorder was probably left running")
    return seconds


def take_filename(site_id: str, intent: str, take_n: int) -> str:
    """The take's file name: the site, intent and take number, a plain name by construction."""
    return f"{site_id.replace(':', '_')}_{intent}_t{take_n:02d}.wav"


def kept_rows(rows: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    """The rows analysis may read: the takes the owner kept."""
    return [row for row in rows if row["kept"]]


def check_complete(rows: Sequence[Mapping[str, object]],
                   sites: Sequence[str]) -> None:
    """Require exactly one kept take per intent for every site named, raising otherwise."""
    kept = kept_rows(rows)
    for site in sites:
        for intent in INTENTS:
            count = sum(row["site_id"] == site and row["intent"] == intent for row in kept)
            if count != 1:
                raise ValueError(
                    f"{site}: {intent} has {count} kept takes; a complete site needs exactly 1")


@dataclass
class TakeStore:
    """The take log and audio on disk, resumable across sittings.

    The directory holds ``takes.jsonl`` (append-only rows), ``SHA256SUMS`` (the audio's
    digests, sorted by name) and one WAV per take. ``clock`` is injectable so tests stamp
    takes deterministically.
    """

    out_dir: Path
    clock: Callable[[], datetime] = _utc_now

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        repo = REPO_ROOT.resolve()
        target = self.out_dir.resolve()
        if target == repo or repo in target.parents:
            raise ValueError(f"{self.out_dir} is inside the repository; take audio is never "
                             "committed, write it outside the checkout")
        self.out_dir.mkdir(parents=True, exist_ok=True)

    @property
    def log_path(self) -> Path:
        return self.out_dir / "takes.jsonl"

    def rows(self) -> list[dict[str, object]]:
        if not self.log_path.exists():
            return []
        return [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()]

    def save_take(self, site_id: str, intent: str, order: int, device: str, data: bytes,
                  kept: bool) -> dict[str, object]:
        """Validate and store one take, appending its row and refreshing ``SHA256SUMS``.

        A redo (``kept=False``) gets the next take number and stays on disk and in the sums;
        a take of a site and intent that is already kept is refused. Nothing is written when
        the labels or the audio are refused.
        """
        rows = self.rows()
        if any(row["site_id"] == site_id and row["intent"] == intent and row["kept"]
               for row in rows):
            raise ValueError(f"{site_id} {intent} is already kept; a redo is no longer offered")
        take_n = 1 + max((row["take_n"] for row in rows
                          if row["site_id"] == site_id and row["intent"] == intent),
                         default=0)
        row = {
            "site_id": site_id,
            "intent": intent,
            "order": order,
            "take_n": take_n,
            "device": device,
            "sha256": hashlib.sha256(data).hexdigest(),
            "duration": validate_take(data),
            "kept": kept,
            "audio_filename": take_filename(site_id, intent, take_n),
            "recorded_at": _stamp(self.clock()),
        }
        validate_row(row)
        self._write_audio(row["audio_filename"], data)
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._refresh_sums(row)
        return row

    def _write_audio(self, name: str, data: bytes) -> None:
        target = self.out_dir / name
        staging = target.with_name(target.name + ".part")
        staging.write_bytes(data)
        staging.replace(target)

    def _refresh_sums(self, row: Mapping[str, object]) -> None:
        """Add the take's line to ``SHA256SUMS``, kept sorted by file name."""
        target = self.out_dir / "SHA256SUMS"
        listed: dict[str, str] = {}
        if target.exists():
            for line in target.read_text(encoding="utf-8").splitlines():
                digest, separator, name = line.partition("  ")
                if separator:
                    listed[name] = digest
        listed[row["audio_filename"]] = row["sha256"]
        staging = target.with_name(target.name + ".part")
        staging.write_text("".join(f"{listed[name]}  {name}\n" for name in sorted(listed)),
                           encoding="utf-8")
        staging.replace(target)


def verify_sums(out_dir: Path) -> list[str]:
    """One problem per audio file that is missing, changed or unlisted; ``[]`` when whole."""
    out_dir = Path(out_dir)
    sums = out_dir / "SHA256SUMS"
    listed: dict[str, str] = {}
    problems = []
    if sums.exists():
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, separator, name = line.partition("  ")
            if not separator or not name:
                problems.append(f"malformed line: {line!r}")
                continue
            listed[name] = digest
    for name, digest in listed.items():
        path = out_dir / name
        if not path.is_file():
            problems.append(f"missing: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"changed: {name}")
    for path in sorted(out_dir.glob("*.wav")):
        if path.name not in listed:
            problems.append(f"unlisted: {path.name}")
    return problems
