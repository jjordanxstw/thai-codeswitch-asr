"""Read audio files as 16 kHz mono clips for speech recognition.

Needs the optional ``asr`` extra::

    uv sync --extra asr        # or: pip install "thai-codeswitch-asr[asr]"

Files are decoded with libsndfile (through ``soundfile``), which reads every
format the manifest allows: FLAC, WAV, MP3, Ogg Vorbis and Opus. Channels
are averaged into one, and other sampling rates are converted with the
SoX resampler (``soxr``) at its high-quality setting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from thai_codeswitch_asr.backends import AudioClip
from thai_codeswitch_asr.loader import SAMPLING_RATE

__all__ = ["AudioError", "read_audio"]


class AudioError(Exception):
    """An audio file cannot be read. The message names the file."""


def _import_libraries() -> tuple[Any, Any]:
    try:
        import soundfile
        import soxr
    except ImportError as error:
        raise ImportError(
            "reading audio files needs the 'asr' extra: "
            "uv sync --extra asr, or pip install 'thai-codeswitch-asr[asr]'"
        ) from error
    return soundfile, soxr


def read_audio(path: Path, *, sampling_rate: int = SAMPLING_RATE) -> AudioClip:
    """Decode an audio file into a mono clip at ``sampling_rate`` Hz.

    Raises :class:`AudioError` if the file is missing, cannot be decoded or
    holds no samples, and :class:`ImportError` if the ``asr`` extra is not
    installed.
    """
    soundfile, soxr = _import_libraries()
    if not path.is_file():
        raise AudioError(f"{path}: no such audio file")
    try:
        frames, rate = soundfile.read(path, dtype="float32", always_2d=True)
    except RuntimeError as error:  # soundfile.LibsndfileError
        raise AudioError(f"{path}: cannot decode audio: {error}") from error
    if len(frames) == 0:
        raise AudioError(f"{path}: the file holds no audio samples")
    samples = frames.mean(axis=1, dtype="float32")
    if rate != sampling_rate:
        samples = soxr.resample(samples, rate, sampling_rate, quality="HQ")
    return AudioClip(samples, sampling_rate)
