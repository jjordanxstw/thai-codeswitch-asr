"""Text-to-speech backends that produce synthetic training speech.

Synthetic speech is used for training only; the manifest validation keeps
it out of the validation and test splits (ADR 0009). A backend turns one
sentence into audio for one synthetic speaker, whose options (such as voice
variant, speaking rate and pitch) come from a ``[[speakers]]`` table of a
synthesis config. Backends are chosen by the ``type`` of the ``[backend]``
table, like speech recognition backends (ADR 0007).

The first backend runs `eSpeak NG <https://github.com/espeak-ng/espeak-ng>`_
as an external program. Its Thai voice reads Latin-script words with
English pronunciation, so code-switched prompts need no special handling.
"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess
import tempfile
import wave
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

from thai_codeswitch_asr.backends import AudioClip
from thai_codeswitch_asr.config import ConfigError, Options

__all__ = [
    "TTS_BACKENDS",
    "EspeakNg",
    "TtsBackend",
    "TtsError",
    "create_tts_backend",
]


class TtsError(Exception):
    """A text-to-speech engine is missing or failed."""


class TtsBackend(Protocol):
    """What the synthesis tool needs from a text-to-speech engine."""

    def describe(self) -> dict[str, Any]:
        """Return a JSON-serializable description: engine, version, voice, license."""
        ...

    def check_speaker(self, options: Mapping[str, Any]) -> dict[str, Any]:
        """Validate the options of one synthetic speaker; return them with defaults."""
        ...

    def synthesize(self, text: str, speaker: Mapping[str, Any]) -> AudioClip:
        """Return mono audio of ``text`` read by a speaker from :meth:`check_speaker`."""
        ...


_VARIANT = re.compile(r"[a-z0-9]{1,16}")
_VERSION = re.compile(r"\d+(?:\.\d+)+")
_INSTALL_HINT = (
    "install eSpeak NG with your package manager (apt install espeak-ng, "
    "brew install espeak-ng) or from https://github.com/espeak-ng/espeak-ng/releases"
)


class EspeakNg:
    """eSpeak NG, run as an external program.

    eSpeak NG is licensed under the GPL 3.0 or later. It runs as a separate
    program and is not distributed with this package; the audio it produces
    is not covered by the program's license (ADR 0009).
    """

    def __init__(self, *, voice: str = "th", program: str = "espeak-ng") -> None:
        found = shutil.which(program)
        if found is None:
            raise TtsError(f"{program!r} was not found; {_INSTALL_HINT}")
        self.voice = voice
        self.program = found
        output = self._run("--version")
        version = _VERSION.search(output)
        self.version = version.group() if version else output.strip()

    @classmethod
    def from_options(cls, table: Mapping[str, Any]) -> EspeakNg:
        """Create the backend from a ``[backend]`` table."""
        options = Options(table, "[backend]")
        options.string("type")
        voice = options.string("voice", default="th")
        program = options.string("program", default="espeak-ng")
        options.finish()
        return cls(voice=voice, program=program)

    def _run(self, *arguments: str) -> str:
        try:
            completed = subprocess.run(
                [self.program, *arguments],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
                timeout=120,
            )
        except (OSError, subprocess.SubprocessError) as error:
            detail = getattr(error, "stderr", None) or error
            raise TtsError(f"eSpeak NG failed: {str(detail).strip()}") from error
        return completed.stdout

    def describe(self) -> dict[str, Any]:
        """Return the engine, its version, the voice and the license note."""
        return {
            "type": "espeak-ng",
            "version": self.version,
            "voice": self.voice,
            "license": (
                "eSpeak NG is GPL-3.0-or-later; it runs as a separate program and its "
                "audio output is not covered by the program's license (ADR 0009)"
            ),
        }

    @staticmethod
    def check_speaker(options: Mapping[str, Any]) -> dict[str, Any]:
        """Validate a speaker: ``variant`` (such as ``m1`` or ``f3``), ``rate``, ``pitch``.

        >>> EspeakNg.check_speaker({"variant": "f2", "rate": 160})
        {'variant': 'f2', 'rate': 160, 'pitch': 50}
        """
        speaker = Options(options, "[[speakers]]")
        variant = speaker.string("variant", default="m1")
        if not _VARIANT.fullmatch(variant):
            raise ConfigError("[[speakers]]: 'variant' must be lower-case letters and digits")
        rate = speaker.integer("rate", default=175, minimum=80, maximum=450)
        pitch = speaker.integer("pitch", default=50, minimum=0, maximum=99)
        speaker.finish()
        return {"variant": variant, "rate": rate, "pitch": pitch}

    def synthesize(self, text: str, speaker: Mapping[str, Any]) -> AudioClip:
        """Read ``text`` aloud; return the audio at the engine's sampling rate."""
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "text.txt"
            target = Path(folder) / "speech.wav"
            source.write_text(text, encoding="utf-8")
            self._run(
                "-b",
                "1",
                "-v",
                f"{self.voice}+{speaker['variant']}",
                "-s",
                str(speaker["rate"]),
                "-p",
                str(speaker["pitch"]),
                "-f",
                str(source),
                "-w",
                str(target),
            )
            return _read_wav(target)


def _read_wav(path: Path) -> AudioClip:
    """Read 16-bit mono PCM with the standard library."""
    try:
        with wave.open(str(path), "rb") as file:
            channels, width, rate = file.getnchannels(), file.getsampwidth(), file.getframerate()
            frames = file.readframes(file.getnframes())
    except (OSError, EOFError, wave.Error) as error:
        raise TtsError(f"eSpeak NG wrote no readable audio: {error}") from error
    if channels != 1 or width != 2:
        raise TtsError(f"expected 16-bit mono audio, got {channels} channels of {8 * width} bits")
    count = len(frames) // 2
    if count == 0:
        raise TtsError("eSpeak NG produced no audio")
    samples = [value / 32768 for value in struct.unpack(f"<{count}h", frames[: 2 * count])]
    return AudioClip(samples, rate)


TtsFactory = Callable[[Mapping[str, Any]], TtsBackend]
"""Creates a text-to-speech backend from its ``[backend]`` table."""

TTS_BACKENDS: dict[str, TtsFactory] = {"espeak-ng": EspeakNg.from_options}
"""Text-to-speech factories by the ``type`` used in the ``[backend]`` table."""


def create_tts_backend(options: Mapping[str, Any]) -> TtsBackend:
    """Create the text-to-speech backend that a ``[backend]`` table describes."""
    kind = options.get("type")
    factory = TTS_BACKENDS.get(kind) if isinstance(kind, str) else None
    if factory is None:
        raise ConfigError(f"[backend]: 'type' must be one of {', '.join(sorted(TTS_BACKENDS))}")
    return factory(options)
