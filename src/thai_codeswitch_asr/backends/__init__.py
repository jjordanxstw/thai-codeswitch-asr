"""Speech recognition backends: the models the evaluation harness can run.

A backend turns audio clips into text. It sees only the audio, never the
reference transcript or the utterance ID. It also describes itself (the
model, its exact revision, the decoding options and the library versions),
so every result can be traced back to what produced it (ADR 0007).

Backends are created from the ``[backend]`` table of a run config by
:func:`create_backend`. A backend's heavy dependencies are imported only
when it is created, so this module works without them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from thai_codeswitch_asr.config import ConfigError

__all__ = ["BACKENDS", "AsrBackend", "AudioClip", "BackendFactory", "create_backend"]


@dataclass(frozen=True, slots=True)
class AudioClip:
    """Decoded mono audio.

    ``samples`` is a one-dimensional sequence of floats between -1 and 1,
    such as a NumPy array or a list.

    >>> AudioClip([0.0] * 8000, sampling_rate=16000).duration_seconds
    0.5
    """

    samples: Any
    sampling_rate: int

    @property
    def duration_seconds(self) -> float:
        """Length of the clip in seconds."""
        return len(self.samples) / self.sampling_rate


class AsrBackend(Protocol):
    """What the evaluation harness needs from a speech recognition model."""

    def describe(self) -> dict[str, Any]:
        """Return a JSON-serializable description of the backend.

        It must include the backend ``type``, and for a model the model ID,
        the requested and resolved revisions, every decoding option and the
        versions of the libraries that run it.
        """
        ...

    def transcribe(self, clips: Sequence[AudioClip]) -> list[str]:
        """Return one transcript per clip, in the same order.

        The clips are 16 kHz mono. The result for a clip must not depend on
        the other clips passed with it.
        """
        ...


BackendFactory = Callable[[Mapping[str, Any], int], AsrBackend]
"""Creates a backend from its config table and a random seed."""


def _create_whisper(options: Mapping[str, Any], seed: int) -> AsrBackend:
    from thai_codeswitch_asr.backends.whisper import WhisperBackend

    return WhisperBackend.from_options(options, seed=seed)


BACKENDS: dict[str, BackendFactory] = {"whisper": _create_whisper}
"""Backend factories by the ``type`` used in the ``[backend]`` table."""


def create_backend(options: Mapping[str, Any], *, seed: int = 0) -> AsrBackend:
    """Create the backend that a ``[backend]`` config table describes.

    Raises :class:`~thai_codeswitch_asr.config.ConfigError` if the type is
    unknown or an option is invalid.
    """
    kind = options.get("type")
    factory = BACKENDS.get(kind) if isinstance(kind, str) else None
    if factory is None:
        raise ConfigError(f"[backend]: 'type' must be one of {', '.join(sorted(BACKENDS))}")
    return factory(options, seed)
