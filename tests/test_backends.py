from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from thai_codeswitch_asr.backends import BACKENDS, AsrBackend, AudioClip, create_backend
from thai_codeswitch_asr.config import ConfigError


class EchoBackend:
    """Returns the length of each clip in samples."""

    def __init__(self, options: Mapping[str, Any], seed: int) -> None:
        self.options = options
        self.seed = seed

    def describe(self) -> dict[str, Any]:
        return {"type": "echo", "seed": self.seed}

    def transcribe(self, clips: Sequence[AudioClip]) -> list[str]:
        return [str(len(clip.samples)) for clip in clips]


class TestAudioClip:
    def test_duration(self) -> None:
        assert AudioClip([0.0] * 24_000, sampling_rate=16_000).duration_seconds == 1.5

    def test_empty_clip(self) -> None:
        assert AudioClip([], sampling_rate=16_000).duration_seconds == 0.0


class TestCreateBackend:
    def test_creates_a_registered_backend_with_the_seed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(BACKENDS, "echo", EchoBackend)
        backend: AsrBackend = create_backend({"type": "echo", "x": 1}, seed=7)
        assert isinstance(backend, EchoBackend)
        assert backend.options == {"type": "echo", "x": 1}
        assert backend.describe() == {"type": "echo", "seed": 7}
        assert backend.transcribe([AudioClip([0.0, 0.0], 16_000)]) == ["2"]

    def test_seed_defaults_to_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(BACKENDS, "echo", EchoBackend)
        assert create_backend({"type": "echo"}).describe()["seed"] == 0

    @pytest.mark.parametrize("kind", ["nope", None, 3])
    def test_rejects_unknown_types(self, monkeypatch: pytest.MonkeyPatch, kind: object) -> None:
        monkeypatch.setitem(BACKENDS, "echo", EchoBackend)
        with pytest.raises(ConfigError, match=r"\[backend\]: 'type' must be one of .*echo"):
            create_backend({"type": kind})
