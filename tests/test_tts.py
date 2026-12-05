"""Unit tests for the text-to-speech backends, with a fake eSpeak NG program.

The real program is exercised by the opt-in smoke test (``pytest -m tts``).
"""

import shutil
import struct
import subprocess
import types
import wave
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr.backends import AudioClip
from thai_codeswitch_asr.config import ConfigError
from thai_codeswitch_asr.tts import TTS_BACKENDS, EspeakNg, TtsError, create_tts_backend


def write_wav(path: Path, samples: list[int], *, channels: int = 1, width: int = 2) -> None:
    with wave.open(str(path), "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(width)
        file.setframerate(22_050)
        file.writeframes(b"".join(struct.pack("<h", value) for value in samples))


@pytest.fixture
def espeak(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """A fake espeak-ng: records each call and writes a short WAV file for -w."""
    state = types.SimpleNamespace(
        calls=[], texts=[], samples=[0, 16384, -32768], fail=None, wav=write_wav
    )

    def run(arguments: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        state.calls.append(arguments)
        if state.fail is not None:
            raise state.fail
        if "--version" in arguments:
            return subprocess.CompletedProcess(
                arguments, 0, stdout="eSpeak NG text-to-speech: 1.52.0  Data at: /x\n"
            )
        state.texts.append(Path(arguments[arguments.index("-f") + 1]).read_text(encoding="utf-8"))
        state.wav(Path(arguments[arguments.index("-w") + 1]), state.samples)
        return subprocess.CompletedProcess(arguments, 0, stdout="")

    monkeypatch.setattr(shutil, "which", lambda program: f"/usr/bin/{program}")
    monkeypatch.setattr(subprocess, "run", run)
    return state


class TestEspeakNg:
    def test_finds_the_program_and_its_version(self, espeak: types.SimpleNamespace) -> None:
        backend = EspeakNg()
        assert backend.program == "/usr/bin/espeak-ng"
        assert backend.version == "1.52.0"
        assert espeak.calls == [["/usr/bin/espeak-ng", "--version"]]

    def test_describes_engine_voice_and_license(self, espeak: types.SimpleNamespace) -> None:
        description = EspeakNg(voice="th").describe()
        assert description["type"] == "espeak-ng"
        assert (description["version"], description["voice"]) == ("1.52.0", "th")
        assert "GPL-3.0-or-later" in description["license"]

    def test_unusual_version_output_is_kept(
        self, espeak: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def run(arguments: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(arguments, 0, stdout=" development build \n")

        monkeypatch.setattr(subprocess, "run", run)
        assert EspeakNg().version == "development build"

    def test_missing_program_explains_how_to_install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(shutil, "which", lambda program: None)
        with pytest.raises(TtsError, match="'espeak-ng' was not found; install eSpeak NG"):
            EspeakNg()

    def test_synthesizes_text_with_the_speaker_settings(
        self, espeak: types.SimpleNamespace
    ) -> None:
        backend = EspeakNg(voice="th")
        clip = backend.synthesize(
            "เดี๋ยว deploy ขึ้น production", {"variant": "f2", "rate": 160, "pitch": 40}
        )
        assert clip == AudioClip([0.0, 0.5, -1.0], 22_050)
        call = espeak.calls[-1]
        assert call[:9] == ["/usr/bin/espeak-ng", "-b", "1", "-v", "th+f2", "-s", "160", "-p", "40"]
        assert espeak.texts == ["เดี๋ยว deploy ขึ้น production"]

    def test_text_is_passed_in_a_file_so_options_cannot_be_injected(
        self, espeak: types.SimpleNamespace
    ) -> None:
        EspeakNg().synthesize("--help", EspeakNg.check_speaker({}))
        assert "--help" not in espeak.calls[-1]
        assert espeak.texts == ["--help"]

    def test_program_failure(self, espeak: types.SimpleNamespace) -> None:
        backend = EspeakNg()
        espeak.fail = subprocess.CalledProcessError(1, "espeak-ng", stderr="unknown voice\n")
        with pytest.raises(TtsError, match="eSpeak NG failed: unknown voice"):
            backend.synthesize("ไป", EspeakNg.check_speaker({}))

    def test_program_that_cannot_start(self, espeak: types.SimpleNamespace) -> None:
        espeak.fail = PermissionError("denied")
        with pytest.raises(TtsError, match="eSpeak NG failed: denied"):
            EspeakNg()

    def test_rejects_audio_that_is_not_16_bit_mono(self, espeak: types.SimpleNamespace) -> None:
        espeak.samples = [1, 2]
        espeak.wav = lambda path, samples: write_wav(path, samples, channels=2)
        with pytest.raises(TtsError, match="expected 16-bit mono audio, got 2 channels of 16 bits"):
            EspeakNg().synthesize("ไป", EspeakNg.check_speaker({}))

    def test_rejects_empty_audio(self, espeak: types.SimpleNamespace) -> None:
        espeak.samples = []
        with pytest.raises(TtsError, match="produced no audio"):
            EspeakNg().synthesize("ไป", EspeakNg.check_speaker({}))

    def test_rejects_a_missing_or_broken_file(self, espeak: types.SimpleNamespace) -> None:
        espeak.wav = lambda path, samples: path.write_bytes(b"RIFF")
        with pytest.raises(TtsError, match="wrote no readable audio"):
            EspeakNg().synthesize("ไป", EspeakNg.check_speaker({}))


class TestCheckSpeaker:
    def test_defaults(self) -> None:
        assert EspeakNg.check_speaker({}) == {"variant": "m1", "rate": 175, "pitch": 50}

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"variant": "F2"}, "'variant' must be lower-case letters and digits"),
            ({"rate": 79}, "'rate' must be at least 80"),
            ({"rate": 451}, "'rate' must be at most 450"),
            ({"pitch": 100}, "'pitch' must be at most 99"),
            ({"volume": 3}, "unknown option 'volume'"),
        ],
    )
    def test_rejects_invalid_options(self, options: dict[str, Any], message: str) -> None:
        with pytest.raises(ConfigError, match=message):
            EspeakNg.check_speaker(options)


class TestCreateTtsBackend:
    def test_creates_espeak_ng_from_a_table(self, espeak: types.SimpleNamespace) -> None:
        backend = create_tts_backend({"type": "espeak-ng", "voice": "th", "program": "espeak"})
        assert isinstance(backend, EspeakNg)
        assert backend.program == "/usr/bin/espeak"

    def test_rejects_unknown_options(self, espeak: types.SimpleNamespace) -> None:
        with pytest.raises(ConfigError, match="unknown option 'speed'"):
            create_tts_backend({"type": "espeak-ng", "speed": 2})

    def test_registry_can_be_extended(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def factory(options: Mapping[str, Any]) -> Any:
            return ("fake", dict(options))

        monkeypatch.setitem(TTS_BACKENDS, "fake", factory)
        backend: Any = create_tts_backend({"type": "fake"})
        assert backend == ("fake", {"type": "fake"})

    @pytest.mark.parametrize("kind", ["piper", None])
    def test_rejects_unknown_types(self, kind: object) -> None:
        with pytest.raises(ConfigError, match="'type' must be one of espeak-ng"):
            create_tts_backend({"type": kind})
