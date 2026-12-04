import sys
import types
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr.audio import AudioError, read_audio


class FakeFrames:
    """Stands in for the (frames, channels) array that soundfile returns."""

    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = rows
        self.mean_arguments: dict[str, Any] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def mean(self, **kwargs: Any) -> list[float]:
        self.mean_arguments = kwargs
        return [sum(row) / len(row) for row in self.rows]


@pytest.fixture
def fake_libraries(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    state = types.SimpleNamespace(frames=FakeFrames([[0.5]]), rate=16_000, reads=[], resamples=[])

    def read(path: Path, **kwargs: Any) -> tuple[FakeFrames, int]:
        state.reads.append((path, kwargs))
        if path.name == "corrupt.flac":
            raise RuntimeError("Format not recognised.")
        return state.frames, state.rate

    def resample(samples: list[float], in_rate: int, out_rate: int, quality: str) -> list[float]:
        state.resamples.append((in_rate, out_rate, quality))
        return samples[:: in_rate // out_rate] if in_rate > out_rate else samples * 2

    soundfile = types.ModuleType("soundfile")
    soundfile.read = read  # type: ignore[attr-defined]
    soxr = types.ModuleType("soxr")
    soxr.resample = resample  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "soundfile", soundfile)
    monkeypatch.setitem(sys.modules, "soxr", soxr)
    return state


@pytest.fixture
def audio_file(tmp_path: Path) -> Path:
    path = tmp_path / "utt_0001.flac"
    path.write_bytes(b"fLaC")
    return path


class TestReadAudio:
    def test_reads_mono_audio_as_float32(
        self, fake_libraries: types.SimpleNamespace, audio_file: Path
    ) -> None:
        fake_libraries.frames = FakeFrames([[0.25], [-0.5]])
        clip = read_audio(audio_file)
        assert clip.samples == [0.25, -0.5]
        assert clip.sampling_rate == 16_000
        assert fake_libraries.reads == [(audio_file, {"dtype": "float32", "always_2d": True})]
        assert fake_libraries.frames.mean_arguments == {"axis": 1, "dtype": "float32"}
        assert fake_libraries.resamples == []

    def test_averages_channels(
        self, fake_libraries: types.SimpleNamespace, audio_file: Path
    ) -> None:
        fake_libraries.frames = FakeFrames([[1.0, 0.0], [0.5, 0.5]])
        assert read_audio(audio_file).samples == [0.5, 0.5]

    def test_resamples_other_rates(
        self, fake_libraries: types.SimpleNamespace, audio_file: Path
    ) -> None:
        fake_libraries.frames = FakeFrames([[0.1], [0.2], [0.3], [0.4]])
        fake_libraries.rate = 48_000
        clip = read_audio(audio_file)
        assert fake_libraries.resamples == [(48_000, 16_000, "HQ")]
        assert clip.sampling_rate == 16_000
        assert clip.samples == pytest.approx([0.1, 0.4])

    def test_target_rate_can_be_chosen(
        self, fake_libraries: types.SimpleNamespace, audio_file: Path
    ) -> None:
        clip = read_audio(audio_file, sampling_rate=8_000)
        assert fake_libraries.resamples == [(16_000, 8_000, "HQ")]
        assert clip.sampling_rate == 8_000

    def test_missing_file(self, fake_libraries: types.SimpleNamespace, tmp_path: Path) -> None:
        with pytest.raises(AudioError, match=r"absent\.wav: no such audio file"):
            read_audio(tmp_path / "absent.wav")
        assert fake_libraries.reads == []

    def test_undecodable_file(self, fake_libraries: types.SimpleNamespace, tmp_path: Path) -> None:
        path = tmp_path / "corrupt.flac"
        path.write_bytes(b"not audio")
        with pytest.raises(AudioError, match=r"corrupt\.flac: cannot decode audio: Format not"):
            read_audio(path)

    def test_empty_file(self, fake_libraries: types.SimpleNamespace, audio_file: Path) -> None:
        fake_libraries.frames = FakeFrames([])
        with pytest.raises(AudioError, match="holds no audio samples"):
            read_audio(audio_file)

    @pytest.mark.parametrize("missing", ["soundfile", "soxr"])
    def test_explains_how_to_install_the_extra(
        self,
        fake_libraries: types.SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
        audio_file: Path,
        missing: str,
    ) -> None:
        monkeypatch.setitem(sys.modules, missing, None)
        with pytest.raises(ImportError, match="needs the 'asr' extra"):
            read_audio(audio_file)
