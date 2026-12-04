"""Opt-in smoke test: a real tiny Whisper model on synthetic audio.

It checks that the Whisper backend, audio decoding and the ``evaluate`` and
``report`` commands work with the real libraries, not the fakes used by the
unit tests. The audio is generated here (tones, silence and noise), so no
recording of a person is involved; the transcripts are meaningless and only
their shape is checked. It needs the ``asr`` extra and downloads
``openai/whisper-tiny`` (about 150 MB) into the Hugging Face cache on the
first run::

    uv sync --extra asr
    uv run pytest -m asr
"""

import json
import math
import random
import struct
import wave
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr.audio import read_audio
from thai_codeswitch_asr.backends import AudioClip, create_backend
from thai_codeswitch_asr.backends.whisper import WhisperBackend
from thai_codeswitch_asr.cli import main

pytestmark = pytest.mark.asr

MODEL = "openai/whisper-tiny"
REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
CONFIG = f"""\
name = "whisper-tiny-smoke"
batch_size = 2

[backend]
type = "whisper"
model = "{MODEL}"
revision = "{REVISION}"
max_new_tokens = 24
"""


def tone(frequency: float, seconds: float, rate: int, volume: float = 0.3) -> list[float]:
    return [
        volume * math.sin(2 * math.pi * frequency * n / rate) for n in range(int(seconds * rate))
    ]


def write_wav(path: Path, channels: list[list[float]], rate: int) -> None:
    """Write 16-bit PCM with the standard library only."""
    with wave.open(str(path), "wb") as file:
        file.setnchannels(len(channels))
        file.setsampwidth(2)
        file.setframerate(rate)
        frames = bytearray()
        for samples in zip(*channels, strict=True):
            frames += b"".join(struct.pack("<h", round(value * 32767)) for value in samples)
        file.writeframes(bytes(frames))


@pytest.fixture(scope="module", autouse=True)
def asr_libraries() -> None:
    """Skip, rather than fail, where the asr extra is not installed."""
    for module in ("torch", "transformers", "soundfile", "soxr"):
        pytest.importorskip(module)


@pytest.fixture(scope="module")
def release(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A synthetic release: clips at 16 and 8 kHz, mono and stereo, WAV and FLAC, one over 30 s."""
    root = tmp_path_factory.mktemp("release")
    audio = root / "audio"
    audio.mkdir()
    write_wav(audio / "tone.wav", [tone(440, 1.5, 16_000)], 16_000)
    write_wav(audio / "stereo-8k.wav", [tone(300, 1.0, 8_000), tone(500, 1.0, 8_000)], 8_000)
    soundfile = pytest.importorskip("soundfile")
    soundfile.write(audio / "silence.flac", [0.0] * 16_000, 16_000)
    noise = random.Random(0)
    long_clip = tone(250, 2.0, 16_000) + [noise.uniform(-0.01, 0.01) for _ in range(29 * 16_000)]
    write_wav(audio / "long.wav", [long_clip], 16_000)

    texts = {
        "tone": "เดี๋ยว deploy ขึ้น production ก่อน",
        "stereo-8k": "ประชุม 9 โมง",
        "silence": "review PR แล้ว merge",
        "long": "ไปกินข้าว",
    }
    extensions = {"silence": "flac"}
    records = [
        {
            "id": name,
            "audio": f"audio/{name}.{extensions.get(name, 'wav')}",
            "text": text,
            "speaker_id": "spk_5a0e",
            "split": "validation",
            "source": "synthetic",
        }
        for name, text in texts.items()
    ]
    lines = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    (root / "manifest.jsonl").write_text(lines, encoding="utf-8", newline="\n")
    return root


@pytest.fixture(scope="module")
def backend() -> WhisperBackend:
    created = create_backend(
        {"type": "whisper", "model": MODEL, "revision": REVISION, "max_new_tokens": 24}
    )
    assert isinstance(created, WhisperBackend)
    return created


@pytest.fixture(scope="module")
def clips(release: Path) -> dict[str, AudioClip]:
    return {path.stem: read_audio(path) for path in sorted((release / "audio").iterdir())}


@pytest.fixture(scope="module")
def evaluated(release: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("run")
    config = folder / "whisper-tiny-smoke.toml"
    config.write_text(CONFIG, encoding="utf-8")
    output = folder / "outputs"
    arguments = ["evaluate", str(config), "--dataset", str(release), "--split", "validation"]
    assert main([*arguments, "--output-dir", str(output)]) == 0
    return output


class TestAudio:
    def test_decodes_mixes_and_resamples(self, clips: dict[str, AudioClip]) -> None:
        assert {name: clip.sampling_rate for name, clip in clips.items()} == dict.fromkeys(
            ["long", "silence", "stereo-8k", "tone"], 16_000
        )
        assert len(clips["stereo-8k"].samples) == 16_000
        assert clips["stereo-8k"].samples.ndim == 1
        assert str(clips["tone"].samples.dtype) == "float32"
        assert clips["silence"].duration_seconds == 1.0
        assert clips["long"].duration_seconds == 31.0


class TestWhisperBackend:
    def test_describes_the_exact_model(self, backend: WhisperBackend) -> None:
        description: dict[str, Any] = backend.describe()
        assert description["resolved_revision"] == REVISION
        assert description["device"] == "cpu"
        assert set(description["packages"]) == {"torch", "transformers"}

    def test_transcripts_do_not_depend_on_the_batch(
        self, backend: WhisperBackend, clips: dict[str, AudioClip]
    ) -> None:
        order = ["tone", "long", "silence", "stereo-8k"]
        together = backend.transcribe([clips[name] for name in order])
        alone = [backend.transcribe([clips[name]])[0] for name in order]
        assert together == alone
        assert all(isinstance(text, str) for text in together)


class TestCommands:
    def test_evaluate_writes_reproducible_results(self, evaluated: Path, release: Path) -> None:
        lines = (evaluated / "hypotheses.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["id"] for line in lines] == [
            "tone",
            "stereo-8k",
            "silence",
            "long",
        ]
        document = json.loads((evaluated / "results.json").read_text(encoding="utf-8"))
        metadata = document["metadata"]
        assert metadata["backend"]["model"] == MODEL
        assert metadata["backend"]["resolved_revision"] == REVISION
        assert metadata["dataset"]["split"] == "validation"
        assert metadata["runtime"]["audio_seconds"] == pytest.approx(34.5)
        assert metadata["runtime"]["real_time_factor"] > 0
        assert document["overall"]["utterances"] == 4
        assert (evaluated / "report.md").read_text(encoding="utf-8").startswith("# Evaluation")

    def test_report_compares_the_run(
        self, evaluated: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        capsys.readouterr()
        assert main(["report", str(evaluated / "results.json")]) == 0
        output = capsys.readouterr().out
        assert "| whisper-tiny-smoke | openai/whisper-tiny | 4 |" in output
