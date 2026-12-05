"""Opt-in smoke test: synthetic speech with the real eSpeak NG program.

It synthesizes a few prompts with the shipped synthesis config and checks
that the release validates and its audio decodes. It needs eSpeak NG on the
PATH and the ``tts`` extra::

    sudo apt install espeak-ng      # or: brew install espeak-ng
    uv sync --extra tts
    uv run pytest -m tts
"""

import json
import shutil
from pathlib import Path

import pytest

from thai_codeswitch_asr.cli import main
from thai_codeswitch_asr.manifest import validate_dataset

pytestmark = pytest.mark.tts

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "synthesis" / "espeak-ng-th.toml"
PROMPTS = [
    {"id": "p_0001", "text": "เดี๋ยว deploy ขึ้น production ก่อน แล้วค่อย review PR นะ"},
    {"id": "p_0002", "text": "พรุ่งนี้ประชุม 9 โมง อย่าลืมเปิด Zoom"},
    {"id": "p_0003", "text": "ไปกินข้าวกันไหม"},
]


@pytest.fixture(scope="module", autouse=True)
def tts_tools() -> None:
    """Skip, rather than fail, where eSpeak NG or the tts extra is missing."""
    pytest.importorskip("soundfile")
    if shutil.which("espeak-ng") is None:
        pytest.skip("eSpeak NG is not installed")


@pytest.fixture(scope="module")
def release(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("tts")
    prompts = folder / "prompts.jsonl"
    prompts.write_text(
        "".join(json.dumps(prompt, ensure_ascii=False) + "\n" for prompt in PROMPTS),
        encoding="utf-8",
    )
    output = folder / "release"
    assert main(["synthesize", str(CONFIG), str(prompts), "--output-dir", str(output)]) == 0
    return output


def test_release_is_valid_training_speech(release: Path) -> None:
    result = validate_dataset(release / "manifest.jsonl", release / "speakers.jsonl")
    assert result.ok, result.issues
    assert len(result.utterances) == 6  # two speakers per prompt
    assert {utterance.split.value for utterance in result.utterances} == {"train"}
    assert {utterance.source.value for utterance in result.utterances} == {"synthetic"}


def test_audio_is_speech_length_flac(release: Path) -> None:
    import soundfile

    for utterance in validate_dataset(release / "manifest.jsonl").utterances:
        info = soundfile.info(release / utterance.audio)
        assert info.format == "FLAC"
        assert info.channels == 1
        assert 0.5 < info.duration < 15
        assert utterance.duration_seconds == pytest.approx(info.duration, abs=0.01)


def test_provenance_names_the_engine(release: Path) -> None:
    provenance = json.loads((release / "synthesis.json").read_text(encoding="utf-8"))
    assert provenance["engine"]["type"] == "espeak-ng"
    assert provenance["engine"]["version"][0].isdigit()
    assert "GPL-3.0-or-later" in provenance["engine"]["license"]
