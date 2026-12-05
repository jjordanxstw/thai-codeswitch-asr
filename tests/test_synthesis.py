import json
import sys
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr import __version__
from thai_codeswitch_asr.backends import AudioClip
from thai_codeswitch_asr.config import ConfigError
from thai_codeswitch_asr.manifest import validate_dataset
from thai_codeswitch_asr.prompts import Prompt
from thai_codeswitch_asr.synthesis import (
    SynthesisConfig,
    SynthesisError,
    load_synthesis_config,
    parse_synthesis_config,
    speaker_id,
    synthesize_release,
    write_flac,
)
from thai_codeswitch_asr.tts import EspeakNg

PROMPTS = [
    Prompt("p_0001", "เดี๋ยว deploy ขึ้น production ก่อน"),
    Prompt("p_0002", "ประชุม 9 โมง"),
    Prompt("p_0003", "ไปกินข้าวกันไหม"),
]


class FakeTts:
    """Returns one second of audio per word; remembers what it read."""

    def __init__(self) -> None:
        self.read: list[tuple[str, dict[str, Any]]] = []

    def describe(self) -> dict[str, Any]:
        return {"type": "fake", "voice": "th", "version": "1.0"}

    def check_speaker(self, options: Mapping[str, Any]) -> dict[str, Any]:
        if "bad" in options:
            raise ConfigError("[[speakers]]: unknown option 'bad'")
        return {"pitch": 50, **options}

    def synthesize(self, text: str, speaker: Mapping[str, Any]) -> AudioClip:
        self.read.append((text, dict(speaker)))
        return AudioClip([0.0] * (8_000 * len(text.split())), 8_000)


def fake_write(path: Path, clip: AudioClip) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"{len(clip.samples)}@{clip.sampling_rate}".encode())


def config(speakers: int = 2, per_prompt: int = 1) -> SynthesisConfig:
    return parse_synthesis_config(
        {
            "name": "fake-th",
            "speakers_per_prompt": per_prompt,
            "backend": {"type": "fake"},
            "speakers": [{"pitch": 40 + 10 * index} for index in range(speakers)],
        }
    )


def records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class TestParseSynthesisConfig:
    def test_reads_backend_and_speakers(self) -> None:
        parsed = config(speakers=3, per_prompt=2)
        assert parsed.name == "fake-th"
        assert parsed.speakers_per_prompt == 2
        assert [dict(speaker) for speaker in parsed.speakers] == [
            {"pitch": 40},
            {"pitch": 50},
            {"pitch": 60},
        ]
        assert parsed.to_dict()["backend"] == {"type": "fake"}

    def test_needs_speakers(self) -> None:
        with pytest.raises(ConfigError, match=r"'speakers' must be one or more \[\[speakers\]\]"):
            parse_synthesis_config({"name": "x", "backend": {"type": "fake"}})

    def test_cannot_ask_for_more_speakers_than_exist(self) -> None:
        with pytest.raises(ConfigError, match="'speakers_per_prompt' must be at most 2"):
            config(speakers=2, per_prompt=3)

    def test_shipped_configs_are_valid(self) -> None:
        folder = Path(__file__).resolve().parents[1] / "configs" / "synthesis"
        paths = sorted(folder.glob("*.toml"))
        assert paths
        for path in paths:
            loaded = load_synthesis_config(path)
            assert loaded.name == path.stem
            assert loaded.backend["type"] == "espeak-ng"
            voices = [EspeakNg.check_speaker(speaker) for speaker in loaded.speakers]
            assert len({json.dumps(voice, sort_keys=True) for voice in voices}) == len(voices)


class TestLoadSynthesisConfig:
    def test_records_path_and_hash(self, tmp_path: Path) -> None:
        path = tmp_path / "s.toml"
        path.write_bytes(b'name = "s"\n[backend]\ntype = "fake"\n[[speakers]]\npitch = 1\n')
        loaded = load_synthesis_config(path)
        assert loaded.path == path
        assert loaded.sha256 is not None
        assert len(loaded.sha256) == 64

    def test_invalid_toml(self, tmp_path: Path) -> None:
        path = tmp_path / "s.toml"
        path.write_text("name = ", encoding="utf-8")
        with pytest.raises(ConfigError, match="not a valid UTF-8 TOML file"):
            load_synthesis_config(path)

    def test_invalid_settings_name_the_file(self, tmp_path: Path) -> None:
        path = tmp_path / "s.toml"
        path.write_text('name = "s"\n', encoding="utf-8")
        with pytest.raises(ConfigError, match=r"s\.toml: config: 'backend' is required"):
            load_synthesis_config(path)


class TestSpeakerId:
    def test_is_stable_and_valid(self) -> None:
        first = speaker_id({"type": "espeak-ng", "voice": "th"}, {"variant": "m1"})
        assert first == speaker_id(
            {"type": "espeak-ng", "voice": "th", "version": "2"}, {"variant": "m1"}
        )
        assert first.startswith("spk_")
        assert len(first) == 16

    def test_differs_per_voice(self) -> None:
        engine = {"type": "espeak-ng", "voice": "th"}
        assert speaker_id(engine, {"variant": "m1"}) != speaker_id(engine, {"variant": "f2"})


class TestSynthesizeRelease:
    def test_writes_a_valid_training_release(self, tmp_path: Path) -> None:
        backend = FakeTts()
        output = tmp_path / "release"
        progress: list[tuple[int, int]] = []
        result = synthesize_release(
            config(),
            PROMPTS,
            backend,
            output,
            prompts_info={"path": "prompts.jsonl", "sha256": "ab"},
            write=fake_write,
            progress=lambda done, total: progress.append((done, total)),
        )
        assert (result.utterances, result.speakers, result.audio_seconds) == (3, 2, 9.0)
        assert progress == [(1, 3), (2, 3), (3, 3)]
        manifest = records(output / "manifest.jsonl")
        assert [record["id"] for record in manifest] == ["p_0001-s1", "p_0002-s2", "p_0003-s1"]
        assert {record["source"] for record in manifest} == {"synthetic"}
        assert {record["split"] for record in manifest} == {"train"}
        assert [record["prompt_id"] for record in manifest] == ["p_0001", "p_0002", "p_0003"]
        assert manifest[0]["duration_seconds"] == 5.0
        assert (output / manifest[0]["audio"]).read_bytes() == b"40000@8000"
        assert validate_dataset(output / "manifest.jsonl", output / "speakers.jsonl").ok

    def test_speakers_take_turns(self, tmp_path: Path) -> None:
        backend = FakeTts()
        synthesize_release(
            config(speakers=3, per_prompt=2), PROMPTS, backend, tmp_path / "r", write=fake_write
        )
        pitches = [speaker["pitch"] for _, speaker in backend.read]
        assert pitches == [40, 50, 50, 60, 60, 40]

    def test_describes_the_synthetic_speakers(self, tmp_path: Path) -> None:
        synthesize_release(config(), PROMPTS, FakeTts(), tmp_path / "r", write=fake_write)
        speakers = records(tmp_path / "r" / "speakers.jsonl")
        assert speakers[0] == {
            "speaker_id": speaker_id({"type": "fake", "voice": "th"}, {"pitch": 40}),
            "device": "text-to-speech: type fake, voice th, pitch 40",
            "environment": "synthetic",
        }

    def test_records_provenance(self, tmp_path: Path) -> None:
        synthesize_release(
            config(),
            PROMPTS,
            FakeTts(),
            tmp_path / "r",
            prompts_info={"sha256": "ab"},
            write=fake_write,
        )
        provenance = json.loads((tmp_path / "r" / "synthesis.json").read_text(encoding="utf-8"))
        assert (provenance["command"], provenance["version"]) == ("synthesize", __version__)
        assert provenance["engine"] == {"type": "fake", "voice": "th", "version": "1.0"}
        assert provenance["prompts"] == {"sha256": "ab"}
        assert provenance["config"]["values"]["name"] == "fake-th"
        assert len(provenance["speakers"]) == 2
        assert (provenance["utterances"], provenance["audio_seconds"]) == (3, 9.0)

    def test_refuses_a_folder_that_is_not_empty(self, tmp_path: Path) -> None:
        (tmp_path / "old.txt").write_text("x", encoding="utf-8")
        with pytest.raises(SynthesisError, match="is not empty"):
            synthesize_release(config(), PROMPTS, FakeTts(), tmp_path, write=fake_write)

    def test_an_empty_existing_folder_is_fine(self, tmp_path: Path) -> None:
        result = synthesize_release(config(), PROMPTS[:1], FakeTts(), tmp_path, write=fake_write)
        assert result.utterances == 1

    def test_needs_prompts(self, tmp_path: Path) -> None:
        with pytest.raises(SynthesisError, match="no prompts"):
            synthesize_release(config(), [], FakeTts(), tmp_path / "r", write=fake_write)

    def test_rejects_duplicate_voices(self, tmp_path: Path) -> None:
        duplicated = parse_synthesis_config(
            {"name": "x", "backend": {"type": "fake"}, "speakers": [{"pitch": 1}, {"pitch": 1}]}
        )
        with pytest.raises(SynthesisError, match="describe the same voice"):
            synthesize_release(duplicated, PROMPTS, FakeTts(), tmp_path / "r", write=fake_write)

    def test_checks_speakers_before_synthesizing(self, tmp_path: Path) -> None:
        bad = parse_synthesis_config(
            {"name": "x", "backend": {"type": "fake"}, "speakers": [{"bad": 1}]}
        )
        backend = FakeTts()
        with pytest.raises(ConfigError, match="unknown option 'bad'"):
            synthesize_release(bad, PROMPTS, backend, tmp_path / "r", write=fake_write)
        assert backend.read == []

    def test_rejects_ids_that_get_too_long(self, tmp_path: Path) -> None:
        long_prompt = Prompt("p" * 62, "ไป")
        with pytest.raises(SynthesisError, match="longer than 64 characters"):
            synthesize_release(config(), [long_prompt], FakeTts(), tmp_path / "r", write=fake_write)

    def test_invalid_release_is_reported(self, tmp_path: Path) -> None:
        # Text that breaks the transcription conventions fails validation.
        prompts = [Prompt("p_0001", "โต 50% เลย")]
        with pytest.raises(SynthesisError, match="symbol read aloud"):
            synthesize_release(config(), prompts, FakeTts(), tmp_path / "r", write=fake_write)


class TestWriteFlac:
    def test_writes_16_bit_flac(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[Path, Any, int, dict[str, Any]]] = []
        module = types.ModuleType("soundfile")

        def write(path: Path, samples: Any, rate: int, **kwargs: Any) -> None:
            calls.append((path, samples, rate, kwargs))

        module.write = write  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "soundfile", module)
        path = tmp_path / "audio" / "spk_aaaa" / "u.flac"
        write_flac(path, AudioClip([0.5], 22_050))
        assert calls == [(path, [0.5], 22_050, {"subtype": "PCM_16", "format": "FLAC"})]
        assert path.parent.is_dir()

    def test_explains_how_to_install_the_extra(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "soundfile", None)
        with pytest.raises(ImportError, match="needs the 'tts' extra"):
            write_flac(tmp_path / "u.flac", AudioClip([0.0], 16_000))
