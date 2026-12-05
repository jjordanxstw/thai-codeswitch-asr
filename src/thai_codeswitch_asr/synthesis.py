"""Turn prompt sentences into a synthetic training release.

A synthesis config names a text-to-speech backend and one or more synthetic
speakers (``docs/synthetic-speech.md``)::

    name = "espeak-ng-th"
    speakers_per_prompt = 1

    [backend]
    type = "espeak-ng"
    voice = "th"

    [[speakers]]
    variant = "m1"
    rate = 160

:func:`synthesize_release` reads every prompt with ``speakers_per_prompt``
speakers, taking turns so every speaker reads about the same number of
prompts, and writes a release folder in the manifest format
(``docs/dataset-format.md``): ``manifest.jsonl``, ``speakers.jsonl``,
``audio/`` and ``synthesis.json`` with the provenance of the audio. Every
utterance is marked ``"source": "synthetic"`` and goes to the train split;
the result is validated before it is returned (ADR 0009).
"""

from __future__ import annotations

import hashlib
import json
import platform
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

from thai_codeswitch_asr import __version__
from thai_codeswitch_asr.backends import AudioClip
from thai_codeswitch_asr.config import ConfigError, Options
from thai_codeswitch_asr.evaluate import git_state
from thai_codeswitch_asr.loader import DatasetError
from thai_codeswitch_asr.manifest import Source, Split, validate_dataset
from thai_codeswitch_asr.prompts import Prompt
from thai_codeswitch_asr.tts import TtsBackend

__all__ = [
    "SynthesisConfig",
    "SynthesisError",
    "SynthesisResult",
    "load_synthesis_config",
    "parse_synthesis_config",
    "speaker_id",
    "synthesize_release",
    "write_flac",
]

AudioWriter = Callable[[Path, AudioClip], None]
"""Writes a clip to an audio file, such as :func:`write_flac`."""
Progress = Callable[[int, int], None]
"""Called after each utterance with the number done and the total."""


class SynthesisError(Exception):
    """Synthesis cannot run or produced an invalid release."""


@dataclass(frozen=True)
class SynthesisConfig:
    """How to synthesize prompts: a backend and its synthetic speakers."""

    name: str
    backend: Mapping[str, Any]
    """The ``[backend]`` table, including its ``type``."""
    speakers: tuple[Mapping[str, Any], ...]
    """One table of backend-specific options per synthetic speaker."""
    speakers_per_prompt: int = 1
    path: Path | None = field(default=None, compare=False)
    sha256: str | None = field(default=None, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as a JSON-serializable dictionary."""
        return {
            "name": self.name,
            "speakers_per_prompt": self.speakers_per_prompt,
            "backend": dict(self.backend),
            "speakers": [dict(speaker) for speaker in self.speakers],
        }


def parse_synthesis_config(table: Mapping[str, Any]) -> SynthesisConfig:
    """Validate the top level of a synthesis config.

    The backend checks its own table and the speakers when it is created.
    """
    options = Options(table, "config")
    name = options.string("name")
    backend = options.table("backend")
    speakers = options.tables("speakers")
    per_prompt = options.integer("speakers_per_prompt", default=1, minimum=1, maximum=len(speakers))
    options.finish()
    return SynthesisConfig(
        name=name,
        backend=MappingProxyType(backend),
        speakers=tuple(MappingProxyType(speaker) for speaker in speakers),
        speakers_per_prompt=per_prompt,
    )


def load_synthesis_config(path: Path) -> SynthesisConfig:
    """Read and validate a synthesis config file (UTF-8 TOML)."""
    data = path.read_bytes()
    try:
        config = parse_synthesis_config(tomllib.loads(data.decode("utf-8")))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"{path}: not a valid UTF-8 TOML file: {error}") from error
    except ConfigError as error:
        raise ConfigError(f"{path}: {error}") from error
    return replace(config, path=path, sha256=hashlib.sha256(data).hexdigest())


def speaker_id(engine: Mapping[str, Any], options: Mapping[str, Any]) -> str:
    """Return a stable speaker ID for a synthetic voice.

    It is derived from the engine and the speaker options, so the same voice
    gets the same ID in every release. Synthetic voices belong to no person.

    >>> speaker_id({"type": "espeak-ng", "voice": "th"}, {"variant": "m1"})
    'spk_93e8f3f2f5af'
    """
    voice = {
        "type": engine.get("type"),
        "voice": engine.get("voice"),
        "speaker": dict(options),
    }
    digest = hashlib.sha256(json.dumps(voice, sort_keys=True).encode("utf-8")).hexdigest()
    return f"spk_{digest[:12]}"


def write_flac(path: Path, clip: AudioClip) -> None:
    """Write a clip as 16-bit FLAC. Needs the optional ``tts`` extra."""
    try:
        import soundfile
    except ImportError as error:
        raise ImportError(
            "writing synthetic speech needs the 'tts' extra: "
            "uv sync --extra tts, or pip install 'thai-codeswitch-asr[tts]'"
        ) from error
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(path, clip.samples, clip.sampling_rate, subtype="PCM_16", format="FLAC")


@dataclass(frozen=True, slots=True)
class SynthesisResult:
    """What :func:`synthesize_release` wrote."""

    directory: Path
    utterances: int
    speakers: int
    audio_seconds: float


def _describe_voice(engine: Mapping[str, Any], voice: Mapping[str, Any]) -> str:
    settings = {key: engine[key] for key in ("type", "voice") if key in engine} | dict(voice)
    return ", ".join(f"{key} {value}" for key, value in settings.items())


def _jsonl(records: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


def synthesize_release(
    config: SynthesisConfig,
    prompts: Sequence[Prompt],
    backend: TtsBackend,
    output_dir: Path,
    *,
    prompts_info: Mapping[str, Any] | None = None,
    write: AudioWriter = write_flac,
    progress: Progress | None = None,
) -> SynthesisResult:
    """Synthesize every prompt and write a validated training release.

    ``prompts_info`` (for example the prompts file and its hash) is stored
    in ``synthesis.json``. Raises :class:`SynthesisError` if ``output_dir``
    is not empty, an utterance ID would be too long or the written release
    does not validate.
    """
    if not prompts:
        raise SynthesisError("there are no prompts to synthesize")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SynthesisError(f"{output_dir} is not empty; choose a new folder")
    engine = backend.describe()
    voices = [backend.check_speaker(options) for options in config.speakers]
    ids = [speaker_id(engine, voice) for voice in voices]
    if len(set(ids)) != len(ids):
        raise SynthesisError("two [[speakers]] tables describe the same voice")
    records: list[dict[str, Any]] = []
    total = len(prompts) * config.speakers_per_prompt
    audio_seconds = 0.0
    for index, prompt in enumerate(prompts):
        for turn in range(config.speakers_per_prompt):
            number = (index + turn) % len(voices)
            utterance_id = f"{prompt.id}-s{number + 1}"
            if len(utterance_id) > 64:
                raise SynthesisError(f"utterance ID {utterance_id!r} is longer than 64 characters")
            clip = backend.synthesize(prompt.text, voices[number])
            audio = f"audio/{ids[number]}/{utterance_id}.flac"
            write(output_dir.joinpath(*audio.split("/")), clip)
            audio_seconds += clip.duration_seconds
            records.append(
                {
                    "id": utterance_id,
                    "audio": audio,
                    "text": prompt.text,
                    "speaker_id": ids[number],
                    "split": Split.TRAIN.value,
                    "source": Source.SYNTHETIC.value,
                    "prompt_id": prompt.id,
                    "duration_seconds": round(clip.duration_seconds, 3),
                }
            )
            if progress is not None:
                progress(len(records), total)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "manifest.jsonl"
    speakers = output_dir / "speakers.jsonl"
    manifest.write_text(_jsonl(records), encoding="utf-8", newline="\n")
    speaker_records = [
        {
            "speaker_id": identifier,
            "device": "text-to-speech: " + _describe_voice(engine, voice),
            "environment": "synthetic",
        }
        for identifier, voice in zip(ids, voices, strict=True)
    ]
    speakers.write_text(_jsonl(speaker_records), encoding="utf-8", newline="\n")
    provenance = {
        "tool": "thai-codeswitch-asr",
        "version": __version__,
        "command": "synthesize",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_state(),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "config": {
            "path": None if config.path is None else config.path.as_posix(),
            "sha256": config.sha256,
            "values": config.to_dict(),
        },
        "prompts": dict(prompts_info or {}),
        "engine": engine,
        "speakers": dict(zip(ids, voices, strict=True)),
        "utterances": len(records),
        "audio_seconds": audio_seconds,
    }
    (output_dir / "synthesis.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    result = validate_dataset(manifest, speakers)
    if not result.ok:
        raise SynthesisError(str(DatasetError(result.issues)))
    return SynthesisResult(output_dir, len(records), len(ids), audio_seconds)
