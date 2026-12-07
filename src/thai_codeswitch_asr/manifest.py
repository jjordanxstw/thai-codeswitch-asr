"""Manifest format for dataset releases, and its validation.

A dataset release has two JSON Lines files: a manifest with one record per
utterance, and a speakers file with one record per speaker. The format and
every rule checked here are specified in ``docs/dataset-format.md``
(ADR 0006).
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any

from thai_codeswitch_asr.conventions import find_convention_problems
from thai_codeswitch_asr.jsonl import JsonlError, iter_jsonl
from thai_codeswitch_asr.normalize import normalize

__all__ = [
    "AGE_RANGES",
    "AUDIO_EXTENSIONS",
    "Issue",
    "Source",
    "Speaker",
    "Split",
    "Utterance",
    "ValidationResult",
    "parse_speaker",
    "parse_utterance",
    "validate_dataset",
]

AGE_RANGES = ("20-24", "25-34", "35-44", "45-54", "55-64", "65+")
"""Allowed age ranges. Only speakers aged 20 or older are recorded (ADR 0013)."""
AUDIO_EXTENSIONS = (".flac", ".wav", ".mp3", ".ogg", ".opus")
"""Allowed audio file extensions."""

_UTTERANCE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_SPEAKER_ID = re.compile(r"spk_[0-9a-f]{4,32}")


class Split(StrEnum):
    """Dataset split. Speakers never appear in more than one split."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class Source(StrEnum):
    """How an utterance was produced."""

    READ = "read"
    """A speaker reading a prompt sentence."""
    SPONTANEOUS = "spontaneous"
    """A speaker answering a question in their own words."""
    SYNTHETIC = "synthetic"
    """Text-to-speech output. Allowed in the train split only."""


@dataclass(frozen=True, slots=True)
class Utterance:
    """One manifest record."""

    id: str
    audio: str
    """Path of the audio file, relative to the dataset root, with ``/``."""
    text: str
    speaker_id: str
    split: Split
    source: Source
    prompt_id: str | None = None
    """ID of the prompt that was read; required for read speech."""
    duration_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class Speaker:
    """One speakers-file record. Everything but the ID is optional."""

    speaker_id: str
    age_range: str | None = None
    gender: str | None = None
    region: str | None = None
    device: str | None = None
    environment: str | None = None


@dataclass(frozen=True, slots=True)
class Issue:
    """A problem found in a dataset file."""

    path: Path
    line: int | None
    """Line number, or ``None`` for a problem that spans several records."""
    message: str

    def __str__(self) -> str:
        location = f"{self.path}:{self.line}" if self.line is not None else str(self.path)
        return f"{location}: {self.message}"


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """The valid records of a dataset and every issue found."""

    utterances: tuple[Utterance, ...]
    speakers: tuple[Speaker, ...]
    issues: tuple[Issue, ...]

    @property
    def ok(self) -> bool:
        """Whether no issue was found."""
        return not self.issues


_SPLITS = tuple(split.value for split in Split)
_EVALUATION_SPLITS = (Split.VALIDATION.value, Split.TEST.value)
_SOURCES = tuple(source.value for source in Source)
_UTTERANCE_FIELDS = frozenset(Utterance.__dataclass_fields__)
_SPEAKER_FIELDS = frozenset(Speaker.__dataclass_fields__)


def _optional_string(record: Mapping[str, Any], field: str, problems: list[str]) -> str | None:
    value = record.get(field)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        problems.append(f"{field!r} must be a non-empty string if given")
        return None
    return value


def _unknown_fields(record: Mapping[str, Any], known: frozenset[str]) -> list[str]:
    return [f"unknown field {field!r}" for field in sorted(set(record) - known)]


def _audio_problem(audio: str) -> str | None:
    path = PurePosixPath(audio)
    if "\\" in audio or path.is_absolute() or ":" in audio or ".." in path.parts:
        return f"'audio' must be a relative path inside the dataset, with '/': {audio!r}"
    if path.suffix.lower() not in AUDIO_EXTENSIONS:
        return f"'audio' must end in one of {', '.join(AUDIO_EXTENSIONS)}: {audio!r}"
    return None


def parse_utterance(record: Mapping[str, Any]) -> tuple[Utterance | None, list[str]]:
    """Check one manifest record; return the utterance (if valid) and problems.

    >>> utterance, problems = parse_utterance({"id": "utt_1", "audio": "a.flac",
    ...     "text": "ไป deploy", "speaker_id": "spk_7f3a", "split": "test",
    ...     "source": "spontaneous"})
    >>> problems
    []
    """
    problems = _unknown_fields(record, _UTTERANCE_FIELDS)
    utterance_id, audio, text = record.get("id"), record.get("audio"), record.get("text")
    speaker_id, split, source = record.get("speaker_id"), record.get("split"), record.get("source")
    if not isinstance(utterance_id, str) or not _UTTERANCE_ID.fullmatch(utterance_id):
        problems.append("'id' must be 1-64 lower-case letters, digits, '_' or '-'")
    if not isinstance(audio, str):
        problems.append("'audio' must be a string")
    elif problem := _audio_problem(audio):
        problems.append(problem)
    if not isinstance(text, str) or not normalize(text):
        problems.append("'text' must be a string with at least one word after normalization")
    else:
        problems += [
            f"'text' breaks the conventions ({problem.kind}): {problem.text!r}; {problem.advice}"
            for problem in find_convention_problems(text)
        ]
    if not isinstance(speaker_id, str) or not _SPEAKER_ID.fullmatch(speaker_id):
        problems.append("'speaker_id' must look like 'spk_' followed by 4-32 hex digits")
    if not isinstance(split, str) or split not in _SPLITS:
        problems.append(f"'split' must be one of {', '.join(_SPLITS)}")
    if not isinstance(source, str) or source not in _SOURCES:
        problems.append(f"'source' must be one of {', '.join(_SOURCES)}")
    elif source == Source.SYNTHETIC and isinstance(split, str) and split in _EVALUATION_SPLITS:
        problems.append(f"synthetic speech is only allowed in the train split, not in {split}")
    prompt_id = _optional_string(record, "prompt_id", problems)
    if source == Source.READ and record.get("prompt_id") is None:
        problems.append("'prompt_id' is required for read speech")
    duration = record.get("duration_seconds")
    valid_duration = isinstance(duration, int | float) and not isinstance(duration, bool)
    if duration is not None and not (valid_duration and duration > 0):
        problems.append("'duration_seconds' must be a positive number if given")
    if problems:
        return None, problems
    return Utterance(
        id=str(utterance_id),
        audio=str(audio),
        text=str(text),
        speaker_id=str(speaker_id),
        split=Split(str(split)),
        source=Source(str(source)),
        prompt_id=prompt_id,
        duration_seconds=None if duration is None else float(duration),
    ), []


def parse_speaker(record: Mapping[str, Any]) -> tuple[Speaker | None, list[str]]:
    """Check one speakers-file record; return the speaker (if valid) and problems."""
    problems = _unknown_fields(record, _SPEAKER_FIELDS)
    speaker_id = record.get("speaker_id")
    if not isinstance(speaker_id, str) or not _SPEAKER_ID.fullmatch(speaker_id):
        problems.append("'speaker_id' must look like 'spk_' followed by 4-32 hex digits")
    age_range = record.get("age_range")
    if age_range is not None and age_range not in AGE_RANGES:
        problems.append(f"'age_range' must be one of {', '.join(AGE_RANGES)} if given")
    optional = {
        field: _optional_string(record, field, problems)
        for field in ("gender", "region", "device", "environment")
    }
    if problems:
        return None, problems
    return Speaker(speaker_id=str(speaker_id), age_range=age_range, **optional), []


def _read_utterances(path: Path, issues: list[Issue]) -> list[Utterance]:
    utterances: list[Utterance] = []
    first_line: dict[str, int] = {}
    try:
        for line, record in iter_jsonl(path):
            utterance, problems = parse_utterance(record)
            issues.extend(Issue(path, line, problem) for problem in problems)
            if utterance is None:
                continue
            if utterance.id in first_line:
                message = (
                    f"duplicate id {utterance.id!r} (first on line {first_line[utterance.id]})"
                )
                issues.append(Issue(path, line, message))
                continue
            first_line[utterance.id] = line
            utterances.append(utterance)
    except JsonlError as error:
        issues.append(Issue(path, None, str(error)))
    return utterances


def _read_speakers(path: Path, issues: list[Issue]) -> list[Speaker]:
    speakers: dict[str, Speaker] = {}
    try:
        for line, record in iter_jsonl(path):
            speaker, problems = parse_speaker(record)
            issues.extend(Issue(path, line, problem) for problem in problems)
            if speaker is None:
                continue
            if speaker.speaker_id in speakers:
                issues.append(Issue(path, line, f"duplicate speaker {speaker.speaker_id!r}"))
                continue
            speakers[speaker.speaker_id] = speaker
    except JsonlError as error:
        issues.append(Issue(path, None, str(error)))
    return list(speakers.values())


def validate_dataset(manifest: Path, speakers: Path | None = None) -> ValidationResult:
    """Validate a manifest and, if given, its speakers file.

    Besides checking each record, this checks that every speaker appears in
    only one split and that every speaker in the manifest is listed in the
    speakers file.
    """
    issues: list[Issue] = []
    utterances = _read_utterances(manifest, issues)
    speaker_records = _read_speakers(speakers, issues) if speakers is not None else []

    splits_by_speaker: defaultdict[str, set[Split]] = defaultdict(set)
    for utterance in utterances:
        splits_by_speaker[utterance.speaker_id].add(utterance.split)
    for speaker_id, splits in sorted(splits_by_speaker.items()):
        if len(splits) > 1:
            names = ", ".join(sorted(splits))
            issues.append(
                Issue(manifest, None, f"speaker {speaker_id!r} is in several splits: {names}")
            )

    if speakers is not None:
        listed = {speaker.speaker_id for speaker in speaker_records}
        for speaker_id in sorted(set(splits_by_speaker) - listed):
            issues.append(Issue(speakers, None, f"speaker {speaker_id!r} is not listed"))

    return ValidationResult(tuple(utterances), tuple(speaker_records), tuple(issues))
