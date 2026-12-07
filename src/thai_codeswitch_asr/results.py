"""Read the results files written by ``evaluate`` and ``score --json``.

A results file stores the normalized reference and hypothesis of every
utterance. :func:`load_run` scores them again, so a report always works
from the same counts, and checks the result against the totals stored in
the file to catch edited or truncated files. Files written by ``evaluate``
also give each utterance's speaker, which the bootstrap intervals of
``report`` use.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_codeswitch_asr.report import corpus_to_dict
from thai_codeswitch_asr.scoring import CorpusScore, score_corpus

__all__ = ["ResultsError", "Run", "load_run"]


class ResultsError(ValueError):
    """A file is not a valid results file. The message names the file."""


@dataclass(frozen=True)
class Run:
    """The scores and metadata of one results file."""

    name: str
    """The run name, or a name derived from the file path."""
    path: Path
    metadata: Mapping[str, Any]
    corpus: CorpusScore
    speakers: Mapping[str, str] | None = None
    """Speaker ID of every utterance, by utterance ID, or ``None`` when the
    file does not give one for every utterance (for example ``score``)."""


def _name(path: Path, metadata: Mapping[str, Any]) -> str:
    run = metadata.get("run")
    if isinstance(run, Mapping) and isinstance(run.get("name"), str):
        return str(run["name"])
    if path.stem == "results" and path.parent.name:
        return path.parent.name
    return path.stem


def _triples(path: Path, utterances: Any) -> list[tuple[str, str, str]]:
    if not isinstance(utterances, list):
        raise ResultsError(f"{path}: not a results file: no 'utterances' list")
    triples: list[tuple[str, str, str]] = []
    for index, item in enumerate(utterances, start=1):
        fields = (
            [item.get(key) for key in ("id", "reference", "hypothesis")]
            if isinstance(item, dict)
            else []
        )
        texts = [value for value in fields if isinstance(value, str)]
        if len(texts) != 3:
            raise ResultsError(
                f"{path}: utterance {index} needs string 'id', 'reference' and 'hypothesis' fields"
            )
        triples.append((texts[0], texts[1], texts[2]))
    return triples


def _speakers(utterances: list[Any]) -> dict[str, str] | None:
    speakers = {
        item["id"]: item["speaker_id"]
        for item in utterances
        if isinstance(item.get("speaker_id"), str) and item["speaker_id"]
    }
    return speakers if len(speakers) == len(utterances) else None


def load_run(path: Path) -> Run:
    """Read a results file and score its utterances again.

    Raises :class:`ResultsError` if the file is not a results file, or if
    its stored totals do not match its utterances, and :class:`OSError` if
    it cannot be read.
    """
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise ResultsError(f"{path}: not valid JSON: {error.msg}") from error
    if not isinstance(document, dict):
        raise ResultsError(f"{path}: not a results file: expected a JSON object")
    metadata = document.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ResultsError(f"{path}: 'metadata' must be an object")
    triples = _triples(path, document.get("utterances"))
    try:
        # The stored texts are already normalized.
        corpus = score_corpus(triples, normalizer=str)
    except ValueError as error:
        raise ResultsError(f"{path}: {error}") from error
    if "overall" in document and document["overall"] != corpus_to_dict(corpus)["overall"]:
        raise ResultsError(
            f"{path}: the stored totals do not match the utterances; "
            "the file may have been edited or truncated"
        )
    return Run(
        name=_name(path, metadata),
        path=path,
        metadata=metadata,
        corpus=corpus,
        speakers=_speakers(document["utterances"]),
    )
