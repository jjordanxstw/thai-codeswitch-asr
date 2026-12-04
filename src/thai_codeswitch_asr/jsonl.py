"""Read JSON Lines files of transcripts.

Each line of a transcript file is a JSON object with an utterance ID and a
text, for example::

    {"id": "utt_0001", "text": "เดี๋ยว deploy ขึ้น production ก่อน"}

Other fields are allowed and ignored, so a dataset manifest can be scored
directly. Files are read as UTF-8; a byte order mark is accepted.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

__all__ = ["JsonlError", "iter_jsonl", "read_jsonl", "read_transcripts"]


class JsonlError(ValueError):
    """A JSON Lines file is malformed. The message names the file and line."""


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield ``(line_number, record)`` for each non-blank line of ``path``.

    Line numbers start at 1. Raises :class:`JsonlError` if a line is not
    valid JSON or not a JSON object.
    """
    with path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise JsonlError(f"{path}:{line_number}: invalid JSON: {error.msg}") from error
            if not isinstance(record, dict):
                raise JsonlError(f"{path}:{line_number}: expected a JSON object")
            yield line_number, record


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Return the JSON object on each non-blank line of ``path``."""
    return [record for _, record in iter_jsonl(path)]


def read_transcripts(
    path: Path, *, id_field: str = "id", text_field: str = "text"
) -> dict[str, str]:
    """Return a mapping from utterance ID to text, in file order.

    Raises :class:`JsonlError` if a record lacks either field, a field is
    not a string, or an ID appears twice.
    """
    transcripts: dict[str, str] = {}
    for line_number, record in iter_jsonl(path):
        location = f"{path}:{line_number}"
        utterance_id = record.get(id_field)
        text = record.get(text_field)
        if not isinstance(utterance_id, str):
            raise JsonlError(f"{location}: field {id_field!r} must be a string")
        if not isinstance(text, str):
            raise JsonlError(f"{location}: field {text_field!r} must be a string")
        if utterance_id in transcripts:
            raise JsonlError(f"{location}: duplicate ID {utterance_id!r}")
        transcripts[utterance_id] = text
    return transcripts
