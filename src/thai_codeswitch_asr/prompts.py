"""Prompt sentences for read speech, and checks to run before recording.

Prompts are a JSON Lines file with one sentence per line, for example::

    {"id": "p_0001", "text": "เดี๋ยว deploy ขึ้น production ก่อน", "domain": "software"}

:func:`check_prompts` validates the file, flags anything that looks like
personal information (prompts must never contain any, see
``docs/data-collection.md``) or breaks the transcription conventions, and
checks that the prompts cover every English-density bucket. The rules are
listed in ``docs/prompts.md``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_codeswitch_asr.conventions import find_convention_problems
from thai_codeswitch_asr.jsonl import JsonlError, iter_jsonl
from thai_codeswitch_asr.manifest import Issue
from thai_codeswitch_asr.metrics import DensityBucket, english_density
from thai_codeswitch_asr.normalize import (
    fold_fullwidth,
    normalize,
    remove_format_characters,
    to_ascii_digits,
    to_nfc,
)

__all__ = [
    "Finding",
    "Prompt",
    "PromptCheckResult",
    "check_prompts",
    "find_personal_information",
    "parse_prompt",
]

_PROMPT_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_PROMPT_FIELDS = frozenset({"id", "text", "domain", "notes"})


@dataclass(frozen=True, slots=True)
class Prompt:
    """One prompt sentence."""

    id: str
    text: str
    domain: str | None = None
    """Topic, for example ``software`` or ``finance``."""
    notes: str | None = None
    """Reading hints for the speaker, never recorded."""


@dataclass(frozen=True, slots=True)
class Finding:
    """Text that looks like personal information."""

    kind: str
    text: str


def _national_id_checksum_ok(digits: str) -> bool:
    total = sum(int(digit) * (13 - index) for index, digit in enumerate(digits[:12]))
    return (11 - total % 11) % 10 == int(digits[12])


def _luhn_ok(digits: str) -> bool:
    total = 0
    for index, digit in enumerate(reversed(digits)):
        value = int(digit) * (2 if index % 2 else 1)
        total += value - 9 if value > 9 else value
    return total % 10 == 0


def _classify_number(text: str) -> str:
    digits = re.sub(r"\D", "", text)
    if len(digits) == 13 and _national_id_checksum_ok(digits):
        return "national ID number"
    if 13 <= len(digits) <= 19 and _luhn_ok(digits):
        return "payment card number"
    return "long number"


_Pattern = tuple[re.Pattern[str], Callable[[str], str]]
_THAI_CONSONANT = "[ก-ฮ]"
_THAI_CHARACTER = "[ก-๎]"
_NAI_WORDS = "ก|จ้าง|หน้า|ทุน|พล|ร้อย|สิบ|อำเภอ|ท่าน|ช่าง|ประกัน|ด่าน|ทหาร|ตำรวจ|แบบ"
_NANG_WORDS = "ฟ้า|แบบ|พยาบาล|เอก|งาม|กวัก|สนม|ร้าย|รำ"


def _fixed(kind: str) -> Callable[[str], str]:
    return lambda _: kind


# Checked in order; each match hides its text from the patterns after it.
_PATTERNS: tuple[_Pattern, ...] = (
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), _fixed("email address")),
    (re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE), _fixed("web address")),
    (
        re.compile(r"(?<![\d+])(?:\+66[- ]?|0)\d{1,2}[- ]?\d{3}[- ]?\d{3,4}(?!\d)"),
        _fixed("phone number"),
    ),
    (re.compile(r"(?<!\d)\d(?:[- ]?\d){8,}(?!\d)"), _classify_number),
    (re.compile(r"(?<![\w.@])@[A-Za-z0-9_.]{3,}"), _fixed("social media handle")),
    (
        # A Thai title before a name. Common words that start or end like a
        # title (นายก, นายจ้าง, นางฟ้า, เจ้านาย, ทำนาย, ทนาย) are not flagged.
        re.compile(
            "(?<!เจ้า)(?<!ทำ)(?<!ท)"
            rf"(?:นางสาว|ด\.ช\.|ด\.ญ\.|นาย(?!{_NAI_WORDS})|นาง(?!{_NANG_WORDS}))"
            f" ?{_THAI_CONSONANT}{_THAI_CHARACTER}*"
        ),
        _fixed("title before a name"),
    ),
    (re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+[A-Z][a-z]+"), _fixed("title before a name")),
    (re.compile(r"(?:บ้านเลขที่|เลขที่)\s*\d+(?:/\d+)?|รหัสไปรษณีย์"), _fixed("address")),
)


def find_personal_information(text: str) -> list[Finding]:
    """Return the parts of ``text`` that look like personal information.

    This is a screening aid with deliberately broad patterns: phone numbers,
    e-mail and web addresses, Thai national ID and payment card numbers
    (checked with their checksums), other long numbers, social media
    handles, a title such as ``นาย`` or ``Mr.`` before a name, and house
    numbers. Prompts are written for this project, so a false alarm is
    fixed by rephrasing the prompt.

    >>> find_personal_information("โทรหาผมที่ ๐๘๑-๒๓๔-๕๖๗๘ นะ")
    [Finding(kind='phone number', text='081-234-5678')]
    """
    remaining = to_ascii_digits(to_nfc(fold_fullwidth(remove_format_characters(text))))
    findings: list[Finding] = []
    for pattern, classify in _PATTERNS:
        for match in pattern.finditer(remaining):
            findings.append(Finding(classify(match.group()), match.group()))
        remaining = pattern.sub(lambda match: " " * len(match.group()), remaining)
    return findings


def parse_prompt(record: Mapping[str, Any]) -> tuple[Prompt | None, list[str]]:
    """Check one prompt record; return the prompt (if valid) and problems."""
    problems = [f"unknown field {field!r}" for field in sorted(set(record) - _PROMPT_FIELDS)]
    prompt_id, text = record.get("id"), record.get("text")
    if not isinstance(prompt_id, str) or not _PROMPT_ID.fullmatch(prompt_id):
        problems.append("'id' must be 1-64 lower-case letters, digits, '_' or '-'")
    if not isinstance(text, str) or not normalize(text):
        problems.append("'text' must be a string with at least one word after normalization")
    optional: dict[str, str | None] = {}
    for field in ("domain", "notes"):
        value = record.get(field)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            problems.append(f"{field!r} must be a non-empty string if given")
        optional[field] = value if isinstance(value, str) else None
    if problems:
        return None, problems
    return Prompt(id=str(prompt_id), text=str(text), **optional), []


@dataclass(frozen=True, slots=True)
class PromptCheckResult:
    """Everything :func:`check_prompts` found."""

    prompts: tuple[Prompt, ...]
    issues: tuple[Issue, ...]
    """Format problems, duplicates, personal information and coverage gaps."""
    bucket_counts: Mapping[DensityBucket, int]
    """Number of valid prompts in each English-density bucket."""

    @property
    def ok(self) -> bool:
        """Whether no issue was found."""
        return not self.issues


def check_prompts(path: Path, *, min_share: float = 0.1) -> PromptCheckResult:
    """Validate a prompts file and check it for personal information and coverage.

    Each English-density bucket must hold at least ``min_share`` of the
    valid prompts. Prompts whose normalized text is the same as an earlier
    prompt's are reported as duplicates.
    """
    issues: list[Issue] = []
    prompts: list[Prompt] = []
    first_line_by_id: dict[str, int] = {}
    first_line_by_text: dict[str, int] = {}
    try:
        for line, record in iter_jsonl(path):
            prompt, problems = parse_prompt(record)
            issues.extend(Issue(path, line, problem) for problem in problems)
            if prompt is None:
                continue
            if prompt.id in first_line_by_id:
                previous = first_line_by_id[prompt.id]
                issues.append(Issue(path, line, f"duplicate id {prompt.id!r} (line {previous})"))
                continue
            first_line_by_id[prompt.id] = line
            canonical = normalize(prompt.text)
            if canonical in first_line_by_text:
                previous = first_line_by_text[canonical]
                issues.append(Issue(path, line, f"same text as line {previous}"))
            first_line_by_text.setdefault(canonical, line)
            for finding in find_personal_information(prompt.text):
                message = f"possible personal information ({finding.kind}): {finding.text!r}"
                issues.append(Issue(path, line, message))
            for problem in find_convention_problems(prompt.text):
                message = (
                    f"breaks the conventions ({problem.kind}): {problem.text!r}; {problem.advice}"
                )
                issues.append(Issue(path, line, message))
            prompts.append(prompt)
    except JsonlError as error:
        issues.append(Issue(path, None, str(error)))

    counts = Counter(DensityBucket.of(english_density(normalize(p.text))) for p in prompts)
    bucket_counts = {bucket: counts[bucket] for bucket in DensityBucket}
    if prompts:
        for bucket, count in bucket_counts.items():
            if count / len(prompts) < min_share:
                message = (
                    f"English-density bucket {bucket.value} has {count} of {len(prompts)} "
                    f"prompts, below the minimum share of {min_share:.0%}"
                )
                issues.append(Issue(path, None, message))
    return PromptCheckResult(tuple(prompts), tuple(issues), bucket_counts)
