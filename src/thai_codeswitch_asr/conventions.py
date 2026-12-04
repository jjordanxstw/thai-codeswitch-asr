"""Checks that prompts and transcripts follow the transcription conventions.

Transcripts hold only the words that were spoken
(``docs/transcription-guidelines.md``), and prompts are written the same
way. Some written forms break that rule in a way normalization cannot fix,
because normalization removes symbols but keeps words:

- brackets, as used for tags such as ``[noise]``: the word inside would be
  scored as if it had been said;
- symbols that are read aloud, such as ``%``, ``+`` or ``฿``: they are
  removed, but the speaker said a word;
- times written with a colon, such as ``10:30``: they become two numbers;
- abbreviations written with dots, such as ``ก.ค.`` or ``U.S.``: a Thai
  abbreviation is usually said as the full word, and dots split an English
  initialism into several words;
- PAIYANNOI (``ฯ``), as in ``ฯลฯ``: it is removed, but words are said;
- hesitation sounds written as words, such as ``เอ่อ`` or ``um``.

:func:`find_convention_problems` reports them. The prompt check and the
dataset validation both run it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["ConventionProblem", "find_convention_problems"]


@dataclass(frozen=True, slots=True)
class ConventionProblem:
    """Text that does not follow the transcription conventions."""

    kind: str
    text: str
    advice: str


_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "tag or brackets",
        re.compile(r"\[[^\]]*\]|\([^)]*\)|\{[^}]*\}|<[^>]*>|[\[\](){}<>]"),
        "write only the words that were said",
    ),
    (
        "symbol read aloud",
        re.compile(
            "[%&+=#@$\N{DEGREE SIGN}\N{EURO SIGN}\N{POUND SIGN}"
            "\N{YEN SIGN}\N{THAI CURRENCY SYMBOL BAHT}]+"
        ),
        "write the word that is said, such as เปอร์เซ็นต์ or บาท",
    ),
    (
        "time with a colon",
        re.compile(r"\d+\s*:\s*\d+"),
        "write the time as it is said, such as 10 โมงครึ่ง",
    ),
    (
        "abbreviation with dots",
        re.compile(r"(?<![ก-๎])[ก-ฮ]{1,2}\.(?:[ก-ฮ]{1,2}\.?)*|\b(?:[A-Za-z]\.){2,}"),
        "write what is said: Thai words in full, initialisms without dots",
    ),
    (
        "PAIYANNOI",
        re.compile("ฯลฯ|ฯ"),
        "write the words that are said, such as และอื่น ๆ",
    ),
    (
        "hesitation",
        re.compile(
            r"(?<!\S)(?:เอ่อ|อืม|เอิ่ม|อ่า)(?!\S)|\b(?:uh+|um+|uhm|erm|hmm+|mm+)\b",
            re.IGNORECASE,
        ),
        "leave out hesitation sounds",
    ),
)


def find_convention_problems(text: str) -> list[ConventionProblem]:
    """Return the parts of ``text`` that break the transcription conventions.

    >>> [problem.kind for problem in find_convention_problems("โตขึ้น 50% (หัวเราะ)")]
    ['tag or brackets', 'symbol read aloud']
    >>> find_convention_problems("เดี๋ยว deploy ขึ้น production ก่อน")
    []
    """
    return [
        ConventionProblem(kind, match.group(), advice)
        for kind, pattern, advice in _RULES
        for match in pattern.finditer(text)
    ]
