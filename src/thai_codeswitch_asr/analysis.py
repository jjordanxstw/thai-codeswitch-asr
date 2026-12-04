"""Error analysis: where and how transcripts differ from their references.

Everything here works on normalized text, such as the ``reference`` and
``hypothesis`` stored for each utterance in a results file, and on the same
token alignment as the mixed error rate (``docs/metrics.md``):

- **Errors by script:** substitutions and deletions count under the script
  of the reference token, insertions under the script of the inserted
  token. The totals add up to the MER counts.
- **Error regions:** maximal runs of alignment steps that are not matches.
  A region shows what the model wrote in place of a stretch of the
  reference, for example ``deploy`` → ``ดีพลอย``.
- **English-term errors:** each English reference word inside an error
  region is classified by what the model wrote in the region instead:
  only Thai script, another word, or nothing.
- **Substitutions by script:** token pairs where a reference token was
  replaced by a token of the same script, such as one tone mark by another.

The definitions are also given in ``docs/evaluation.md``.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from thai_codeswitch_asr.align import EditCounts, EditOperation, align
from thai_codeswitch_asr.tokens import Token, TokenKind, tokenize

__all__ = [
    "ErrorAnalysis",
    "ErrorRegion",
    "TermError",
    "analyze",
    "error_regions",
    "join_tokens",
    "show",
]

NOTHING = "(nothing)"
"""How an empty stretch of text is shown."""


def show(text: str) -> str:
    """Make text readable on its own, for a report.

    A leading combining mark, such as a Thai tone mark, gets a dotted circle
    to sit on, and empty text is shown as ``(nothing)``.

    >>> show("\N{THAI CHARACTER MAI EK}") == "\N{DOTTED CIRCLE}\N{THAI CHARACTER MAI EK}"
    True
    >>> show("")
    '(nothing)'
    """
    if not text:
        return NOTHING
    if unicodedata.category(text[0]) == "Mn":
        return "\N{DOTTED CIRCLE}" + text
    return text


def join_tokens(tokens: Sequence[Token]) -> str:
    """Join tokens back into text: Thai characters without spaces, words with.

    >>> join_tokens(tokenize("ใช้ api 2 ตัว"))
    'ใช้ api 2 ตัว'
    """
    parts: list[str] = []
    for index, token in enumerate(tokens):
        both_thai = index > 0 and tokens[index - 1].kind is TokenKind.THAI
        if index > 0 and not (both_thai and token.kind is TokenKind.THAI):
            parts.append(" ")
        parts.append(token.text)
    return "".join(parts)


@dataclass(frozen=True, slots=True)
class ErrorRegion:
    """A stretch of the reference and what the hypothesis has in its place."""

    reference: tuple[Token, ...]
    hypothesis: tuple[Token, ...]


def error_regions(reference: str, hypothesis: str) -> list[ErrorRegion]:
    """Return the error regions of the MER alignment of two normalized texts.

    >>> [(join_tokens(r.reference), join_tokens(r.hypothesis))
    ...  for r in error_regions("deploy ก่อน", "ดีพลอย ก่อน")]
    [('deploy', 'ดีพลอย')]
    """
    alignment = align(tokenize(reference), tokenize(hypothesis))
    regions: list[ErrorRegion] = []
    reference_part: list[Token] = []
    hypothesis_part: list[Token] = []
    for pair in alignment.pairs:
        if pair.operation is EditOperation.MATCH:
            if reference_part or hypothesis_part:
                regions.append(ErrorRegion(tuple(reference_part), tuple(hypothesis_part)))
                reference_part, hypothesis_part = [], []
            continue
        if pair.reference is not None:
            reference_part.append(pair.reference)
        if pair.hypothesis is not None:
            hypothesis_part.append(pair.hypothesis)
    if reference_part or hypothesis_part:
        regions.append(ErrorRegion(tuple(reference_part), tuple(hypothesis_part)))
    return regions


class TermError(StrEnum):
    """What a model wrote in place of an English reference word."""

    THAI_SCRIPT = "written in Thai script"
    """Only Thai characters, for example a transliteration or a translation."""
    OTHER_WORD = "replaced by another word"
    """Another Latin-script word, a number or a word in another script."""
    LEFT_OUT = "left out"
    """Nothing at all."""

    @classmethod
    def of(cls, hypothesis: Sequence[Token]) -> TermError:
        """Classify the hypothesis side of an error region.

        >>> TermError.of(tokenize("ดีพลอย"))
        <TermError.THAI_SCRIPT: 'written in Thai script'>
        """
        if not hypothesis:
            return cls.LEFT_OUT
        if all(token.kind is TokenKind.THAI for token in hypothesis):
            return cls.THAI_SCRIPT
        return cls.OTHER_WORD


@dataclass(frozen=True)
class ErrorAnalysis:
    """Where the errors of a set of utterances are, and what they look like."""

    by_script: Mapping[TokenKind, EditCounts]
    """MER counts per script; every script is present."""
    substitutions: Mapping[TokenKind, Counter[tuple[str, str]]]
    """``(reference, hypothesis)`` token pairs of the same script, per script."""
    term_errors: Counter[TermError]
    """English reference words in error regions, by what replaced them."""
    term_confusions: Counter[tuple[str, str]]
    """``(reference, hypothesis)`` text of error regions with English words."""


def analyze(pairs: Iterable[tuple[str, str]]) -> ErrorAnalysis:
    """Analyze ``(reference, hypothesis)`` pairs of normalized text.

    >>> analysis = analyze([("deploy ก่อน", "ดีพลอย ก่อน")])
    >>> analysis.term_confusions
    Counter({('deploy', 'ดีพลอย'): 1})
    >>> analysis.by_script[TokenKind.THAI].insertions
    5
    """
    counts = {kind: Counter[EditOperation]() for kind in TokenKind}
    substitutions = {kind: Counter[tuple[str, str]]() for kind in TokenKind}
    term_errors: Counter[TermError] = Counter()
    term_confusions: Counter[tuple[str, str]] = Counter()
    for reference, hypothesis in pairs:
        alignment = align(tokenize(reference), tokenize(hypothesis))
        for pair in alignment.pairs:
            if pair.reference is None:
                assert pair.hypothesis is not None
                counts[pair.hypothesis.kind][pair.operation] += 1
                continue
            original, replacement = pair.reference, pair.hypothesis
            counts[original.kind][pair.operation] += 1
            if (
                pair.operation is EditOperation.SUBSTITUTION
                and replacement is not None
                and replacement.kind is original.kind
            ):
                substitutions[original.kind][(original.text, replacement.text)] += 1
        for region in error_regions(reference, hypothesis):
            terms = sum(token.kind is TokenKind.LATIN for token in region.reference)
            if terms:
                term_errors[TermError.of(region.hypothesis)] += terms
                texts = (join_tokens(region.reference), join_tokens(region.hypothesis))
                term_confusions[texts] += 1
    by_script = {
        kind: EditCounts(
            matches=counter[EditOperation.MATCH],
            substitutions=counter[EditOperation.SUBSTITUTION],
            deletions=counter[EditOperation.DELETION],
            insertions=counter[EditOperation.INSERTION],
        )
        for kind, counter in counts.items()
    }
    return ErrorAnalysis(
        by_script=MappingProxyType(by_script),
        substitutions=MappingProxyType(substitutions),
        term_errors=term_errors,
        term_confusions=term_confusions,
    )
