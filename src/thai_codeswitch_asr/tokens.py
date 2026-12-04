"""Split normalized text into the mixed units that error rates are counted in.

Thai is written without spaces between words, so it is split into single
characters (Unicode code points). English and other space-separated text is
split into words. This gives the token sequence that the mixed error rate
(MER) is computed over; see ``docs/metrics.md``.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum

from thai_codeswitch_asr._script import is_decimal_point, is_latin_letter, is_thai_character

__all__ = ["Token", "TokenKind", "tokenize"]


class TokenKind(StrEnum):
    """What kind of unit a :class:`Token` is."""

    THAI = "thai"
    """A single Thai character: a letter, vowel, tone mark or sign."""
    LATIN = "latin"
    """A word that contains Latin letters, such as ``deploy`` or ``covid19``."""
    NUMBER = "number"
    """Digits, possibly with decimal points, such as ``2026`` or ``3.5``."""
    OTHER = "other"
    """Anything else, such as a word in another script or a stray symbol."""


@dataclass(frozen=True, slots=True)
class Token:
    """One unit of a tokenized transcript."""

    text: str
    kind: TokenKind


def _is_word_character(text: str, index: int) -> bool:
    char = text[index]
    if is_thai_character(char) or char.isspace():
        return False
    category = unicodedata.category(char)
    return category[0] in "LM" or category == "Nd" or is_decimal_point(text, index)


def _units(text: str) -> Iterator[str]:
    """Yield words and single characters, dropping whitespace."""
    word_start: int | None = None
    for index, char in enumerate(text):
        if _is_word_character(text, index):
            if word_start is None:
                word_start = index
            continue
        if word_start is not None:
            yield text[word_start:index]
            word_start = None
        if not char.isspace():
            yield char
    if word_start is not None:
        yield text[word_start:]


def _kind(unit: str) -> TokenKind:
    if len(unit) == 1 and is_thai_character(unit):
        return TokenKind.THAI
    if any(is_latin_letter(char) for char in unit):
        return TokenKind.LATIN
    if unit[0].isdecimal() and all(char.isdecimal() or char == "." for char in unit):
        return TokenKind.NUMBER
    return TokenKind.OTHER


def tokenize(text: str) -> list[Token]:
    """Split text into Thai characters, Latin words, numbers and other units.

    The text should already be normalized with
    :func:`thai_codeswitch_asr.normalize.normalize`. The rules are:

    - every Thai character is one :attr:`TokenKind.THAI` token, including
      vowel and tone marks;
    - a run of letters, digits and combining marks from other scripts is one
      word, and a point between two digits stays inside the word. The word
      is :attr:`TokenKind.LATIN` if it contains a Latin letter,
      :attr:`TokenKind.NUMBER` if it holds only digits and decimal points,
      and :attr:`TokenKind.OTHER` otherwise;
    - whitespace separates tokens and is dropped;
    - any other character, such as punctuation left in unnormalized text, is
      an :attr:`TokenKind.OTHER` token of its own.

    >>> [token.text for token in tokenize("ใช้ api 2 ตัว")]
    ['ใ', 'ช', '้', 'api', '2', 'ต', 'ั', 'ว']
    """
    return [Token(unit, _kind(unit)) for unit in _units(text)]
