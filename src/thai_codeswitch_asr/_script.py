"""Character classification shared by normalization and tokenization."""

from __future__ import annotations

import functools
import unicodedata


def is_thai_character(char: str) -> bool:
    """Return whether ``char`` is a Thai letter, vowel, tone mark or sign.

    This covers U+0E01 to U+0E3A and U+0E40 to U+0E4E. Thai digits, the baht
    sign and the Thai punctuation marks FONGMAN, ANGKHANKHU and KHOMUT are
    not included: normalization rewrites or removes them.
    """
    return (
        "\N{THAI CHARACTER KO KAI}" <= char <= "\N{THAI CHARACTER PHINTHU}"
        or "\N{THAI CHARACTER SARA E}" <= char <= "\N{THAI CHARACTER YAMAKKAN}"
    )


@functools.cache
def is_latin_letter(char: str) -> bool:
    """Return whether ``char`` is a letter of the Latin script, such as ``a`` or ``é``."""
    return char.isalpha() and unicodedata.name(char, "").startswith("LATIN ")


def is_decimal_point(text: str, index: int) -> bool:
    """Return whether ``text[index]`` is a point between two digits, as in ``3.5``."""
    return (
        text[index] == "."
        and 0 < index < len(text) - 1
        and text[index - 1].isdecimal()
        and text[index + 1].isdecimal()
    )
