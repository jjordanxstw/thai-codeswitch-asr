"""Character classification shared by normalization and tokenization."""

from __future__ import annotations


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
