"""Text normalization applied to references and hypotheses before scoring.

Both sides of every comparison go through :func:`normalize`, so differences
in how the same words are *written* (Unicode encoding, invisible characters,
Thai or ASCII digits, letter case) are not counted as recognition errors.

Each rule is a separate public function, so it can be tested and reused on
its own. :data:`STEPS` lists the rules in the order :func:`normalize` applies
them. The full specification, with examples, is in ``docs/metrics.md``.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable

__all__ = [
    "STEPS",
    "fold_fullwidth",
    "lowercase",
    "normalize",
    "remove_format_characters",
    "to_ascii_digits",
    "to_nfc",
]

# Full-width ASCII forms (U+FF01 to U+FF5E) sit at a fixed offset from ASCII.
_FULLWIDTH_TO_ASCII = {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}


def remove_format_characters(text: str) -> str:
    """Remove invisible format characters (Unicode category ``Cf``).

    This covers the zero-width space (U+200B), which Thai web text often uses
    as a hidden word break, as well as zero-width joiners and non-joiners,
    the word joiner, the byte order mark, soft hyphens and bidirectional
    marks.
    """
    return "".join(char for char in text if unicodedata.category(char) != "Cf")


def fold_fullwidth(text: str) -> str:
    """Replace full-width ASCII forms (U+FF01 to U+FF5E) with plain ASCII characters."""
    return text.translate(_FULLWIDTH_TO_ASCII)


def lowercase(text: str) -> str:
    """Lower-case the text. Thai has no letter case, so only other scripts change."""
    return text.lower()


def to_nfc(text: str) -> str:
    """Compose the text into Unicode Normalization Form C (NFC).

    NFC is used rather than NFKC because NFKC rewrites the Thai vowel SARA AM
    (``ำ``) as NIKHAHIT plus SARA AA, which would change Thai spelling.
    """
    return unicodedata.normalize("NFC", text)


def to_ascii_digits(text: str) -> str:
    """Write every decimal digit as an ASCII digit.

    Thai digits ``๐``-``๙`` become ``0``-``9``. Other Unicode decimal digits
    are converted the same way. Superscripts and fractions are not decimal
    digits and are left alone.
    """
    return "".join(
        str(unicodedata.decimal(char)) if char.isdecimal() and not char.isascii() else char
        for char in text
    )


STEPS: tuple[Callable[[str], str], ...] = (
    remove_format_characters,
    fold_fullwidth,
    lowercase,
    to_nfc,
    to_ascii_digits,
)
"""The normalization rules, in the order :func:`normalize` applies them."""


def normalize(text: str) -> str:
    """Return the canonical form of a transcript, used for scoring.

    Applies every function in :data:`STEPS` in order.

    >>> normalize("API ๒ ตัว")
    'api 2 ตัว'
    """
    for step in STEPS:
        text = step(text)
    return text
