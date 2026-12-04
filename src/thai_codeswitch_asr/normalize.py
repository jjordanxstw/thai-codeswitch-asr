"""Text normalization applied to references and hypotheses before scoring.

Both sides of every comparison go through :func:`normalize`, so differences
in how the same words are *written* (Unicode encoding, invisible characters,
Thai typing variants, Thai or ASCII digits, letter case) are not counted as
recognition errors.

Each rule is a separate public function, so it can be tested and reused on
its own. :data:`STEPS` lists the rules in the order :func:`normalize` applies
them. The full specification, with examples, is in ``docs/metrics.md``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

__all__ = [
    "STEPS",
    "fix_thai_typing_errors",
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


_SARA_E = "\N{THAI CHARACTER SARA E}"
_SARA_AE = "\N{THAI CHARACTER SARA AE}"
_SARA_AA = "\N{THAI CHARACTER SARA AA}"
_SARA_AM = "\N{THAI CHARACTER SARA AM}"
_NIKHAHIT = "\N{THAI CHARACTER NIKHAHIT}"
# Character-class contents (ranges of code points) for the patterns below.
_TONE_MARKS = "\N{THAI CHARACTER MAI EK}-\N{THAI CHARACTER MAI CHATTAWA}"
_TONE_MARKS_AND_THANTHAKHAT = "\N{THAI CHARACTER MAI EK}-\N{THAI CHARACTER THANTHAKHAT}"
_ABOVE_AND_BELOW_VOWELS = (
    "\N{THAI CHARACTER MAI HAN-AKAT}\N{THAI CHARACTER SARA I}-\N{THAI CHARACTER SARA UU}"
)
_COMBINING_MARKS = (
    "\N{THAI CHARACTER MAI HAN-AKAT}"
    "\N{THAI CHARACTER SARA I}-\N{THAI CHARACTER PHINTHU}"
    "\N{THAI CHARACTER MAITAIKHU}-\N{THAI CHARACTER YAMAKKAN}"
)

_THAI_TYPING_FIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    # A combining mark typed twice in a row.
    (re.compile(rf"([{_COMBINING_MARKS}])\1+"), r"\1"),
    # Two SARA E typed for one SARA AE.
    (re.compile(_SARA_E * 2), _SARA_AE),
    # NIKHAHIT + SARA AA typed for SARA AM, possibly with a tone mark between them.
    (re.compile(rf"{_NIKHAHIT}([{_TONE_MARKS}]?){_SARA_AA}"), rf"\1{_SARA_AM}"),
    # A tone mark typed after SARA AM instead of before it.
    (re.compile(rf"{_SARA_AM}([{_TONE_MARKS}])"), rf"\1{_SARA_AM}"),
    # A tone mark or THANTHAKHAT typed before an above or below vowel.
    (
        re.compile(rf"([{_TONE_MARKS_AND_THANTHAKHAT}]+)([{_ABOVE_AND_BELOW_VOWELS}])"),
        r"\2\1",
    ),
)


def fix_thai_typing_errors(text: str) -> str:
    """Repair Thai sequences that look right on screen but are encoded differently.

    Thai keyboards allow the same visible text to be typed in several ways,
    and the variants compare as different strings. These fixes rewrite the
    common variants into the standard encoding:

    - two SARA E (``เเ``) become one SARA AE (``แ``);
    - NIKHAHIT followed by SARA AA becomes SARA AM (``ำ``), keeping a tone
      mark typed between the two in front of it;
    - a tone mark typed after SARA AM moves in front of it;
    - a tone mark or THANTHAKHAT typed before an above or below vowel moves
      after the vowel;
    - a combining mark typed twice in a row is kept once.

    Moving a mark can leave combining marks out of canonical order, so each
    round ends with NFC. The rounds repeat until nothing changes, so the
    result does not depend on the order in which the errors occur.

    >>> fix_thai_typing_errors("เเก้") == "แก้"
    True
    """
    while True:
        fixed = text
        for pattern, replacement in _THAI_TYPING_FIXES:
            fixed = pattern.sub(replacement, fixed)
        fixed = to_nfc(fixed)
        if fixed == text:
            return fixed
        text = fixed


STEPS: tuple[Callable[[str], str], ...] = (
    remove_format_characters,
    fold_fullwidth,
    lowercase,
    to_nfc,
    to_ascii_digits,
    fix_thai_typing_errors,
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
