"""Per-utterance metrics for Thai-English transcripts.

- **MER** (mixed error rate): edit distance over mixed tokens, where Thai
  counts per character and English per word, divided by the number of
  reference tokens. This is the primary metric (ADR 0002).
- **CER** (character error rate): edit distance over characters, with
  whitespace ignored, divided by the number of reference characters.

The functions here take normalized text unless they say otherwise. Corpus
results must add up :class:`~thai_codeswitch_asr.align.EditCounts` across
utterances rather than average the rates; see ``docs/metrics.md``.
"""

from __future__ import annotations

from collections.abc import Callable

from thai_codeswitch_asr.align import align
from thai_codeswitch_asr.normalize import normalize
from thai_codeswitch_asr.tokens import tokenize

__all__ = [
    "cer_units",
    "character_error_rate",
    "mer_units",
    "mixed_error_rate",
]

Normalizer = Callable[[str], str]


def mer_units(text: str) -> list[str]:
    """Return the units MER is counted in: Thai characters and whole words.

    >>> mer_units("ขึ้น production")
    ['ข', 'ึ', '้', 'น', 'production']
    """
    return [token.text for token in tokenize(text)]


def cer_units(text: str) -> list[str]:
    """Return the units CER is counted in: every character except whitespace.

    >>> cer_units("ขึ้น api")
    ['ข', 'ึ', '้', 'น', 'a', 'p', 'i']
    """
    return [char for char in text if not char.isspace()]


def mixed_error_rate(
    reference: str, hypothesis: str, *, normalizer: Normalizer = normalize
) -> float | None:
    """Return the MER of one hypothesis, normalizing both texts first.

    Returns ``None`` when the normalized reference is empty. Pass
    ``normalizer=str`` to score text that is already normalized.

    >>> mixed_error_rate("deploy ก่อน", "ดีพลอย ก่อน")
    1.2
    """
    reference_units = mer_units(normalizer(reference))
    hypothesis_units = mer_units(normalizer(hypothesis))
    return align(reference_units, hypothesis_units).counts.error_rate


def character_error_rate(
    reference: str, hypothesis: str, *, normalizer: Normalizer = normalize
) -> float | None:
    """Return the CER of one hypothesis, normalizing both texts first.

    Returns ``None`` when the normalized reference is empty. Pass
    ``normalizer=str`` to score text that is already normalized.

    >>> character_error_rate("ข้าว", "ขาว")
    0.25
    """
    reference_units = cer_units(normalizer(reference))
    hypothesis_units = cer_units(normalizer(hypothesis))
    return align(reference_units, hypothesis_units).counts.error_rate
