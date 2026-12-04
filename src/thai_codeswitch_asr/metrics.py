"""Per-utterance metrics for Thai-English transcripts.

- **MER** (mixed error rate): edit distance over mixed tokens, where Thai
  counts per character and English per word, divided by the number of
  reference tokens. This is the primary metric (ADR 0002).
- **CER** (character error rate): edit distance over characters, with
  whitespace ignored, divided by the number of reference characters.
- **English-term recall**: the share of English (Latin-script) reference
  words that the hypothesis also contains, in Latin script.
- **English density**: how much of the reference is English, used to break
  results down into :class:`DensityBucket` ranges.

The functions here take normalized text unless they say otherwise. Corpus
results must add up :class:`~thai_codeswitch_asr.align.EditCounts` across
utterances rather than average the rates; see ``docs/metrics.md``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from thai_codeswitch_asr._script import is_latin_letter
from thai_codeswitch_asr.align import EditCounts, align
from thai_codeswitch_asr.normalize import normalize
from thai_codeswitch_asr.tokens import TokenKind, tokenize

__all__ = [
    "DensityBucket",
    "Normalizer",
    "TermCounts",
    "UtteranceScore",
    "cer_units",
    "character_error_rate",
    "english_density",
    "english_term_recall",
    "english_terms",
    "match_terms",
    "mer_units",
    "missed_terms",
    "mixed_error_rate",
    "score_utterance",
]

Normalizer = Callable[[str], str]
"""A function that turns raw text into canonical text, such as :func:`normalize`."""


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


@dataclass(frozen=True, slots=True)
class TermCounts:
    """English-term matches in one or more utterances.

    Counts from several utterances can be added together with ``+``.
    """

    reference_terms: int = 0
    hypothesis_terms: int = 0
    matched: int = 0

    @property
    def recall(self) -> float | None:
        """Share of reference terms found in the hypothesis.

        ``None`` when the reference has no English terms.
        """
        if self.reference_terms == 0:
            return None
        return self.matched / self.reference_terms

    @property
    def precision(self) -> float | None:
        """Share of hypothesis terms that are in the reference.

        ``None`` when the hypothesis has no English terms.
        """
        if self.hypothesis_terms == 0:
            return None
        return self.matched / self.hypothesis_terms

    def __add__(self, other: TermCounts) -> TermCounts:
        return TermCounts(
            reference_terms=self.reference_terms + other.reference_terms,
            hypothesis_terms=self.hypothesis_terms + other.hypothesis_terms,
            matched=self.matched + other.matched,
        )


def english_terms(text: str) -> list[str]:
    """Return the English (Latin-script) words of normalized text, in order.

    >>> english_terms("รีวิว pr แล้ว deploy เลย")
    ['pr', 'deploy']
    """
    return [token.text for token in tokenize(text) if token.kind is TokenKind.LATIN]


def match_terms(reference_terms: Sequence[str], hypothesis_terms: Sequence[str]) -> TermCounts:
    """Count the reference terms that also appear in the hypothesis.

    Order does not matter, but each hypothesis term can match only one
    reference term: a term said twice must be recognized twice.

    >>> match_terms(["deploy", "pr", "pr"], ["pr", "deploy", "review"])
    TermCounts(reference_terms=3, hypothesis_terms=3, matched=2)
    """
    matched = Counter(reference_terms) & Counter(hypothesis_terms)
    return TermCounts(
        reference_terms=len(reference_terms),
        hypothesis_terms=len(hypothesis_terms),
        matched=sum(matched.values()),
    )


def missed_terms(reference_terms: Sequence[str], hypothesis_terms: Sequence[str]) -> list[str]:
    """Return the reference terms that :func:`match_terms` leaves unmatched.

    Terms are returned in reference order. Where a term occurs more often in
    the reference than in the hypothesis, its last occurrences are missed.

    >>> missed_terms(["deploy", "pr", "pr"], ["pr", "deploy", "review"])
    ['pr']
    """
    unmatched = Counter(hypothesis_terms)
    missed: list[str] = []
    for term in reference_terms:
        if unmatched[term] > 0:
            unmatched[term] -= 1
        else:
            missed.append(term)
    return missed


def english_term_recall(
    reference: str, hypothesis: str, *, normalizer: Normalizer = normalize
) -> float | None:
    """Return the share of English reference terms found in the hypothesis.

    Both texts are normalized first. A term counts as found only if it is
    written in Latin script, so ``ดีพลอย`` does not match ``deploy``. Returns
    ``None`` when the reference has no English terms.

    >>> english_term_recall("deploy แล้ว review PR", "ดีพลอยแล้ว review PR")
    0.6666666666666666
    """
    reference_terms = english_terms(normalizer(reference))
    hypothesis_terms = english_terms(normalizer(hypothesis))
    return match_terms(reference_terms, hypothesis_terms).recall


class DensityBucket(StrEnum):
    """English-density ranges that results are broken down by.

    The value is the label used in reports. The ranges are 0, above 0 up to
    20%, above 20% up to 50%, and above 50%.
    """

    NONE = "0%"
    LOW = "1-20%"
    MEDIUM = "21-50%"
    HIGH = ">50%"

    @classmethod
    def of(cls, density: float) -> DensityBucket:
        """Return the bucket that an English density between 0 and 1 falls in.

        >>> DensityBucket.of(0.25)
        <DensityBucket.MEDIUM: '21-50%'>
        """
        if density <= 0.0:
            return cls.NONE
        if density <= 0.2:
            return cls.LOW
        if density <= 0.5:
            return cls.MEDIUM
        return cls.HIGH


def english_density(text: str) -> float:
    """Return the share of English in normalized text, measured in characters.

    The density is the number of Latin letters divided by the number of
    Latin letters plus Thai characters. Digits, spaces and other scripts are
    not counted. Text with neither Latin letters nor Thai has density 0.

    Thai and English both average about three characters per syllable, so
    this approximates the share of speaking time spent on English, without
    needing a Thai word segmenter (ADR 0005).

    >>> english_density("deploy ก่อน")
    0.6
    """
    latin_letters = 0
    thai_characters = 0
    for token in tokenize(text):
        if token.kind is TokenKind.THAI:
            thai_characters += 1
        elif token.kind is TokenKind.LATIN:
            latin_letters += sum(is_latin_letter(char) for char in token.text)
    counted = latin_letters + thai_characters
    return latin_letters / counted if counted else 0.0


@dataclass(frozen=True, slots=True)
class UtteranceScore:
    """Every metric for one reference and hypothesis pair."""

    reference: str
    """The normalized reference."""
    hypothesis: str
    """The normalized hypothesis."""
    mer: EditCounts
    """Edit counts over mixed tokens."""
    cer: EditCounts
    """Edit counts over characters, ignoring whitespace."""
    terms: TermCounts
    """English-term matches."""
    missed_terms: tuple[str, ...]
    """English reference terms not found in the hypothesis, in order."""
    english_density: float
    """English density of the reference."""

    @property
    def density_bucket(self) -> DensityBucket:
        """The bucket of the reference's English density."""
        return DensityBucket.of(self.english_density)


def score_utterance(
    reference: str, hypothesis: str, *, normalizer: Normalizer = normalize
) -> UtteranceScore:
    """Normalize a reference and a hypothesis and compute every metric.

    Pass ``normalizer=str`` to score text that is already normalized.

    >>> score = score_utterance("Deploy ก่อน", "ดีพลอยก่อน")
    >>> score.mer.error_rate, score.missed_terms, score.density_bucket.value
    (1.2, ('deploy',), '>50%')
    """
    reference = normalizer(reference)
    hypothesis = normalizer(hypothesis)
    reference_tokens = mer_units(reference)
    hypothesis_tokens = mer_units(hypothesis)
    reference_terms = english_terms(reference)
    hypothesis_terms = english_terms(hypothesis)
    return UtteranceScore(
        reference=reference,
        hypothesis=hypothesis,
        mer=align(reference_tokens, hypothesis_tokens).counts,
        cer=align(cer_units(reference), cer_units(hypothesis)).counts,
        terms=match_terms(reference_terms, hypothesis_terms),
        missed_terms=tuple(missed_terms(reference_terms, hypothesis_terms)),
        english_density=english_density(reference),
    )
