"""Corpus-level scoring: add up per-utterance counts, overall and by density.

A corpus error rate is the total number of edits divided by the total
reference length, not the mean of the per-utterance rates. Averaging rates
would let a one-word utterance weigh as much as a long one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from thai_codeswitch_asr.align import EditCounts
from thai_codeswitch_asr.metrics import (
    DensityBucket,
    Normalizer,
    TermCounts,
    UtteranceScore,
    score_utterance,
)
from thai_codeswitch_asr.normalize import normalize

__all__ = ["AggregateScore", "CorpusScore", "aggregate", "score_corpus"]


@dataclass(frozen=True, slots=True)
class AggregateScore:
    """Summed counts for a group of utterances."""

    utterances: int = 0
    mer: EditCounts = field(default_factory=EditCounts)
    cer: EditCounts = field(default_factory=EditCounts)
    terms: TermCounts = field(default_factory=TermCounts)
    empty_references: int = 0
    """Utterances whose normalized reference has no tokens."""

    def __add__(self, other: AggregateScore) -> AggregateScore:
        return AggregateScore(
            utterances=self.utterances + other.utterances,
            mer=self.mer + other.mer,
            cer=self.cer + other.cer,
            terms=self.terms + other.terms,
            empty_references=self.empty_references + other.empty_references,
        )

    @classmethod
    def of(cls, score: UtteranceScore) -> AggregateScore:
        """Return the aggregate of a single utterance."""
        return cls(
            utterances=1,
            mer=score.mer,
            cer=score.cer,
            terms=score.terms,
            empty_references=int(score.mer.reference_length == 0),
        )


def aggregate(scores: Iterable[UtteranceScore]) -> AggregateScore:
    """Add up the counts of several utterances.

    >>> from thai_codeswitch_asr.metrics import score_utterance
    >>> total = aggregate([score_utterance("ก", "ข"), score_utterance("กขคง", "กขคง")])
    >>> total.mer.error_rate  # 1 error in 5 tokens, not the mean of 1.0 and 0.0
    0.2
    """
    total = AggregateScore()
    for score in scores:
        total += AggregateScore.of(score)
    return total


@dataclass(frozen=True)
class CorpusScore:
    """Scores for a whole test set."""

    utterances: Mapping[str, UtteranceScore]
    """Per-utterance scores by utterance ID, in input order."""
    overall: AggregateScore
    """Totals over every utterance."""
    by_bucket: Mapping[DensityBucket, AggregateScore]
    """Totals per English-density bucket. Every bucket is present."""

    @classmethod
    def from_scores(cls, utterances: Mapping[str, UtteranceScore]) -> CorpusScore:
        """Aggregate per-utterance scores, overall and per density bucket."""
        by_bucket = {
            bucket: aggregate(
                score for score in utterances.values() if score.density_bucket is bucket
            )
            for bucket in DensityBucket
        }
        return cls(
            utterances=MappingProxyType(dict(utterances)),
            overall=aggregate(utterances.values()),
            by_bucket=MappingProxyType(by_bucket),
        )


def score_corpus(
    pairs: Iterable[tuple[str, str, str]], *, normalizer: Normalizer = normalize
) -> CorpusScore:
    """Score ``(utterance_id, reference, hypothesis)`` triples as one corpus.

    Raises :class:`ValueError` if an utterance ID appears twice.

    >>> corpus = score_corpus([("a", "deploy ก่อน", "deploy ก่อน"), ("b", "ไป", "ไป")])
    >>> corpus.overall.mer.error_rate, corpus.overall.utterances
    (0.0, 2)
    """
    utterances: dict[str, UtteranceScore] = {}
    for utterance_id, reference, hypothesis in pairs:
        if utterance_id in utterances:
            raise ValueError(f"duplicate utterance ID: {utterance_id!r}")
        utterances[utterance_id] = score_utterance(reference, hypothesis, normalizer=normalizer)
    return CorpusScore.from_scores(utterances)
