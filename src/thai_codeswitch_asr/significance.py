"""Bootstrap confidence intervals for corpus scores.

A test set is one sample of the utterances a model could meet. Another
sample of the same size would give a somewhat different MER, so a
difference between two models can be luck in the choice of utterances.
The bootstrap (Bisani and Ney, 2004) estimates how large that luck is:
draw as many utterances as the test set has, with replacement, score the
draw as a corpus, and repeat. The spread of the rates over the draws gives
a confidence interval.

- :func:`interval` gives the interval of one run's corpus rate;
- :func:`paired_difference` compares two runs on the same utterances. Both
  runs are scored on the same draws, which removes the part of the spread
  that comes from some utterances being harder than others for every
  model.

Rates are corpus rates, as everywhere else: total edits divided by total
reference length within each draw (see ``docs/metrics.md``). Draws are made
with a seeded generator, so the same inputs always give the same intervals.

Utterances of the same speaker or recording are not independent: a model
that struggles with one voice struggles with all of its utterances. With
``groups`` (a speaker ID per utterance), whole speakers are drawn instead,
each with all of its utterances, so the intervals include that dependence
(ADR 0014). Without it, utterances are drawn one by one, which gives a
lower bound on the real uncertainty (``docs/evaluation.md``).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from thai_codeswitch_asr.metrics import UtteranceScore

__all__ = [
    "DEFAULT_CONFIDENCE",
    "DEFAULT_RESAMPLES",
    "Interval",
    "PairedDifference",
    "Ratio",
    "interval",
    "mer_ratio",
    "paired_difference",
    "term_recall_ratio",
]

DEFAULT_RESAMPLES = 1000
"""Number of draws when none is given: enough for stable 95% intervals."""

DEFAULT_CONFIDENCE = 0.95
"""Confidence level when none is given."""

Ratio = Callable[[UtteranceScore], tuple[int, int]]
"""The numerator and denominator one utterance adds to a corpus rate."""


def mer_ratio(score: UtteranceScore) -> tuple[int, int]:
    """Return the edits and reference length that an utterance adds to MER."""
    return score.mer.errors, score.mer.reference_length


def term_recall_ratio(score: UtteranceScore) -> tuple[int, int]:
    """Return the matched and reference English terms of an utterance."""
    return score.terms.matched, score.terms.reference_terms


@dataclass(frozen=True, slots=True)
class Interval:
    """A confidence interval for a rate."""

    low: float
    high: float


@dataclass(frozen=True, slots=True)
class PairedDifference:
    """How a run's rate compares with another run's on the same utterances."""

    difference: float
    """The run's rate minus the other run's, on the whole test set."""
    interval: Interval
    """Confidence interval of the difference."""
    lower_share: float
    """Share of draws in which the run's rate is lower than the other's; ties
    count as half."""


def _check(resamples: int, confidence: float) -> None:
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")


def _counts(scores: Sequence[UtteranceScore], ratio: Ratio) -> tuple[list[int], list[int]]:
    pairs = [ratio(score) for score in scores]
    return [top for top, _ in pairs], [bottom for _, bottom in pairs]


def _draws(
    size: int, resamples: int, seed: int, groups: Sequence[str] | None = None
) -> list[list[int]]:
    """Return ``resamples`` draws of utterance indices, with replacement.

    Without ``groups``, each draw picks ``size`` utterances. With ``groups``,
    it picks as many groups as there are, and takes every utterance of each
    group it picks. When every utterance is its own group, both give the
    same draws.
    """
    generator = random.Random(seed)
    if groups is None:
        population = range(size)
        return [generator.choices(population, k=size) for _ in range(resamples)]
    if len(groups) != size:
        raise ValueError(f"need one group per utterance: {len(groups)} groups, {size} utterances")
    members: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        members.setdefault(group, []).append(index)
    clusters = list(members.values())
    return [
        [index for cluster in generator.choices(clusters, k=len(clusters)) for index in cluster]
        for _ in range(resamples)
    ]


def _percentiles(values: list[float], confidence: float) -> Interval:
    """Return the central ``confidence`` share of ``values`` (nearest rank)."""
    values = sorted(values)
    tail = (1.0 - confidence) / 2.0
    last = len(values) - 1
    low = values[max(0, math.ceil(tail * len(values)) - 1)]
    high = values[min(last, math.ceil((1.0 - tail) * len(values)) - 1)]
    return Interval(low=low, high=high)


def interval(
    scores: Sequence[UtteranceScore],
    ratio: Ratio = mer_ratio,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
    groups: Sequence[str] | None = None,
) -> Interval | None:
    """Return a bootstrap confidence interval for a corpus rate.

    ``ratio`` picks the rate: :func:`mer_ratio` (the default) or
    :func:`term_recall_ratio`. ``groups`` gives each utterance's speaker
    (or recording); whole groups are then drawn. Draws whose denominator is
    zero, which have no rate, are left out. Returns ``None`` when the whole
    test set has no rate, and raises :class:`ValueError` for fewer than one
    draw, a confidence outside (0, 1), or a number of groups that differs
    from the number of utterances.

    >>> from thai_codeswitch_asr.metrics import score_utterance
    >>> same = [score_utterance("ไป deploy", "ไป deploy")] * 5
    >>> interval(same)
    Interval(low=0.0, high=0.0)
    """
    _check(resamples, confidence)
    tops, bottoms = _counts(scores, ratio)
    if sum(bottoms) == 0:
        return None
    rates = []
    for draw in _draws(len(scores), resamples, seed, groups):
        bottom = sum(bottoms[i] for i in draw)
        if bottom:
            rates.append(sum(tops[i] for i in draw) / bottom)
    if not rates:
        return None
    return _percentiles(rates, confidence)


def paired_difference(
    scores: Sequence[UtteranceScore],
    others: Sequence[UtteranceScore],
    ratio: Ratio = mer_ratio,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
    groups: Sequence[str] | None = None,
) -> PairedDifference | None:
    """Compare the corpus rates of two runs on the same utterances.

    ``scores`` and ``others`` must score the same utterances in the same
    order. Every draw picks the same utterances from both; with ``groups``,
    the same whole groups, as in :func:`interval`. Returns ``None``
    when the test set has no rate, and raises :class:`ValueError` when the
    two runs have different numbers of utterances, or for the reasons
    :func:`interval` does.

    >>> from thai_codeswitch_asr.metrics import score_utterance
    >>> good = [score_utterance("ไป deploy", "ไป deploy")] * 4
    >>> bad = [score_utterance("ไป deploy", "ไป ดีพลอย")] * 4
    >>> result = paired_difference(good, bad)
    >>> round(result.difference, 2), result.lower_share
    (-2.0, 1.0)
    """
    _check(resamples, confidence)
    if len(scores) != len(others):
        raise ValueError(
            f"the runs must score the same utterances: {len(scores)} and {len(others)} utterances"
        )
    tops, bottoms = _counts(scores, ratio)
    other_tops, other_bottoms = _counts(others, ratio)
    if sum(bottoms) == 0 or sum(other_bottoms) == 0:
        return None
    differences = []
    lower = 0.0
    for draw in _draws(len(scores), resamples, seed, groups):
        bottom = sum(bottoms[i] for i in draw)
        other_bottom = sum(other_bottoms[i] for i in draw)
        if not (bottom and other_bottom):
            continue
        difference = (
            sum(tops[i] for i in draw) / bottom - sum(other_tops[i] for i in draw) / other_bottom
        )
        differences.append(difference)
        lower += 1.0 if difference < 0 else 0.5 if difference == 0 else 0.0
    if not differences:
        return None
    return PairedDifference(
        difference=sum(tops) / sum(bottoms) - sum(other_tops) / sum(other_bottoms),
        interval=_percentiles(differences, confidence),
        lower_share=lower / len(differences),
    )
