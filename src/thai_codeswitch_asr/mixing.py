"""Mix real and synthetic training speech, weighted by English density.

Fine-tuning draws its training examples from a pool of train-split
utterances, with two settings (``docs/training.md``):

- **synthetic share:** the fraction of draws that come from synthetic
  speech; the rest come from real speech;
- **density weights:** relative weights of the English-density buckets
  (``docs/metrics.md``, section 5), so that, for example, heavily
  code-switched utterances are drawn more often.

Each draw first picks real or synthetic speech by the share, then a density
bucket by the weights (among the buckets that have utterances), then an
utterance in that bucket uniformly. Draws use a seeded generator, so the
same pool, settings and seed give the same examples in the same order.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from thai_codeswitch_asr.manifest import Source, Utterance
from thai_codeswitch_asr.metrics import DensityBucket, english_density
from thai_codeswitch_asr.normalize import normalize

__all__ = ["MixError", "MixSettings", "TrainingMix"]


class MixError(ValueError):
    """The pool cannot provide the requested mix."""


def _even_weights() -> Mapping[DensityBucket, float]:
    return MappingProxyType(dict.fromkeys(DensityBucket, 1.0))


@dataclass(frozen=True)
class MixSettings:
    """How to draw training examples from a pool."""

    synthetic_share: float = 0.0
    """Fraction of draws from synthetic speech, between 0 and 1."""
    density_weights: Mapping[DensityBucket, float] = field(default_factory=_even_weights)
    """Relative weight of each English-density bucket; missing buckets weigh 0."""

    def __post_init__(self) -> None:
        if not 0.0 <= self.synthetic_share <= 1.0:
            raise MixError("synthetic_share must be between 0 and 1")
        if any(weight < 0 for weight in self.density_weights.values()):
            raise MixError("density weights must not be negative")
        if not any(weight > 0 for weight in self.density_weights.values()):
            raise MixError("at least one density weight must be positive")

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as a JSON-serializable dictionary."""
        return {
            "synthetic_share": self.synthetic_share,
            "density_weights": {
                bucket.value: self.density_weights.get(bucket, 0.0) for bucket in DensityBucket
            },
        }


_REAL, _SYNTHETIC = "real", "synthetic"


def _group(utterance: Utterance) -> str:
    return _SYNTHETIC if utterance.source is Source.SYNTHETIC else _REAL


class TrainingMix:
    """A seeded stream of training utterances drawn by :class:`MixSettings`.

    >>> from thai_codeswitch_asr.manifest import Split
    >>> pool = [Utterance("a", "a.wav", "ไป deploy", "spk_aaaa", Split.TRAIN, Source.SPONTANEOUS)]
    >>> [utterance.id for utterance in TrainingMix(pool, MixSettings(), seed=0).draw(3)]
    ['a', 'a', 'a']
    """

    def __init__(self, pool: Sequence[Utterance], settings: MixSettings, *, seed: int) -> None:
        self.settings = settings
        strata: dict[tuple[str, DensityBucket], list[Utterance]] = {}
        for utterance in pool:
            bucket = DensityBucket.of(english_density(normalize(utterance.text)))
            strata.setdefault((_group(utterance), bucket), []).append(utterance)
        self._counts = {key: len(items) for key, items in strata.items()}
        shares = {_REAL: 1.0 - settings.synthetic_share, _SYNTHETIC: settings.synthetic_share}
        self._strata: list[tuple[str, DensityBucket]] = []
        self._weights: list[float] = []
        self._items = strata
        for group, share in shares.items():
            if share == 0:
                continue
            weights = {
                bucket: settings.density_weights.get(bucket, 0.0)
                for bucket in DensityBucket
                if (group, bucket) in strata
            }
            total = sum(weights.values())
            if total == 0:
                raise MixError(
                    f"the mix needs {group} speech (share {share:g}), but the pool has none "
                    "in a density bucket with a positive weight"
                )
            for bucket, weight in weights.items():
                if weight > 0:
                    self._strata.append((group, bucket))
                    self._weights.append(share * weight / total)
        self._random = random.Random(seed)

    def probabilities(self) -> dict[str, dict[str, float]]:
        """Return the chance of each draw landing in each group and bucket."""
        result: dict[str, dict[str, float]] = {_REAL: {}, _SYNTHETIC: {}}
        for (group, bucket), weight in zip(self._strata, self._weights, strict=True):
            result[group][bucket.value] = weight
        return result

    def describe(self) -> dict[str, Any]:
        """Return the settings, the pool counts and the draw probabilities."""
        counts: dict[str, dict[str, int]] = {_REAL: {}, _SYNTHETIC: {}}
        for (group, bucket), count in self._counts.items():
            counts[group][bucket.value] = count
        return {
            **self.settings.to_dict(),
            "pool": counts,
            "probabilities": self.probabilities(),
        }

    def draw(self, count: int) -> list[Utterance]:
        """Draw the next ``count`` utterances, with replacement.

        Drawing 5 and then 15 gives the same utterances as drawing 20.
        """
        drawn: list[Utterance] = []
        for _ in range(count):
            (stratum,) = self._random.choices(self._strata, weights=self._weights)
            drawn.append(self._random.choice(self._items[stratum]))
        return drawn
