"""Edit-distance alignment between a reference and a hypothesis.

:func:`align` finds a minimum-cost alignment (Levenshtein distance, every
substitution, deletion and insertion costing 1) and returns each aligned
pair, so errors can be counted and inspected. It works on any sequences
whose items compare with ``==``: tokens for the mixed error rate, characters
for the character error rate.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Generic, TypeVar

__all__ = [
    "AlignedPair",
    "Alignment",
    "EditCounts",
    "EditOperation",
    "align",
    "edit_distance",
]

T = TypeVar("T")


class EditOperation(StrEnum):
    """How a reference item relates to a hypothesis item in an alignment."""

    MATCH = "match"
    """The hypothesis has the reference item."""
    SUBSTITUTION = "substitution"
    """The hypothesis has a different item in place of the reference item."""
    DELETION = "deletion"
    """The reference item is missing from the hypothesis."""
    INSERTION = "insertion"
    """The hypothesis has an extra item that is not in the reference."""


@dataclass(frozen=True, slots=True)
class EditCounts:
    """Numbers of matches and errors in one or more alignments.

    Counts from several utterances can be added together with ``+``; the
    error rate of the sum is the corpus-level rate.
    """

    matches: int = 0
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0

    @property
    def reference_length(self) -> int:
        """Number of reference items: matches, substitutions and deletions."""
        return self.matches + self.substitutions + self.deletions

    @property
    def hypothesis_length(self) -> int:
        """Number of hypothesis items: matches, substitutions and insertions."""
        return self.matches + self.substitutions + self.insertions

    @property
    def errors(self) -> int:
        """Total edits: substitutions, deletions and insertions."""
        return self.substitutions + self.deletions + self.insertions

    @property
    def error_rate(self) -> float | None:
        """Errors divided by the reference length.

        ``None`` when the reference is empty, because the rate is undefined.
        The rate can exceed 1 when the hypothesis has many insertions.
        """
        if self.reference_length == 0:
            return None
        return self.errors / self.reference_length

    def __add__(self, other: EditCounts) -> EditCounts:
        return EditCounts(
            matches=self.matches + other.matches,
            substitutions=self.substitutions + other.substitutions,
            deletions=self.deletions + other.deletions,
            insertions=self.insertions + other.insertions,
        )


@dataclass(frozen=True, slots=True)
class AlignedPair(Generic[T]):
    """One step of an alignment.

    ``reference`` is ``None`` for an insertion and ``hypothesis`` is ``None``
    for a deletion.
    """

    operation: EditOperation
    reference: T | None
    hypothesis: T | None


@dataclass(frozen=True, slots=True)
class Alignment(Generic[T]):
    """A minimum-cost alignment, as a sequence of aligned pairs in order."""

    pairs: tuple[AlignedPair[T], ...]

    @property
    def counts(self) -> EditCounts:
        """Matches, substitutions, deletions and insertions in this alignment."""
        operations = [pair.operation for pair in self.pairs]
        return EditCounts(
            matches=operations.count(EditOperation.MATCH),
            substitutions=operations.count(EditOperation.SUBSTITUTION),
            deletions=operations.count(EditOperation.DELETION),
            insertions=operations.count(EditOperation.INSERTION),
        )

    @property
    def errors(self) -> tuple[AlignedPair[T], ...]:
        """The pairs that are not matches, in order."""
        return tuple(pair for pair in self.pairs if pair.operation is not EditOperation.MATCH)


def _cost_rows(reference: Sequence[T], hypothesis: Sequence[T]) -> Iterator[list[int]]:
    """Yield the rows of the Levenshtein cost matrix.

    Row ``i`` holds the distance from ``reference[:i]`` to each prefix of
    ``hypothesis``.
    """
    row = list(range(len(hypothesis) + 1))
    yield row
    for i, ref_item in enumerate(reference, start=1):
        previous, row = row, [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            row.append(
                min(
                    previous[j - 1] + (ref_item != hyp_item),
                    previous[j] + 1,
                    row[j - 1] + 1,
                )
            )
        yield row


def align(reference: Sequence[T], hypothesis: Sequence[T]) -> Alignment[T]:
    """Align two sequences with the minimum number of edits.

    When several alignments have the same cost, the backtrace from the end
    of both sequences prefers a match or substitution, then a deletion, then
    an insertion. This makes the result deterministic.

    >>> align("abc", "axcd").counts
    EditCounts(matches=2, substitutions=1, deletions=0, insertions=1)
    """
    costs = list(_cost_rows(reference, hypothesis))
    pairs: list[AlignedPair[T]] = []
    i, j = len(reference), len(hypothesis)
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            ref_item, hyp_item = reference[i - 1], hypothesis[j - 1]
            same = ref_item == hyp_item
            if costs[i][j] == costs[i - 1][j - 1] + (not same):
                operation = EditOperation.MATCH if same else EditOperation.SUBSTITUTION
                pairs.append(AlignedPair(operation, ref_item, hyp_item))
                i, j = i - 1, j - 1
                continue
        if i > 0 and costs[i][j] == costs[i - 1][j] + 1:
            pairs.append(AlignedPair(EditOperation.DELETION, reference[i - 1], None))
            i -= 1
        else:
            pairs.append(AlignedPair(EditOperation.INSERTION, None, hypothesis[j - 1]))
            j -= 1
    pairs.reverse()
    return Alignment(tuple(pairs))


def edit_distance(reference: Sequence[T], hypothesis: Sequence[T]) -> int:
    """Return the Levenshtein distance between two sequences.

    Equal to ``align(reference, hypothesis).counts.errors``, but uses less
    memory because it does not keep the full cost matrix.

    >>> edit_distance(["deploy", "ก่อน"], ["ดีพลอย", "ก่อน"])
    1
    """
    (last_row,) = deque(_cost_rows(reference, hypothesis), maxlen=1)
    return last_row[-1]
