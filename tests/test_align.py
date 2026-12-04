import functools
from collections.abc import Sequence

import pytest
from hypothesis import given
from hypothesis import strategies as st

from thai_codeswitch_asr.align import (
    AlignedPair,
    EditCounts,
    EditOperation,
    align,
    edit_distance,
)
from thai_codeswitch_asr.normalize import normalize
from thai_codeswitch_asr.tokens import tokenize

MATCH = EditOperation.MATCH
SUB = EditOperation.SUBSTITUTION
DEL = EditOperation.DELETION
INS = EditOperation.INSERTION

# Small alphabets make equal items, and so ties between alignments, common.
sequences = st.lists(st.sampled_from("abc"), max_size=12)


def reference_distance(left: Sequence[str], right: Sequence[str]) -> int:
    """Levenshtein distance by plain recursion, as an independent check."""

    @functools.cache
    def distance(i: int, j: int) -> int:
        if i == 0 or j == 0:
            return i + j
        return min(
            distance(i - 1, j - 1) + (left[i - 1] != right[j - 1]),
            distance(i - 1, j) + 1,
            distance(i, j - 1) + 1,
        )

    return distance(len(left), len(right))


def mer_tokens(text: str) -> list[str]:
    return [token.text for token in tokenize(normalize(text))]


class TestEditCounts:
    def test_derived_lengths(self) -> None:
        counts = EditCounts(matches=5, substitutions=2, deletions=1, insertions=3)
        assert counts.reference_length == 8
        assert counts.hypothesis_length == 10
        assert counts.errors == 6
        assert counts.error_rate == pytest.approx(6 / 8)

    def test_error_rate_is_undefined_for_empty_reference(self) -> None:
        assert EditCounts().error_rate is None
        assert EditCounts(insertions=2).error_rate is None

    def test_error_rate_can_exceed_one(self) -> None:
        assert EditCounts(substitutions=1, insertions=2).error_rate == 3.0

    def test_addition_sums_each_field(self) -> None:
        total = EditCounts(1, 2, 3, 4) + EditCounts(10, 20, 30, 40)
        assert total == EditCounts(11, 22, 33, 44)

    def test_sum_of_counts_uses_total_edits_over_total_length(self) -> None:
        # 1 error in 1 token, and 0 errors in 9 tokens: the corpus rate is
        # 1/10, not the mean of the per-utterance rates (0.5).
        short = EditCounts(substitutions=1)
        long = EditCounts(matches=9)
        assert (short + long).error_rate == pytest.approx(0.1)

    @given(
        st.builds(EditCounts, *[st.integers(0, 100)] * 4),
        st.builds(EditCounts, *[st.integers(0, 100)] * 4),
    )
    def test_addition_is_commutative(self, left: EditCounts, right: EditCounts) -> None:
        assert left + right == right + left


class TestAlign:
    def test_identical_sequences_are_all_matches(self) -> None:
        alignment = align("abc", "abc")
        assert [pair.operation for pair in alignment.pairs] == [MATCH] * 3
        assert alignment.errors == ()

    def test_both_empty(self) -> None:
        alignment = align("", "")
        assert alignment.pairs == ()
        assert alignment.counts == EditCounts()

    def test_empty_reference_gives_insertions(self) -> None:
        assert align("", "ab").counts == EditCounts(insertions=2)

    def test_empty_hypothesis_gives_deletions(self) -> None:
        alignment = align("ab", "")
        assert alignment.pairs == (AlignedPair(DEL, "a", None), AlignedPair(DEL, "b", None))
        assert alignment.counts.error_rate == 1.0

    def test_records_each_operation_with_its_items(self) -> None:
        alignment = align(["a", "b", "c", "d"], ["a", "x", "c", "e", "d"])
        assert alignment.pairs == (
            AlignedPair(MATCH, "a", "a"),
            AlignedPair(SUB, "b", "x"),
            AlignedPair(MATCH, "c", "c"),
            AlignedPair(INS, None, "e"),
            AlignedPair(MATCH, "d", "d"),
        )
        assert alignment.errors == (AlignedPair(SUB, "b", "x"), AlignedPair(INS, None, "e"))

    def test_prefers_substitution_over_deletion_and_insertion(self) -> None:
        alignment = align("ab", "ba")
        assert alignment.pairs == (AlignedPair(SUB, "a", "b"), AlignedPair(SUB, "b", "a"))

    def test_ties_are_broken_by_matching_at_the_end(self) -> None:
        # Either "a" could be the deleted one; the backtrace from the end
        # matches the last one, so the first is deleted.
        alignment = align("aa", "a")
        assert alignment.pairs == (AlignedPair(DEL, "a", None), AlignedPair(MATCH, "a", "a"))

    def test_prefers_deletion_over_insertion_on_ties(self) -> None:
        # At the end, deleting "a" and inserting "b" cost the same.
        alignment = align("aba", "bab")
        assert alignment.pairs == (
            AlignedPair(INS, None, "b"),
            AlignedPair(MATCH, "a", "a"),
            AlignedPair(MATCH, "b", "b"),
            AlignedPair(DEL, "a", None),
        )

    def test_english_word_spelled_in_thai_costs_more_than_one_error(self) -> None:
        reference = mer_tokens("deploy ก่อน")
        hypothesis = mer_tokens("ดีพลอย ก่อน")
        counts = align(reference, hypothesis).counts
        assert counts == EditCounts(matches=4, substitutions=1, insertions=5)

    def test_wrong_tone_mark_is_one_substitution(self) -> None:
        counts = align(mer_tokens("ไม่"), mer_tokens("ไม้")).counts
        assert counts == EditCounts(matches=2, substitutions=1)

    def test_works_on_any_comparable_items(self) -> None:
        reference = [("deploy", 1), ("ก", 2)]
        assert align(reference, reference[:1]).counts == EditCounts(matches=1, deletions=1)


class TestAlignProperties:
    @given(sequences, sequences)
    def test_errors_equal_the_reference_distance(self, ref: list[str], hyp: list[str]) -> None:
        assert align(ref, hyp).counts.errors == reference_distance(ref, hyp)

    @given(sequences, sequences)
    def test_edit_distance_agrees_with_align(self, ref: list[str], hyp: list[str]) -> None:
        assert edit_distance(ref, hyp) == align(ref, hyp).counts.errors

    @given(sequences, sequences)
    def test_alignment_reconstructs_both_sequences(self, ref: list[str], hyp: list[str]) -> None:
        pairs = align(ref, hyp).pairs
        assert [pair.reference for pair in pairs if pair.reference is not None] == ref
        assert [pair.hypothesis for pair in pairs if pair.hypothesis is not None] == hyp

    @given(sequences, sequences)
    def test_operations_are_consistent_with_items(self, ref: list[str], hyp: list[str]) -> None:
        for pair in align(ref, hyp).pairs:
            if pair.operation is MATCH:
                assert pair.reference == pair.hypothesis
            elif pair.operation is SUB:
                assert pair.reference is not None
                assert pair.hypothesis is not None
                assert pair.reference != pair.hypothesis
            elif pair.operation is DEL:
                assert pair.hypothesis is None
            else:
                assert pair.reference is None

    @given(sequences, sequences)
    def test_counts_match_sequence_lengths(self, ref: list[str], hyp: list[str]) -> None:
        counts = align(ref, hyp).counts
        assert counts.reference_length == len(ref)
        assert counts.hypothesis_length == len(hyp)

    @given(sequences, sequences)
    def test_distance_is_symmetric_and_bounded(self, ref: list[str], hyp: list[str]) -> None:
        distance = edit_distance(ref, hyp)
        assert distance == edit_distance(hyp, ref)
        assert abs(len(ref) - len(hyp)) <= distance <= max(len(ref), len(hyp))

    @given(sequences, sequences, sequences)
    def test_triangle_inequality(self, a: list[str], b: list[str], c: list[str]) -> None:
        assert edit_distance(a, c) <= edit_distance(a, b) + edit_distance(b, c)

    @given(sequences)
    def test_distance_to_itself_is_zero(self, items: list[str]) -> None:
        assert edit_distance(items, items) == 0
