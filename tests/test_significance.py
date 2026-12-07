import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from thai_codeswitch_asr.metrics import UtteranceScore, score_utterance
from thai_codeswitch_asr.scoring import aggregate
from thai_codeswitch_asr.significance import (
    DEFAULT_CONFIDENCE,
    DEFAULT_RESAMPLES,
    Interval,
    interval,
    mer_ratio,
    paired_difference,
    term_recall_ratio,
)

PERFECT = score_utterance("เดี๋ยว deploy ขึ้น production", "เดี๋ยว deploy ขึ้น production")
WRONG = score_utterance("เดี๋ยว deploy ขึ้น production", "เดี๋ยว ดีพลอย ขึ้น production")
THAI_ONLY = score_utterance("ไป กิน ข้าว", "ไป กิน ข้าว")


def seed_drawing_only_first(size: int) -> int:
    """Return a seed whose first draw of ``size`` utterances picks only the first."""
    return next(
        seed
        for seed in range(10_000)
        if random.Random(seed).choices(range(size), k=size) == [0] * size
    )


class TestRatios:
    def test_mer_ratio_is_edits_over_reference_length(self) -> None:
        assert mer_ratio(WRONG) == (WRONG.mer.errors, WRONG.mer.reference_length)
        assert mer_ratio(PERFECT) == (0, PERFECT.mer.reference_length)

    def test_term_recall_ratio_is_matched_over_reference_terms(self) -> None:
        assert term_recall_ratio(PERFECT) == (2, 2)
        assert term_recall_ratio(WRONG) == (1, 2)
        assert term_recall_ratio(THAI_ONLY) == (0, 0)

    def test_defaults(self) -> None:
        assert DEFAULT_RESAMPLES == 1000
        assert DEFAULT_CONFIDENCE == 0.95


class TestInterval:
    def test_identical_utterances_give_a_single_value(self) -> None:
        rate = WRONG.mer.error_rate
        assert rate is not None
        assert interval([WRONG] * 5) == Interval(low=rate, high=rate)

    def test_surrounds_the_corpus_rate(self) -> None:
        scores = [PERFECT] * 20 + [WRONG] * 10
        rate = aggregate(scores).mer.error_rate
        assert rate is not None
        found = interval(scores)
        assert found is not None
        assert found.low < rate < found.high

    def test_the_same_seed_gives_the_same_interval(self) -> None:
        scores = [PERFECT] * 7 + [WRONG] * 5
        assert interval(scores, seed=4) == interval(scores, seed=4)
        assert interval(scores, resamples=20, seed=1) != interval(scores, resamples=20, seed=2)

    def test_higher_confidence_gives_a_wider_interval(self) -> None:
        scores = [PERFECT] * 12 + [WRONG] * 8
        narrow = interval(scores, confidence=0.5)
        wide = interval(scores, confidence=0.99)
        assert narrow is not None
        assert wide is not None
        assert wide.low <= narrow.low <= narrow.high <= wide.high
        assert wide.high - wide.low > narrow.high - narrow.low

    def test_term_recall(self) -> None:
        found = interval([PERFECT, WRONG] * 10, term_recall_ratio)
        assert found is not None
        assert 0.5 <= found.low < 0.75 < found.high <= 1.0

    def test_no_rate_on_the_whole_set_gives_none(self) -> None:
        assert interval([THAI_ONLY] * 3, term_recall_ratio) is None

    def test_draws_without_a_rate_are_left_out(self) -> None:
        found = interval([THAI_ONLY] * 9 + [PERFECT], term_recall_ratio)
        assert found == Interval(low=1.0, high=1.0)

    def test_none_when_no_draw_has_a_rate(self) -> None:
        seed = seed_drawing_only_first(2)
        scores = [THAI_ONLY, PERFECT]
        assert interval(scores, term_recall_ratio, resamples=1, seed=seed) is None

    @pytest.mark.parametrize(
        ("resamples", "confidence", "message"),
        [
            (0, 0.95, "resamples must be at least 1, got 0"),
            (10, 0.0, "confidence must be between 0 and 1, got 0.0"),
            (10, 1.0, "confidence must be between 0 and 1, got 1.0"),
        ],
    )
    def test_rejects_invalid_settings(
        self, resamples: int, confidence: float, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            interval([PERFECT], resamples=resamples, confidence=confidence)

    @given(
        st.lists(st.sampled_from([PERFECT, WRONG, THAI_ONLY]), min_size=1, max_size=20),
        st.integers(min_value=0, max_value=100),
    )
    def test_low_never_exceeds_high(self, scores: list[UtteranceScore], seed: int) -> None:
        found = interval(scores, resamples=50, seed=seed)
        assert found is not None
        assert found.low <= found.high


class TestPairedDifference:
    def test_a_better_run_has_a_negative_difference(self) -> None:
        better = [PERFECT] * 8 + [WRONG] * 2
        worse = [WRONG] * 10
        found = paired_difference(better, worse)
        assert found is not None
        better_rate = aggregate(better).mer.error_rate
        worse_rate = aggregate(worse).mer.error_rate
        assert better_rate is not None
        assert worse_rate is not None
        assert found.difference == pytest.approx(better_rate - worse_rate)
        assert found.interval.high < 0
        assert found.lower_share == 1.0

    def test_identical_runs_tie(self) -> None:
        scores = [PERFECT, WRONG, THAI_ONLY] * 3
        found = paired_difference(scores, scores)
        assert found is not None
        assert found.difference == 0.0
        assert found.interval == Interval(low=0.0, high=0.0)
        assert found.lower_share == 0.5

    def test_pairs_the_draws(self) -> None:
        # Unpaired, the two runs' intervals overlap; paired, the run that is
        # never worse on any utterance is lower in every draw.
        first = [PERFECT] * 3 + [WRONG] * 3
        second = [PERFECT] * 2 + [WRONG] * 4
        unpaired_first = interval(first)
        unpaired_second = interval(second)
        assert unpaired_first is not None
        assert unpaired_second is not None
        assert unpaired_second.low < unpaired_first.high
        found = paired_difference(first, second)
        assert found is not None
        assert found.interval.high <= 0
        assert found.lower_share > 0.5

    def test_rejects_runs_of_different_sizes(self) -> None:
        with pytest.raises(ValueError, match="same utterances: 2 and 1 utterances"):
            paired_difference([PERFECT, WRONG], [PERFECT])

    def test_rejects_invalid_settings(self) -> None:
        with pytest.raises(ValueError, match="resamples must be at least 1"):
            paired_difference([PERFECT], [PERFECT], resamples=0)

    def test_no_rate_gives_none(self) -> None:
        assert paired_difference([THAI_ONLY], [THAI_ONLY], term_recall_ratio) is None
        assert paired_difference([THAI_ONLY], [PERFECT], term_recall_ratio) is None

    def test_draws_without_a_rate_are_left_out(self) -> None:
        found = paired_difference(
            [THAI_ONLY, PERFECT], [THAI_ONLY, WRONG], term_recall_ratio, resamples=200
        )
        assert found is not None
        assert found.difference == pytest.approx(0.5)
        assert found.interval == Interval(low=0.5, high=0.5)
        assert found.lower_share == 0.0

    def test_none_when_no_draw_has_a_rate(self) -> None:
        seed = seed_drawing_only_first(2)
        found = paired_difference(
            [THAI_ONLY, PERFECT], [THAI_ONLY, WRONG], term_recall_ratio, resamples=1, seed=seed
        )
        assert found is None


class TestGroups:
    def test_one_group_per_utterance_draws_like_utterances(self) -> None:
        scores = [PERFECT] * 6 + [WRONG] * 4
        groups = [f"spk_{index}" for index in range(len(scores))]
        assert interval(scores, groups=groups) == interval(scores)
        others = [WRONG] * 10
        assert paired_difference(scores, others, groups=groups) == paired_difference(scores, others)

    def test_drawing_speakers_widens_the_interval(self) -> None:
        # Two speakers: one always right, one always wrong. Drawing single
        # utterances mixes them in every draw; drawing speakers often picks
        # one speaker twice.
        scores = [PERFECT] * 20 + [WRONG] * 20
        groups = ["spk_a"] * 20 + ["spk_b"] * 20
        by_utterance = interval(scores)
        by_speaker = interval(scores, groups=groups)
        assert by_utterance is not None
        assert by_speaker is not None
        assert by_speaker.low < by_utterance.low
        assert by_speaker.high > by_utterance.high
        assert by_speaker.low == 0.0

    def test_a_draw_keeps_all_utterances_of_a_speaker(self) -> None:
        # Every draw of one speaker who has two utterances, one right and one
        # wrong, has the same rate as the whole set.
        scores = [PERFECT, WRONG]
        rate = aggregate(scores).mer.error_rate
        assert rate is not None
        assert interval(scores, groups=["spk", "spk"]) == Interval(low=rate, high=rate)

    def test_paired_difference_draws_the_same_speakers_from_both_runs(self) -> None:
        first = [PERFECT] * 3 + [WRONG] * 3
        second = [WRONG] * 6
        groups = ["spk_a"] * 3 + ["spk_b"] * 3
        found = paired_difference(first, second, groups=groups, resamples=200)
        assert found is not None
        assert found.interval.high <= 0
        assert found.lower_share > 0.5

    def test_rejects_a_group_count_that_does_not_match(self) -> None:
        with pytest.raises(ValueError, match="one group per utterance: 1 groups, 2 utterances"):
            interval([PERFECT, WRONG], groups=["spk"])
        with pytest.raises(ValueError, match="one group per utterance"):
            paired_difference([PERFECT, WRONG], [WRONG, WRONG], groups=["spk"])
