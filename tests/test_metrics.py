import pytest
from hypothesis import given
from hypothesis import strategies as st

from thai_codeswitch_asr.align import EditCounts
from thai_codeswitch_asr.metrics import (
    DensityBucket,
    TermCounts,
    cer_units,
    character_error_rate,
    english_density,
    english_term_recall,
    english_terms,
    match_terms,
    mer_units,
    missed_terms,
    mixed_error_rate,
    score_utterance,
)
from thai_codeswitch_asr.normalize import normalize

term_lists = st.lists(st.sampled_from(["api", "deploy", "pr", "review"]), max_size=8)


class TestUnits:
    def test_mer_units_count_thai_per_character_and_english_per_word(self) -> None:
        assert mer_units("ขึ้น production") == ["ข", "ึ", "้", "น", "production"]

    def test_cer_units_count_every_character_but_whitespace(self) -> None:
        assert cer_units("ขึ้น api") == ["ข", "ึ", "้", "น", "a", "p", "i"]

    def test_units_of_empty_text(self) -> None:
        assert mer_units("") == []
        assert cer_units(" ") == []


class TestMixedErrorRate:
    def test_perfect_hypothesis(self) -> None:
        text = "เดี๋ยว deploy ขึ้น production ก่อน"
        assert mixed_error_rate(text, text) == 0.0

    def test_wrong_english_word_is_one_error(self) -> None:
        # Reference: 6 Thai characters + 1 English word = 7 tokens.
        assert mixed_error_rate("deploy ก่อนนะ", "develop ก่อนนะ") == pytest.approx(1 / 7)

    def test_english_word_spelled_in_thai_is_penalized_heavily(self) -> None:
        # deploy -> ดีพลอย: 1 substitution and 5 insertions over 5 tokens.
        assert mixed_error_rate("deploy ก่อน", "ดีพลอย ก่อน") == pytest.approx(6 / 5)

    def test_wrong_thai_tone_mark_is_one_error(self) -> None:
        assert mixed_error_rate("ไม่ใช่", "ไม้ใช่") == pytest.approx(1 / 6)

    def test_formatting_differences_are_not_errors(self) -> None:
        reference = "เดี๋ยว Deploy ขึ้น Production ก่อนนะ!"
        hypothesis = "เดี๋ยวdeployขึ้นproductionก่อนนะ"
        assert mixed_error_rate(reference, hypothesis) == 0.0

    def test_thai_spacing_differences_are_not_errors(self) -> None:
        assert mixed_error_rate("ไปกินข้าว", "ไป กิน ข้าว") == 0.0

    def test_thai_and_ascii_digits_match(self) -> None:
        assert mixed_error_rate("ประชุม ๙ โมง", "ประชุม 9 โมง") == 0.0

    def test_number_is_one_token(self) -> None:
        # Reference: 3 Thai characters + "100" = 4 tokens; "200" is 1 error.
        assert mixed_error_rate("ได้ 100", "ได้ 200") == pytest.approx(1 / 4)

    def test_empty_reference_is_undefined(self) -> None:
        assert mixed_error_rate("", "") is None
        assert mixed_error_rate("!!", "อะไร") is None

    def test_empty_hypothesis_deletes_everything(self) -> None:
        assert mixed_error_rate("deploy ก่อน", "") == 1.0

    def test_can_skip_normalization(self) -> None:
        assert mixed_error_rate("API", "api") == 0.0
        assert mixed_error_rate("API", "api", normalizer=str) == 1.0


class TestCharacterErrorRate:
    def test_counts_english_errors_per_letter(self) -> None:
        # 6 Thai + 6 Latin characters; "deploy" -> "deplay" is 1 substitution.
        assert character_error_rate("deploy ก่อนนะ", "deplay ก่อนนะ") == pytest.approx(1 / 12)

    def test_missing_tone_mark_is_one_deletion(self) -> None:
        assert character_error_rate("ข้าว", "ขาว") == pytest.approx(1 / 4)

    def test_ignores_spaces(self) -> None:
        assert character_error_rate("ไป กิน", "ไปกิน") == 0.0
        assert character_error_rate("set up", "setup") == 0.0

    def test_empty_reference_is_undefined(self) -> None:
        assert character_error_rate("", "abc") is None

    def test_can_skip_normalization(self) -> None:
        assert character_error_rate("A", "a", normalizer=str) == 1.0


class TestTermCounts:
    def test_recall_and_precision(self) -> None:
        counts = TermCounts(reference_terms=4, hypothesis_terms=5, matched=3)
        assert counts.recall == pytest.approx(3 / 4)
        assert counts.precision == pytest.approx(3 / 5)

    def test_undefined_without_terms(self) -> None:
        assert TermCounts().recall is None
        assert TermCounts().precision is None
        assert TermCounts(reference_terms=2).precision is None
        assert TermCounts(hypothesis_terms=2).recall is None

    def test_addition_sums_each_field(self) -> None:
        total = TermCounts(1, 2, 1) + TermCounts(3, 0, 0)
        assert total == TermCounts(reference_terms=4, hypothesis_terms=2, matched=1)
        assert total.recall == pytest.approx(1 / 4)


class TestEnglishTerms:
    def test_extracts_latin_words_in_order(self) -> None:
        assert english_terms("เดี๋ยว deploy ขึ้น production ก่อน") == ["deploy", "production"]

    def test_ignores_numbers_and_thai(self) -> None:
        assert english_terms("ได้ 100 คะแนน") == []

    def test_keeps_words_with_digits(self) -> None:
        assert english_terms("ใช้ gpt4 กับ covid19") == ["gpt4", "covid19"]


class TestMatchTerms:
    def test_order_does_not_matter(self) -> None:
        counts = match_terms(["review", "deploy"], ["deploy", "review"])
        assert counts == TermCounts(reference_terms=2, hypothesis_terms=2, matched=2)

    def test_each_occurrence_must_be_matched(self) -> None:
        counts = match_terms(["pr", "pr"], ["pr"])
        assert counts == TermCounts(reference_terms=2, hypothesis_terms=1, matched=1)

    def test_extra_hypothesis_terms_lower_precision_only(self) -> None:
        counts = match_terms(["api"], ["api", "app"])
        assert counts.recall == 1.0
        assert counts.precision == 0.5

    def test_no_terms(self) -> None:
        assert match_terms([], []) == TermCounts()


class TestMissedTerms:
    def test_lists_unmatched_reference_terms_in_order(self) -> None:
        assert missed_terms(["deploy", "review", "pr"], ["review"]) == ["deploy", "pr"]

    def test_later_repeats_are_missed_first(self) -> None:
        assert missed_terms(["pr", "merge", "pr"], ["pr", "merge"]) == ["pr"]

    def test_nothing_missed(self) -> None:
        assert missed_terms(["api"], ["api", "app"]) == []


class TestEnglishTermRecall:
    def test_term_spelled_in_thai_script_is_not_recalled(self) -> None:
        recall = english_term_recall("deploy แล้ว review PR", "ดีพลอยแล้ว review PR")
        assert recall == pytest.approx(2 / 3)

    def test_case_and_punctuation_do_not_matter(self) -> None:
        assert english_term_recall("ใช้ API ตัวใหม่", "ใช้api, ตัวใหม่") == 1.0

    def test_translated_term_is_not_recalled(self) -> None:
        assert english_term_recall("ส่ง email หน่อย", "ส่งอีเมลหน่อย") == 0.0

    def test_undefined_without_english_in_reference(self) -> None:
        assert english_term_recall("ไปกินข้าว", "ไป eat ข้าว") is None


class TestEnglishDensity:
    def test_thai_only_is_zero(self) -> None:
        assert english_density("ไปกินข้าวกัน") == 0.0

    def test_english_only_is_one(self) -> None:
        assert english_density("deploy to production") == 1.0

    def test_counts_latin_letters_against_thai_characters(self) -> None:
        # 6 Latin letters, 4 Thai characters (ก ่ อ น).
        assert english_density("deploy ก่อน") == pytest.approx(6 / 10)

    def test_ignores_digits_and_other_scripts(self) -> None:
        # "gpt4" has 3 letters; "2" and "привет" are not counted.
        assert english_density("ใช้ gpt4 2 รอบ привет") == pytest.approx(3 / 9)

    def test_text_without_letters_is_zero(self) -> None:
        assert english_density("") == 0.0
        assert english_density("2026") == 0.0


class TestDensityBucket:
    @pytest.mark.parametrize(
        ("density", "bucket"),
        [
            (0.0, DensityBucket.NONE),
            (0.001, DensityBucket.LOW),
            (0.2, DensityBucket.LOW),
            (0.2001, DensityBucket.MEDIUM),
            (0.5, DensityBucket.MEDIUM),
            (0.5001, DensityBucket.HIGH),
            (1.0, DensityBucket.HIGH),
        ],
    )
    def test_boundaries(self, density: float, bucket: DensityBucket) -> None:
        assert DensityBucket.of(density) is bucket

    def test_boundaries_hold_for_computed_ratios(self) -> None:
        # Exactly 20% and 50% English, computed by division.
        assert DensityBucket.of(english_density("ab" + "ก" * 8)) is DensityBucket.LOW
        assert DensityBucket.of(english_density("abc กขค")) is DensityBucket.MEDIUM

    def test_labels_follow_the_readme(self) -> None:
        assert [bucket.value for bucket in DensityBucket] == ["0%", "1-20%", "21-50%", ">50%"]

    @given(st.floats(min_value=0.0, max_value=1.0))
    def test_every_density_has_exactly_one_bucket(self, density: float) -> None:
        bucket = DensityBucket.of(density)
        bounds = {
            DensityBucket.NONE: (density == 0.0),
            DensityBucket.LOW: (0.0 < density <= 0.2),
            DensityBucket.MEDIUM: (0.2 < density <= 0.5),
            DensityBucket.HIGH: (density > 0.5),
        }
        assert [b for b, inside in bounds.items() if inside] == [bucket]


class TestScoreUtterance:
    def test_combines_every_metric(self) -> None:
        score = score_utterance("เดี๋ยว Deploy ขึ้น Production ก่อน", "เดี๋ยวดีพลอยขึ้น production ก่อน")
        assert score.reference == "เดี๋ยว deploy ขึ้น production ก่อน"
        assert score.hypothesis == "เดี๋ยวดีพลอยขึ้น production ก่อน"
        # Reference: 14 Thai characters + 2 words; deploy -> ดีพลอย costs 6.
        assert score.mer == EditCounts(matches=15, substitutions=1, insertions=5)
        assert score.terms == TermCounts(reference_terms=2, hypothesis_terms=1, matched=1)
        assert score.missed_terms == ("deploy",)
        assert score.english_density == pytest.approx(16 / 30)
        assert score.density_bucket is DensityBucket.HIGH

    def test_cer_ignores_spaces(self) -> None:
        score = score_utterance("set up ระบบ", "setup ระบบ")
        assert score.cer == EditCounts(matches=9)
        # MER counts words: "set up" -> "setup" is a substitution and a deletion.
        assert score.mer.errors == 2

    def test_empty_reference(self) -> None:
        score = score_utterance("", "สวัสดี")
        assert score.mer.error_rate is None
        assert score.mer.insertions == len("สวัสดี")
        assert score.terms.recall is None
        assert score.density_bucket is DensityBucket.NONE

    def test_matches_the_single_metric_functions(self) -> None:
        reference, hypothesis = "ส่ง Email ให้ทีม QA", "ส่งอีเมลให้ทีม qa"
        score = score_utterance(reference, hypothesis)
        assert score.mer.error_rate == mixed_error_rate(reference, hypothesis)
        assert score.cer.error_rate == character_error_rate(reference, hypothesis)
        assert score.terms.recall == english_term_recall(reference, hypothesis)

    def test_can_skip_normalization(self) -> None:
        score = score_utterance("API", "api", normalizer=str)
        assert score.reference == "API"
        assert score.mer.substitutions == 1


class TestProperties:
    @given(st.text())
    def test_hypothesis_equal_to_reference_scores_zero(self, text: str) -> None:
        expected = 0.0 if normalize(text) else None
        assert mixed_error_rate(text, text) == expected
        assert character_error_rate(text, text) == expected

    @given(st.text(), st.text())
    def test_rates_are_non_negative_or_undefined(self, reference: str, hypothesis: str) -> None:
        for rate in (
            mixed_error_rate(reference, hypothesis),
            character_error_rate(reference, hypothesis),
        ):
            assert rate is None or rate >= 0.0

    @given(term_lists, term_lists)
    def test_term_counts_are_consistent(self, reference: list[str], hypothesis: list[str]) -> None:
        counts = match_terms(reference, hypothesis)
        assert 0 <= counts.matched <= min(len(reference), len(hypothesis))
        assert counts.matched == match_terms(hypothesis, reference).matched
        assert len(missed_terms(reference, hypothesis)) == len(reference) - counts.matched

    @given(term_lists)
    def test_all_terms_recalled_from_themselves(self, terms: list[str]) -> None:
        assert missed_terms(terms, terms) == []
        assert match_terms(terms, terms).matched == len(terms)

    @given(st.text())
    def test_density_is_a_share(self, text: str) -> None:
        assert 0.0 <= english_density(normalize(text)) <= 1.0

    @given(st.text(min_size=1))
    def test_empty_hypothesis_scores_one(self, reference: str) -> None:
        if normalize(reference):
            assert mixed_error_rate(reference, "") == 1.0
            assert character_error_rate(reference, "") == 1.0
