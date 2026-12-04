import pytest
from hypothesis import given
from hypothesis import strategies as st

from thai_codeswitch_asr.metrics import (
    TermCounts,
    cer_units,
    character_error_rate,
    english_term_recall,
    english_terms,
    match_terms,
    mer_units,
    missed_terms,
    mixed_error_rate,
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

    @given(st.text(min_size=1))
    def test_empty_hypothesis_scores_one(self, reference: str) -> None:
        if normalize(reference):
            assert mixed_error_rate(reference, "") == 1.0
            assert character_error_rate(reference, "") == 1.0
