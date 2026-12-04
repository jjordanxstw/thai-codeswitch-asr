import unicodedata

import pytest
from hypothesis import given
from hypothesis import strategies as st

from thai_codeswitch_asr._script import is_thai_character
from thai_codeswitch_asr.normalize import (
    STEPS,
    fix_thai_typing_errors,
    fold_fullwidth,
    lowercase,
    normalize,
    normalize_spacing,
    remove_format_characters,
    remove_punctuation,
    to_ascii_digits,
    to_nfc,
)

ZERO_WIDTH_SPACE = "\N{ZERO WIDTH SPACE}"
NO_BREAK_SPACE = "\N{NO-BREAK SPACE}"
FULLWIDTH_API = (
    "\N{FULLWIDTH LATIN CAPITAL LETTER A}"
    "\N{FULLWIDTH LATIN CAPITAL LETTER P}"
    "\N{FULLWIDTH LATIN CAPITAL LETTER I}"
)
MAI_EK = "\N{THAI CHARACTER MAI EK}"
SARA_U = "\N{THAI CHARACTER SARA U}"


class TestRemoveFormatCharacters:
    @pytest.mark.parametrize(
        "char",
        [
            pytest.param(ZERO_WIDTH_SPACE, id="zero-width-space"),
            pytest.param("\N{ZERO WIDTH NON-JOINER}", id="zero-width-non-joiner"),
            pytest.param("\N{ZERO WIDTH JOINER}", id="zero-width-joiner"),
            pytest.param("\N{WORD JOINER}", id="word-joiner"),
            pytest.param("\N{ZERO WIDTH NO-BREAK SPACE}", id="byte-order-mark"),
            pytest.param("\N{SOFT HYPHEN}", id="soft-hyphen"),
            pytest.param("\N{LEFT-TO-RIGHT MARK}", id="left-to-right-mark"),
        ],
    )
    def test_removes_invisible_character(self, char: str) -> None:
        assert remove_format_characters(f"ทด{char}สอบ") == "ทดสอบ"

    def test_removes_zero_width_space_used_as_thai_word_break(self) -> None:
        text = ZERO_WIDTH_SPACE.join(["เดี๋ยว", "deploy", "ก่อน"])
        assert remove_format_characters(text) == "เดี๋ยวdeployก่อน"

    def test_keeps_visible_whitespace(self) -> None:
        text = f"a b{NO_BREAK_SPACE}c"
        assert remove_format_characters(text) == text


class TestFoldFullwidth:
    def test_folds_letters_digits_and_punctuation(self) -> None:
        text = FULLWIDTH_API + "\N{FULLWIDTH DIGIT ONE}\N{FULLWIDTH EXCLAMATION MARK}"
        assert fold_fullwidth(text) == "API1!"

    def test_leaves_thai_and_ascii_unchanged(self) -> None:
        assert fold_fullwidth("ราคา API 100") == "ราคา API 100"


class TestLowercase:
    def test_lowercases_english(self) -> None:
        assert lowercase("Deploy ขึ้น Production") == "deploy ขึ้น production"

    def test_leaves_thai_unchanged(self) -> None:
        text = "ภาษาไทยไม่มีตัวพิมพ์ใหญ่"
        assert lowercase(text) == text


class TestToNfc:
    def test_composes_decomposed_latin(self) -> None:
        decomposed = "cafe\N{COMBINING ACUTE ACCENT}"
        assert to_nfc(decomposed) == "caf\N{LATIN SMALL LETTER E WITH ACUTE}"

    def test_orders_thai_below_vowel_before_tone_mark(self) -> None:
        # SARA U (combining class 103) must precede MAI EK (107) in NFC.
        assert to_nfc("ป" + MAI_EK + SARA_U) == "ป" + SARA_U + MAI_EK

    def test_keeps_sara_am_composed(self) -> None:
        # NFKC would split SARA AM into NIKHAHIT + SARA AA; NFC must not.
        assert to_nfc("น้ำ") == "น้ำ"
        assert len(to_nfc("น้ำ")) == 3


class TestToAsciiDigits:
    def test_converts_every_thai_digit(self) -> None:
        assert to_ascii_digits("๐๑๒๓๔๕๖๗๘๙") == "0123456789"

    def test_converts_digits_inside_thai_text(self) -> None:
        assert to_ascii_digits("ประชุม ๙ โมง") == "ประชุม 9 โมง"

    def test_converts_other_decimal_digits(self) -> None:
        arabic_indic = "\N{ARABIC-INDIC DIGIT THREE}\N{ARABIC-INDIC DIGIT FOUR}"
        assert to_ascii_digits(arabic_indic) == "34"

    def test_leaves_superscripts_alone(self) -> None:
        assert to_ascii_digits("m\N{SUPERSCRIPT TWO}") == "m\N{SUPERSCRIPT TWO}"


MAI_THO = "\N{THAI CHARACTER MAI THO}"
SARA_AM = "\N{THAI CHARACTER SARA AM}"
SARA_AA = "\N{THAI CHARACTER SARA AA}"
SARA_II = "\N{THAI CHARACTER SARA II}"
SARA_I = "\N{THAI CHARACTER SARA I}"
NIKHAHIT = "\N{THAI CHARACTER NIKHAHIT}"
THANTHAKHAT = "\N{THAI CHARACTER THANTHAKHAT}"
PHINTHU = "\N{THAI CHARACTER PHINTHU}"

# Text drawn mostly from the Thai block, so property tests reach the Thai rules.
thai_heavy_text = st.text(
    alphabet=st.one_of(
        st.characters(min_codepoint=0x0E00, max_codepoint=0x0E7F),
        st.sampled_from(["a", "B", "1", " ", ".", ",", "'", "-", ZERO_WIDTH_SPACE]),
    )
)


class TestFixThaiTypingErrors:
    def test_joins_two_sara_e_into_sara_ae(self) -> None:
        assert fix_thai_typing_errors("เเก้ไข") == "แก้ไข"

    def test_keeps_a_single_sara_e(self) -> None:
        assert fix_thai_typing_errors("เก่ง") == "เก่ง"

    def test_composes_nikhahit_and_sara_aa_into_sara_am(self) -> None:
        assert fix_thai_typing_errors("ท" + NIKHAHIT + SARA_AA) == "ท" + SARA_AM

    @pytest.mark.parametrize(
        "typed",
        [
            pytest.param("น" + NIKHAHIT + MAI_THO + SARA_AA, id="tone-between-parts"),
            pytest.param("น" + MAI_THO + NIKHAHIT + SARA_AA, id="tone-before-parts"),
            pytest.param("น" + SARA_AM + MAI_THO, id="tone-after-sara-am"),
        ],
    )
    def test_spellings_of_nam_become_standard(self, typed: str) -> None:
        assert fix_thai_typing_errors(typed) == "น" + MAI_THO + SARA_AM == "น้ำ"

    def test_moves_tone_mark_after_above_vowel(self) -> None:
        assert fix_thai_typing_errors("ท" + MAI_THO + SARA_II) == "ที้"

    def test_moves_thanthakhat_after_vowel(self) -> None:
        typed = "สิทธ" + THANTHAKHAT + SARA_I
        assert fix_thai_typing_errors(typed) == "สิทธิ์"

    def test_drops_a_repeated_tone_mark(self) -> None:
        assert fix_thai_typing_errors("ก" + MAI_EK + MAI_EK + "อน") == "ก่อน"

    def test_drops_a_repeated_vowel_mark(self) -> None:
        assert fix_thai_typing_errors("ท" + SARA_I + SARA_I) == "ทิ"

    def test_handles_errors_that_create_new_errors(self) -> None:
        # Moving the tone mark in front of SARA AM puts two tone marks together.
        typed = "น" + MAI_THO + SARA_AM + MAI_THO
        assert fix_thai_typing_errors(typed) == "น้ำ"

    @pytest.mark.parametrize(
        "word",
        ["น้ำ", "แก้ไข", "สิทธิ์", "ที่", "ปุ่ม", "กำลัง", "เดี๋ยว", "ก็", "ฤๅษี", "ค่ำ"],
    )
    def test_leaves_correct_spelling_unchanged(self, word: str) -> None:
        assert fix_thai_typing_errors(word) == word

    def test_keeps_marks_in_canonical_order_after_moving_them(self) -> None:
        # Moving MAI EK after SARA I puts it before PHINTHU, which has a lower
        # combining class, so NFC has to reorder the pair.
        typed = "ท" + MAI_EK + SARA_I + PHINTHU
        assert fix_thai_typing_errors(typed) == "ท" + SARA_I + PHINTHU + MAI_EK

    def test_leaves_latin_text_unchanged(self) -> None:
        assert fix_thai_typing_errors("deploy production") == "deploy production"

    @given(thai_heavy_text)
    def test_is_idempotent(self, text: str) -> None:
        once = fix_thai_typing_errors(text)
        assert fix_thai_typing_errors(once) == once

    @given(thai_heavy_text)
    def test_never_makes_text_longer(self, text: str) -> None:
        assert len(fix_thai_typing_errors(text)) <= len(text)

    @given(thai_heavy_text)
    def test_output_is_nfc(self, text: str) -> None:
        assert unicodedata.is_normalized("NFC", fix_thai_typing_errors(text))


class TestRemovePunctuation:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("ok,thanks", "ok thanks", id="comma"),
            pytest.param("จริงเหรอ?", "จริงเหรอ ", id="question-mark"),
            pytest.param('"deploy"', " deploy ", id="quotes"),
            pytest.param("real-time", "real time", id="hyphen"),
            pytest.param("ci/cd", "ci cd", id="slash"),
            pytest.param("50%", "50 ", id="percent-sign"),
            pytest.param("฿100", " 100", id="baht-sign"),
            pytest.param("ok 👍", "ok  ", id="emoji"),
            pytest.param("m\N{SUPERSCRIPT TWO}", "m ", id="superscript"),
            pytest.param("๏ข่าว๚ะ", " ข่าว ะ", id="thai-punctuation"),
        ],
    )
    def test_replaces_punctuation_and_symbols_with_spaces(self, text: str, expected: str) -> None:
        assert remove_punctuation(text) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("1,000", "1000", id="thousands"),
            pytest.param("12,345,678", "12345678", id="millions"),
            pytest.param("1,500.75", "1500.75", id="with-decimals"),
            pytest.param("1,5", "1 5", id="not-a-group-of-three"),
            pytest.param("1,0000", "1 0000", id="group-of-four"),
            pytest.param("a,000", "a 000", id="no-digit-before"),
        ],
    )
    def test_removes_only_commas_that_group_thousands(self, text: str, expected: str) -> None:
        assert remove_punctuation(text) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("3.5", "3.5", id="decimal"),
            pytest.param("v2.0.1", "v2.0.1", id="version"),
            pytest.param("node.js", "node js", id="between-letters"),
            pytest.param("เสร็จแล้ว.", "เสร็จแล้ว ", id="full-stop"),
            pytest.param("5.", "5 ", id="after-last-digit"),
            pytest.param(".5", " 5", id="before-first-digit"),
        ],
    )
    def test_keeps_points_only_between_digits(self, text: str, expected: str) -> None:
        assert remove_punctuation(text) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("don't", "dont", id="ascii-apostrophe"),
            pytest.param("don\N{RIGHT SINGLE QUOTATION MARK}t", "dont", id="typographic"),
            pytest.param("'quoted'", " quoted ", id="quote-marks"),
        ],
    )
    def test_removes_apostrophes_inside_words_only(self, text: str, expected: str) -> None:
        assert remove_punctuation(text) == expected

    def test_treats_paiyannoi_as_punctuation(self) -> None:
        assert remove_punctuation("กรุงเทพฯ") == "กรุงเทพ "

    def test_keeps_the_repetition_mark(self) -> None:
        assert remove_punctuation("ดีๆ") == "ดีๆ"

    def test_keeps_thai_combining_marks(self) -> None:
        text = "เดี๋ยวนี้ น้ำ สิทธิ์"
        assert remove_punctuation(text) == text

    def test_keeps_whitespace(self) -> None:
        assert remove_punctuation("a\tb\nc") == "a\tb\nc"


class TestNormalizeSpacing:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("ใช้api", "ใช้ api", id="thai-then-latin"),
            pytest.param("apiตัวใหม่", "api ตัวใหม่", id="latin-then-thai"),
            pytest.param("ราคา100บาท", "ราคา 100 บาท", id="digits"),
            pytest.param("เวอร์ชัน3.5ครับ", "เวอร์ชัน 3.5 ครับ", id="decimal"),
            pytest.param("deployขึ้นproductionก่อน", "deploy ขึ้น production ก่อน", id="several"),
        ],
    )
    def test_separates_thai_from_latin_and_digits(self, text: str, expected: str) -> None:
        assert normalize_spacing(text) == expected

    def test_keeps_spaces_between_thai_phrases(self) -> None:
        assert normalize_spacing("ไปกินข้าว แล้วค่อยกลับ") == "ไปกินข้าว แล้วค่อยกลับ"

    def test_does_not_split_thai_words(self) -> None:
        assert normalize_spacing("เดี๋ยวนี้") == "เดี๋ยวนี้"

    def test_keeps_latin_letters_and_digits_together(self) -> None:
        assert normalize_spacing("covid19 gpt4") == "covid19 gpt4"

    def test_keeps_latin_combining_mark_with_its_letter(self) -> None:
        text = "ร้านcafe\N{COMBINING ACUTE ACCENT}"
        assert normalize_spacing(text) == "ร้าน cafe\N{COMBINING ACUTE ACCENT}"

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("ดีๆ", "ดี ๆ", id="attached"),
            pytest.param("ดี ๆ", "ดี ๆ", id="already-spaced"),
            pytest.param("เด็กๆชอบ", "เด็ก ๆ ชอบ", id="followed-by-word"),
            pytest.param("ต่าง  ๆ  นานา", "ต่าง ๆ นานา", id="extra-spaces"),
            pytest.param("testๆ", "test ๆ", id="after-latin"),
        ],
    )
    def test_puts_one_space_around_the_repetition_mark(self, text: str, expected: str) -> None:
        assert normalize_spacing(text) == expected

    def test_collapses_and_strips_whitespace(self) -> None:
        text = f"  a\t\tb\n c{NO_BREAK_SPACE}d\N{IDEOGRAPHIC SPACE}e  "
        assert normalize_spacing(text) == "a b c d e"

    def test_empty_and_blank_text_become_empty(self) -> None:
        assert normalize_spacing("") == ""
        assert normalize_spacing(" \t\n") == ""


class TestIsThaiCharacter:
    @pytest.mark.parametrize("char", ["ก", "ฮ", "ะ", "ั", "ำ", "เ", "ๆ", "่", "์", "ฯ"])
    def test_accepts_thai_letters_vowels_and_marks(self, char: str) -> None:
        assert is_thai_character(char)

    @pytest.mark.parametrize("char", ["๑", "฿", "๏", "๚", "a", "1", " ", "."])
    def test_rejects_digits_symbols_and_other_scripts(self, char: str) -> None:
        assert not is_thai_character(char)


class TestNormalizePipeline:
    def test_applies_steps_in_order(self) -> None:
        text = f"{FULLWIDTH_API}{ZERO_WIDTH_SPACE} ๒ ตัว"
        expected = text
        for step in STEPS:
            expected = step(expected)
        assert normalize(text) == expected == "api 2 ตัว"

    def test_removes_format_characters_before_nfc(self) -> None:
        # A zero-width space between two marks would stop NFC reordering them.
        text = "ป" + MAI_EK + ZERO_WIDTH_SPACE + SARA_U
        assert normalize(text) == "ป" + SARA_U + MAI_EK

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param(
                "เดี๋ยว Deploy ขึ้น Production ก่อน แล้วค่อย Review PR นะ",
                "เดี๋ยว deploy ขึ้น production ก่อน แล้วค่อย review pr นะ",
                id="code-switched-sentence",
            ),
            pytest.param(
                "ประชุม๙โมงนะครับ, อย่าลืมเปิดZoom!",
                "ประชุม 9 โมงนะครับ อย่าลืมเปิด zoom",
                id="thai-digit-and-attached-english",
            ),
            pytest.param(
                "งบ ๑,๒๐๐,๐๐๐ บาท (ประมาณ 1.2 ล้าน)",
                "งบ 1200000 บาท ประมาณ 1.2 ล้าน",
                id="numbers",
            ),
            pytest.param(
                "เด็กๆชอบใช้ ChatGPT ทำการบ้านเเล้ว",
                "เด็ก ๆ ชอบใช้ chatgpt ทำการบ้านแล้ว",
                id="repetition-mark-and-typing-variant",
            ),
            pytest.param(
                "ไป\N{ZERO WIDTH SPACE}กรุงเทพฯ\N{ZERO WIDTH SPACE}กัน",
                "ไปกรุงเทพ กัน",
                id="zero-width-space-and-paiyannoi",
            ),
            pytest.param("", "", id="empty"),
            pytest.param(" ... !!! ", "", id="punctuation-only"),
        ],
    )
    def test_normalizes_realistic_transcripts(self, text: str, expected: str) -> None:
        assert normalize(text) == expected

    @pytest.mark.parametrize(
        ("left", "right"),
        [
            pytest.param("ดีๆ", "ดี ๆ", id="repetition-mark-spacing"),
            pytest.param("Deploy!", "deploy", id="case-and-punctuation"),
            pytest.param("เเก้", "แก้", id="typing-variant"),
            pytest.param("๒๐๒๖", "2026", id="thai-digits"),
            pytest.param("ใช้API", "ใช้ api", id="script-boundary"),
        ],
    )
    def test_equivalent_spellings_normalize_to_the_same_text(self, left: str, right: str) -> None:
        assert normalize(left) == normalize(right)

    @given(st.text())
    def test_output_is_nfc(self, text: str) -> None:
        assert unicodedata.is_normalized("NFC", normalize(text))

    @given(st.text())
    def test_output_has_no_extra_spaces_or_uppercase(self, text: str) -> None:
        result = normalize(text)
        assert result == result.strip()
        assert "  " not in result
        assert all(char == " " for char in result if char.isspace())
        assert result == result.lower()

    @given(st.text())
    def test_output_has_no_format_characters_or_non_ascii_digits(self, text: str) -> None:
        result = normalize(text)
        assert all(unicodedata.category(char) != "Cf" for char in result)
        assert all(char.isascii() for char in result if char.isdecimal())

    @given(st.text())
    def test_is_idempotent(self, text: str) -> None:
        once = normalize(text)
        assert normalize(once) == once

    @given(thai_heavy_text)
    def test_is_idempotent_on_thai_text(self, text: str) -> None:
        once = normalize(text)
        assert normalize(once) == once
