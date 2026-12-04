import unicodedata

import pytest
from hypothesis import given
from hypothesis import strategies as st

from thai_codeswitch_asr.normalize import (
    STEPS,
    fold_fullwidth,
    lowercase,
    normalize,
    remove_format_characters,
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

    @given(st.text())
    def test_output_is_nfc(self, text: str) -> None:
        assert unicodedata.is_normalized("NFC", normalize(text))

    @given(st.text())
    def test_output_has_no_format_characters_or_non_ascii_digits(self, text: str) -> None:
        result = normalize(text)
        assert all(unicodedata.category(char) != "Cf" for char in result)
        assert all(char.isascii() for char in result if char.isdecimal())

    @given(st.text())
    def test_is_idempotent(self, text: str) -> None:
        once = normalize(text)
        assert normalize(once) == once
