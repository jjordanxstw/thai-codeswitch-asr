import re
import unicodedata

import pytest
from hypothesis import given
from hypothesis import strategies as st

from thai_codeswitch_asr._script import is_latin_letter
from thai_codeswitch_asr.normalize import normalize
from thai_codeswitch_asr.tokens import Token, TokenKind, tokenize

THAI = TokenKind.THAI
LATIN = TokenKind.LATIN
NUMBER = TokenKind.NUMBER
OTHER = TokenKind.OTHER


def texts(text: str) -> list[str]:
    return [token.text for token in tokenize(text)]


def kinds(text: str) -> list[TokenKind]:
    return [token.kind for token in tokenize(text)]


class TestThaiCharacters:
    def test_every_thai_code_point_is_a_token(self) -> None:
        assert tokenize("น้ำ") == [Token("น", THAI), Token("้", THAI), Token("ำ", THAI)]

    def test_leading_vowels_and_marks_are_separate_tokens(self) -> None:
        assert texts("เดี๋ยว") == ["เ", "ด", "ี", "๋", "ย", "ว"]

    def test_spaces_between_thai_phrases_are_dropped(self) -> None:
        assert texts("ไป กิน") == ["ไ", "ป", "ก", "ิ", "น"]

    def test_repetition_mark_is_a_thai_token(self) -> None:
        assert tokenize("ดี ๆ")[-1] == Token("ๆ", THAI)


class TestWords:
    def test_latin_word_is_one_token(self) -> None:
        assert tokenize("deploy") == [Token("deploy", LATIN)]

    @pytest.mark.parametrize("word", ["covid19", "gpt4", "5g", "mp3", "v2.0.1", "café"])
    def test_word_with_latin_letters_is_latin(self, word: str) -> None:
        assert tokenize(word) == [Token(word, LATIN)]

    @pytest.mark.parametrize("number", ["0", "2026", "3.5", "1.2.3"])
    def test_digits_and_decimal_points_are_a_number(self, number: str) -> None:
        assert tokenize(number) == [Token(number, NUMBER)]

    def test_thai_digits_are_a_number_if_not_normalized(self) -> None:
        assert tokenize("๒๐๒๖") == [Token("๒๐๒๖", NUMBER)]

    def test_word_in_another_script_is_other(self) -> None:
        assert tokenize("привет") == [Token("привет", OTHER)]

    def test_latin_word_attached_to_thai_is_split_off(self) -> None:
        assert texts("ใช้api") == ["ใ", "ช", "้", "api"]

    def test_point_outside_a_number_is_its_own_token(self) -> None:
        assert tokenize("node.js") == [Token("node", LATIN), Token(".", OTHER), Token("js", LATIN)]

    def test_point_at_the_end_of_a_number_is_its_own_token(self) -> None:
        assert tokenize("5.") == [Token("5", NUMBER), Token(".", OTHER)]

    def test_punctuation_left_in_unnormalized_text_is_other(self) -> None:
        assert tokenize("ok, thanks!") == [
            Token("ok", LATIN),
            Token(",", OTHER),
            Token("thanks", LATIN),
            Token("!", OTHER),
        ]


class TestMixedText:
    def test_code_switched_sentence(self) -> None:
        text = normalize("เดี๋ยว Deploy ขึ้น Production ก่อนนะ")
        tokens = tokenize(text)
        assert [token.text for token in tokens if token.kind is LATIN] == ["deploy", "production"]
        assert sum(token.kind is THAI for token in tokens) == len("เดี๋ยวขึ้นก่อนนะ")
        assert len(tokens) == len("เดี๋ยวขึ้นก่อนนะ") + 2

    def test_numbers_and_words_keep_their_order(self) -> None:
        assert tokenize("ประชุม 9 โมง zoom") == [
            *(Token(char, THAI) for char in "ประชุม"),
            Token("9", NUMBER),
            *(Token(char, THAI) for char in "โมง"),
            Token("zoom", LATIN),
        ]

    @pytest.mark.parametrize("text", ["", " ", " \t\n "])
    def test_empty_or_blank_text_has_no_tokens(self, text: str) -> None:
        assert tokenize(text) == []


class TestProperties:
    @given(st.text())
    def test_tokens_cover_every_non_space_character_in_order(self, text: str) -> None:
        assert "".join(texts(text)) == "".join(text.split())

    @given(st.text())
    def test_tokens_contain_no_whitespace(self, text: str) -> None:
        assert all(token and not any(char.isspace() for char in token) for token in texts(text))

    @given(st.text())
    def test_kinds_match_their_definitions(self, text: str) -> None:
        for token in tokenize(text):
            if token.kind is THAI:
                assert len(token.text) == 1
            elif token.kind is NUMBER:
                assert re.fullmatch(r"\d+(\.\d+)*", token.text)
            elif token.kind is LATIN:
                assert any(is_latin_letter(char) for char in token.text)

    @given(st.text())
    def test_normalized_text_has_no_punctuation_tokens(self, text: str) -> None:
        for token in tokenize(normalize(text)):
            without_points = token.text.replace(".", "")
            assert without_points
            assert all(unicodedata.category(char)[0] in "LMN" for char in without_points)


class TestIsLatinLetter:
    @pytest.mark.parametrize("char", ["a", "Z", "é", "ß", "ø"])
    def test_accepts_latin_letters(self, char: str) -> None:
        assert is_latin_letter(char)

    @pytest.mark.parametrize("char", ["ก", "я", "1", ".", " ", "日"])
    def test_rejects_other_characters(self, char: str) -> None:
        assert not is_latin_letter(char)
