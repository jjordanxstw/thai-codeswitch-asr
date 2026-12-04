from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

from thai_codeswitch_asr.align import EditCounts
from thai_codeswitch_asr.analysis import (
    TermError,
    analyze,
    error_regions,
    join_tokens,
    show,
)
from thai_codeswitch_asr.metrics import score_utterance
from thai_codeswitch_asr.normalize import normalize
from thai_codeswitch_asr.tokens import TokenKind, tokenize

MAI_EK = "\N{THAI CHARACTER MAI EK}"
MAI_THO = "\N{THAI CHARACTER MAI THO}"


def regions(reference: str, hypothesis: str) -> list[tuple[str, str]]:
    return [
        (join_tokens(region.reference), join_tokens(region.hypothesis))
        for region in error_regions(reference, hypothesis)
    ]


class TestShow:
    def test_plain_text_is_unchanged(self) -> None:
        assert show("deploy") == "deploy"
        assert show("ก่อน") == "ก่อน"

    def test_leading_combining_mark_gets_a_dotted_circle(self) -> None:
        assert show(MAI_THO + "น") == "\N{DOTTED CIRCLE}" + MAI_THO + "น"

    def test_empty_text(self) -> None:
        assert show("") == "(nothing)"


class TestJoinTokens:
    @pytest.mark.parametrize(
        "text",
        ["เดี๋ยว deploy ขึ้น production ก่อน", "review pr 2 ครั้ง", "ไปกินข้าว", ""],
    )
    def test_rebuilds_normalized_text_without_spaces_inside_thai(self, text: str) -> None:
        assert join_tokens(tokenize(text)) == text

    def test_thai_words_lose_their_spaces(self) -> None:
        assert join_tokens(tokenize("ไป กิน ข้าว")) == "ไปกินข้าว"


class TestErrorRegions:
    def test_identical_texts_have_none(self) -> None:
        assert error_regions("deploy ก่อน", "deploy ก่อน") == []

    def test_transliteration(self) -> None:
        assert regions("เดี๋ยว deploy ขึ้น", "เดี๋ยวดีพลอยขึ้น") == [("deploy", "ดีพลอย")]

    def test_separate_errors_are_separate_regions(self) -> None:
        assert regions("review pr แล้ว merge", "รีวิว pr แล้ว marge") == [
            ("review", "รีวิว"),
            ("merge", "marge"),
        ]

    def test_deletion_and_insertion(self) -> None:
        assert regions("ไป deploy", "ไป") == [("deploy", "")]
        assert regions("ไป", "ไป ok") == [("", "ok")]

    def test_error_at_the_start(self) -> None:
        assert regions("ข้าว", "ขาว") == [(MAI_THO, "")]


class TestTermError:
    @pytest.mark.parametrize(
        ("hypothesis", "kind"),
        [
            ("ดีพลอย", TermError.THAI_SCRIPT),
            ("deployed", TermError.OTHER_WORD),
            ("2", TermError.OTHER_WORD),
            ("ดี ploy", TermError.OTHER_WORD),
            ("", TermError.LEFT_OUT),
        ],
    )
    def test_classifies_the_replacement(self, hypothesis: str, kind: TermError) -> None:
        assert TermError.of(tokenize(hypothesis)) is kind


class TestAnalyze:
    def test_counts_errors_by_script(self) -> None:
        analysis = analyze([("deploy ก่อน 2", "ดีพลอย ก่อน 3"), ("ไป", "ไป ok")])
        assert analysis.by_script[TokenKind.LATIN] == EditCounts(substitutions=1, insertions=1)
        assert analysis.by_script[TokenKind.THAI] == EditCounts(matches=6, insertions=5)
        assert analysis.by_script[TokenKind.NUMBER] == EditCounts(substitutions=1)
        assert analysis.by_script[TokenKind.OTHER] == EditCounts()

    def test_same_script_substitutions(self) -> None:
        analysis = analyze([("ข้าว merge 15", "ข่าว marge 50"), ("ไม้", "ไม่"), ("deploy", "ดี")])
        assert analysis.substitutions[TokenKind.THAI] == Counter({(MAI_THO, MAI_EK): 2})
        assert analysis.substitutions[TokenKind.LATIN] == Counter({("merge", "marge"): 1})
        assert analysis.substitutions[TokenKind.NUMBER] == Counter({("15", "50"): 1})

    def test_english_term_errors_and_confusions(self) -> None:
        analysis = analyze(
            [
                ("เดี๋ยว deploy ขึ้น production", "เดี๋ยวดีพลอยขึ้น"),
                ("review pr แล้ว merge", "รีวิว pr แล้ว marge"),
                ("deploy ก่อน", "ดีพลอย ก่อน"),
            ]
        )
        assert analysis.term_errors == Counter(
            {TermError.THAI_SCRIPT: 3, TermError.LEFT_OUT: 1, TermError.OTHER_WORD: 1}
        )
        assert analysis.term_confusions == Counter(
            {
                ("deploy", "ดีพลอย"): 2,
                ("production", ""): 1,
                ("review", "รีวิว"): 1,
                ("merge", "marge"): 1,
            }
        )

    def test_regions_without_english_are_not_term_confusions(self) -> None:
        analysis = analyze([("ข้าว", "ขาว")])
        assert analysis.term_confusions == Counter()
        assert analysis.term_errors == Counter()

    def test_nothing_to_analyze(self) -> None:
        analysis = analyze([])
        assert all(counts == EditCounts() for counts in analysis.by_script.values())
        assert list(analysis.by_script) == list(TokenKind)


UNITS = ["ก", "ข", "่", "้", "า", " ", "deploy", "pr", "2"]
TEXT = st.lists(st.sampled_from(UNITS), max_size=12).map("".join)


@given(reference=TEXT, hypothesis=TEXT)
def test_script_counts_add_up_to_the_mer_counts(reference: str, hypothesis: str) -> None:
    reference, hypothesis = normalize(reference), normalize(hypothesis)
    analysis = analyze([(reference, hypothesis)])
    total = sum(analysis.by_script.values(), EditCounts())
    assert total == score_utterance(reference, hypothesis, normalizer=str).mer
