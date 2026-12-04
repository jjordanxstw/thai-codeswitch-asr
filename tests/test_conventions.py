import pytest

from thai_codeswitch_asr.conventions import ConventionProblem, find_convention_problems


def kinds(text: str) -> list[tuple[str, str]]:
    return [(problem.kind, problem.text) for problem in find_convention_problems(text)]


class TestFindConventionProblems:
    @pytest.mark.parametrize(
        "text",
        [
            "เดี๋ยว deploy ขึ้น production ก่อน แล้วค่อย review PR นะ",
            "ประชุม 9 โมง",
            "โตขึ้น 50 เปอร์เซ็นต์",
            "ราคา 1,500 บาท",
            "version 2.0.1 ออกแล้ว",
            "เด็ก ๆ ชอบ Node.js",
            "follow-up กับลูกค้า",
            "ไปกินข้าว.",
            "ทุกคน, ok?",
            "API กับ AWS",
            "อ่านหนังสือ",
            "umbrella กับ hummus",
        ],
    )
    def test_clean_text(self, text: str) -> None:
        assert find_convention_problems(text) == []

    @pytest.mark.parametrize(
        ("text", "found"),
        [
            ("[noise] ไป", ("tag or brackets", "[noise]")),
            ("ไป (หัวเราะ) นะ", ("tag or brackets", "(หัวเราะ)")),
            ("ไป <unk>", ("tag or brackets", "<unk>")),
            ("ไป ] นะ", ("tag or brackets", "]")),
            ("โต 50%", ("symbol read aloud", "%")),
            ("ราคา ฿100", ("symbol read aloud", "\N{THAI CURRENCY SYMBOL BAHT}")),
            ("เขียน C++", ("symbol read aloud", "++")),
            ("R&D", ("symbol read aloud", "&")),
            ("ประชุม 10:30", ("time with a colon", "10:30")),
            ("วันที่ 5 ก.ค.", ("abbreviation with dots", "ก.ค.")),
            ("ปี พ.ศ. 2569", ("abbreviation with dots", "พ.ศ.")),
            ("10.30 น.", ("abbreviation with dots", "น.")),
            ("ไป U.S. เลย", ("abbreviation with dots", "U.S.")),
            ("ของ ฯลฯ", ("PAIYANNOI", "ฯลฯ")),
            ("กรุงเทพฯ", ("PAIYANNOI", "\N{THAI CHARACTER PAIYANNOI}")),
            ("เอ่อ ไป deploy", ("hesitation", "เอ่อ")),
            ("ไป อืม นะ", ("hesitation", "อืม")),
            ("Um deploy", ("hesitation", "Um")),
            ("uhh ok", ("hesitation", "uhh")),
        ],
    )
    def test_problems(self, text: str, found: tuple[str, str]) -> None:
        assert kinds(text) == [found]

    def test_every_problem_comes_with_advice(self) -> None:
        problems = find_convention_problems("[x] 50% 10:30 ก.ค. ฯลฯ เอ่อ")
        assert [problem.kind for problem in problems] == [
            "tag or brackets",
            "symbol read aloud",
            "time with a colon",
            "abbreviation with dots",
            "PAIYANNOI",
            "hesitation",
        ]
        assert all(isinstance(p, ConventionProblem) and p.advice for p in problems)
