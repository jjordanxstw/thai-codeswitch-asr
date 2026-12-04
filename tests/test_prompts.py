import json
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr.metrics import DensityBucket
from thai_codeswitch_asr.prompts import (
    Finding,
    Prompt,
    check_prompts,
    find_personal_information,
    parse_prompt,
)

# One prompt per English-density bucket: 0%, 1-20%, 21-50%, >50%.
BALANCED = [
    {"id": "p_0001", "text": "เดี๋ยวขอไปกินข้าวก่อนนะ"},
    {"id": "p_0002", "text": "เดี๋ยวขอเช็กอีกรอบก่อนส่งให้หัวหน้าดู ok ไหม"},
    {"id": "p_0003", "text": "เดี๋ยว deploy ขึ้น server ก่อน", "domain": "software"},
    {"id": "p_0004", "text": "review PR แล้ว merge เลย", "notes": "อ่าน PR ว่า พีอาร์"},
]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def kinds(text: str) -> list[str]:
    return [finding.kind for finding in find_personal_information(text)]


class TestFindPersonalInformation:
    @pytest.mark.parametrize(
        ("text", "found"),
        [
            pytest.param("โทร 081-234-5678 นะ", "081-234-5678", id="mobile"),
            pytest.param("โทร 0812345678", "0812345678", id="mobile-unformatted"),
            pytest.param("เบอร์ออฟฟิศ 02-123-4567", "02-123-4567", id="landline"),
            pytest.param("call +66 81 234 5678", "+66 81 234 5678", id="international"),
            pytest.param("โทร ๐๘๑-๒๓๔-๕๖๗๘", "081-234-5678", id="thai-digits"),
        ],
    )
    def test_finds_phone_numbers(self, text: str, found: str) -> None:
        assert find_personal_information(text) == [Finding("phone number", found)]

    def test_finds_email_addresses(self) -> None:
        assert find_personal_information("ส่งไปที่ somchai.k@example.co.th นะ") == [
            Finding("email address", "somchai.k@example.co.th")
        ]

    def test_finds_web_addresses(self) -> None:
        assert kinds("ดูที่ https://example.com/profile/123") == ["web address"]
        assert kinds("เข้า www.example.com") == ["web address"]

    def test_recognizes_a_valid_national_id_number(self) -> None:
        assert find_personal_information("เลขบัตร 1-1017-00207-88-9") == [
            Finding("national ID number", "1-1017-00207-88-9")
        ]

    def test_other_13_digit_numbers_are_long_numbers(self) -> None:
        assert kinds("เลข 1101700207887") == ["long number"]

    def test_recognizes_payment_card_numbers(self) -> None:
        assert kinds("บัตร 4111 1111 1111 1111") == ["payment card number"]

    def test_flags_long_numbers_such_as_bank_accounts(self) -> None:
        assert kinds("โอนเข้าบัญชี 123-4-56789-0") == ["long number"]

    def test_finds_social_media_handles(self) -> None:
        assert find_personal_information("แอดไลน์ @somchai99") == [
            Finding("social media handle", "@somchai99")
        ]

    @pytest.mark.parametrize(
        ("text", "found"),
        [
            pytest.param("ให้นายสมชาย review", "นายสมชาย", id="nai"),
            pytest.param("นาย สมชาย", "นาย สมชาย", id="nai-with-space"),
            pytest.param("นางสาวสมหญิง", "นางสาวสมหญิง", id="nangsao"),
            pytest.param("นางสมศรี", "นางสมศรี", id="nang"),
            pytest.param("ด.ญ.มานี", "ด.ญ.มานี", id="girl"),
            pytest.param("ask Mr. Smith", "Mr. Smith", id="english"),
        ],
    )
    def test_finds_titles_before_names(self, text: str, found: str) -> None:
        assert find_personal_information(text) == [Finding("title before a name", found)]

    @pytest.mark.parametrize(
        "text",
        [
            "นายกฯ ประชุมพรุ่งนี้",
            "นายจ้างโอนเงินแล้ว",
            "นางฟ้าตัวน้อย",
            "เจ้านายสั่งงาน",
            "โมเดลทำนายผล",
            "ปรึกษาทนายความ",
        ],
    )
    def test_ignores_common_words_that_start_like_titles(self, text: str) -> None:
        assert find_personal_information(text) == []

    def test_finds_house_numbers(self) -> None:
        assert kinds("ส่งของไปบ้านเลขที่ 12/3") == ["address"]

    @pytest.mark.parametrize(
        "text",
        [
            "เดี๋ยว deploy ขึ้น production ก่อน แล้วค่อย review PR นะ",
            "ราคา 1,500 บาท ลด 20%",
            "ประชุม 9 โมง ปี 2026 เวอร์ชัน 3.5",
            "อีเมลถึงทีมแล้ว",
        ],
    )
    def test_ignores_ordinary_prompts(self, text: str) -> None:
        assert find_personal_information(text) == []

    def test_each_part_is_reported_once(self) -> None:
        # The digits of a phone number are not also reported as a long number.
        assert kinds("โทร 0812345678 หรือ somchai@example.com") == [
            "email address",
            "phone number",
        ]


class TestParsePrompt:
    def test_valid_prompt(self) -> None:
        assert parse_prompt(BALANCED[2]) == (
            Prompt("p_0003", "เดี๋ยว deploy ขึ้น server ก่อน", domain="software"),
            [],
        )

    @pytest.mark.parametrize(
        ("record", "message"),
        [
            pytest.param({"text": "ไป"}, "'id' must be", id="missing-id"),
            pytest.param({"id": "P 1", "text": "ไป"}, "'id' must be", id="bad-id"),
            pytest.param({"id": "p_1", "text": "..."}, "'text' must be", id="no-words"),
            pytest.param({"id": "p_1", "text": "ไป", "domain": ""}, "'domain'", id="domain"),
            pytest.param({"id": "p_1", "text": "ไป", "notes": 3}, "'notes'", id="notes"),
            pytest.param({"id": "p_1", "text": "ไป", "speaker": "x"}, "unknown field", id="extra"),
        ],
    )
    def test_reports_invalid_fields(self, record: dict[str, Any], message: str) -> None:
        prompt, problems = parse_prompt(record)
        assert prompt is None
        assert any(message in problem for problem in problems), problems


class TestCheckPrompts:
    def test_balanced_clean_prompts_pass(self, tmp_path: Path) -> None:
        result = check_prompts(write_jsonl(tmp_path / "prompts.jsonl", BALANCED), min_share=0.25)
        assert result.ok, result.issues
        assert len(result.prompts) == 4
        assert dict(result.bucket_counts) == dict.fromkeys(DensityBucket, 1)

    def test_reports_personal_information_with_line_numbers(self, tmp_path: Path) -> None:
        records = [*BALANCED, {"id": "p_0005", "text": "โทรหาผมที่ 0812345678"}]
        path = write_jsonl(tmp_path / "prompts.jsonl", records)
        messages = [str(issue) for issue in check_prompts(path, min_share=0).issues]
        assert messages == [f"{path}:5: possible personal information (phone number): '0812345678'"]

    def test_reports_text_that_breaks_the_conventions(self, tmp_path: Path) -> None:
        records = [*BALANCED, {"id": "p_0005", "text": "ยอดขายโต 50% ใน Q3"}]
        path = write_jsonl(tmp_path / "prompts.jsonl", records)
        messages = [str(issue) for issue in check_prompts(path, min_share=0).issues]
        assert messages == [
            f"{path}:5: breaks the conventions (symbol read aloud): '%'; "
            "write the word that is said, such as เปอร์เซ็นต์ or บาท"
        ]

    def test_reading_hints_are_not_checked(self, tmp_path: Path) -> None:
        records = [*BALANCED, {"id": "p_0005", "text": "เปิด Zoom", "notes": "(อ่านว่า ซูม)"}]
        path = write_jsonl(tmp_path / "prompts.jsonl", records)
        assert check_prompts(path, min_share=0).ok

    def test_reports_missing_density_coverage(self, tmp_path: Path) -> None:
        path = write_jsonl(tmp_path / "prompts.jsonl", BALANCED[:3])
        messages = [issue.message for issue in check_prompts(path, min_share=0.1).issues]
        assert messages == [
            "English-density bucket >50% has 0 of 3 prompts, below the minimum share of 10%"
        ]

    def test_reports_duplicate_ids_and_texts(self, tmp_path: Path) -> None:
        records = [
            *BALANCED,
            {"id": "p_0001", "text": "อะไรก็ได้"},
            {"id": "p_0006", "text": "เดี๋ยวขอไปกินข้าวก่อนนะ!"},
        ]
        path = write_jsonl(tmp_path / "prompts.jsonl", records)
        messages = [str(issue) for issue in check_prompts(path, min_share=0).issues]
        assert messages == [
            f"{path}:5: duplicate id 'p_0001' (line 1)",
            f"{path}:6: same text as line 1",
        ]

    def test_reports_format_problems(self, tmp_path: Path) -> None:
        path = write_jsonl(tmp_path / "prompts.jsonl", [*BALANCED, {"id": "p_0009"}])
        issues = check_prompts(path, min_share=0).issues
        assert [issue.line for issue in issues] == [5]

    def test_reports_malformed_json(self, tmp_path: Path) -> None:
        path = tmp_path / "prompts.jsonl"
        path.write_text("not json\n", encoding="utf-8")
        result = check_prompts(path)
        assert "invalid JSON" in result.issues[0].message
        assert result.prompts == ()

    def test_empty_file_has_no_coverage_issue(self, tmp_path: Path) -> None:
        path = tmp_path / "prompts.jsonl"
        path.write_text("", encoding="utf-8")
        assert check_prompts(path).ok
