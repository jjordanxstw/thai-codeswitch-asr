import json
from pathlib import Path

import pytest

from thai_codeswitch_asr.jsonl import JsonlError, iter_jsonl, read_jsonl, read_transcripts


def write_lines(path: Path, *lines: str) -> Path:
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


class TestReadJsonl:
    def test_reads_objects_in_order(self, tmp_path: Path) -> None:
        path = write_lines(tmp_path / "a.jsonl", '{"id": "1"}', '{"id": "2", "x": [1]}')
        assert read_jsonl(path) == [{"id": "1"}, {"id": "2", "x": [1]}]

    def test_skips_blank_lines_but_keeps_line_numbers(self, tmp_path: Path) -> None:
        path = write_lines(tmp_path / "a.jsonl", '{"id": "1"}', "", "  ", '{"id": "2"}')
        assert [number for number, _ in iter_jsonl(path)] == [1, 4]

    def test_reads_thai_text_as_utf8(self, tmp_path: Path) -> None:
        record = {"id": "1", "text": "เดี๋ยว deploy ก่อน"}
        path = write_lines(tmp_path / "a.jsonl", json.dumps(record, ensure_ascii=False))
        assert read_jsonl(path) == [record]

    def test_accepts_a_byte_order_mark(self, tmp_path: Path) -> None:
        path = tmp_path / "a.jsonl"
        path.write_bytes(b"\xef\xbb\xbf" + b'{"id": "1"}\n')
        assert read_jsonl(path) == [{"id": "1"}]

    def test_empty_file(self, tmp_path: Path) -> None:
        assert read_jsonl(write_lines(tmp_path / "a.jsonl")) == []

    def test_reports_invalid_json_with_line_number(self, tmp_path: Path) -> None:
        path = write_lines(tmp_path / "a.jsonl", '{"id": "1"}', '{"id": ')
        with pytest.raises(JsonlError, match=r"a\.jsonl:2: invalid JSON"):
            read_jsonl(path)

    def test_rejects_values_that_are_not_objects(self, tmp_path: Path) -> None:
        path = write_lines(tmp_path / "a.jsonl", '["id", "1"]')
        with pytest.raises(JsonlError, match=r"a\.jsonl:1: expected a JSON object"):
            read_jsonl(path)


class TestReadTranscripts:
    def test_maps_ids_to_texts_in_file_order(self, tmp_path: Path) -> None:
        path = write_lines(
            tmp_path / "refs.jsonl",
            '{"id": "b", "text": "ไป"}',
            '{"id": "a", "text": "deploy", "speaker": "spk_1"}',
        )
        transcripts = read_transcripts(path)
        assert transcripts == {"b": "ไป", "a": "deploy"}
        assert list(transcripts) == ["b", "a"]

    def test_custom_field_names(self, tmp_path: Path) -> None:
        path = write_lines(tmp_path / "hyps.jsonl", '{"key": "a", "prediction": "ok"}')
        assert read_transcripts(path, id_field="key", text_field="prediction") == {"a": "ok"}

    def test_allows_empty_text(self, tmp_path: Path) -> None:
        path = write_lines(tmp_path / "hyps.jsonl", '{"id": "a", "text": ""}')
        assert read_transcripts(path) == {"a": ""}

    @pytest.mark.parametrize(
        ("line", "message"),
        [
            pytest.param('{"text": "ไป"}', "field 'id' must be a string", id="missing-id"),
            pytest.param('{"id": 1, "text": "ไป"}', "field 'id' must be a string", id="int-id"),
            pytest.param('{"id": "a"}', "field 'text' must be a string", id="missing-text"),
            pytest.param('{"id": "a", "text": null}', "field 'text' must be a string", id="null"),
        ],
    )
    def test_rejects_bad_fields(self, tmp_path: Path, line: str, message: str) -> None:
        path = write_lines(tmp_path / "refs.jsonl", line)
        with pytest.raises(JsonlError, match=rf"refs\.jsonl:1: {message}"):
            read_transcripts(path)

    def test_rejects_duplicate_ids(self, tmp_path: Path) -> None:
        path = write_lines(
            tmp_path / "refs.jsonl", '{"id": "a", "text": "x"}', '{"id": "a", "text": "y"}'
        )
        with pytest.raises(JsonlError, match=r"refs\.jsonl:2: duplicate ID 'a'"):
            read_transcripts(path)
