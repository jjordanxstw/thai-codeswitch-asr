import json
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr.manifest import (
    Issue,
    Source,
    Speaker,
    Split,
    Utterance,
    parse_speaker,
    parse_utterance,
    validate_dataset,
)


def utterance(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": "utt_0001",
        "audio": "audio/spk_7f3a/utt_0001.flac",
        "text": "เดี๋ยว deploy ขึ้น production ก่อน",
        "speaker_id": "spk_7f3a",
        "split": "test",
        "source": "read",
        "prompt_id": "p_0001",
    }
    record.update(overrides)
    return {key: value for key, value in record.items() if value is not ...}


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def problems_of(record: dict[str, Any]) -> list[str]:
    return parse_utterance(record)[1]


class TestParseUtterance:
    def test_valid_record(self) -> None:
        parsed, problems = parse_utterance(utterance(duration_seconds=4.2))
        assert problems == []
        assert parsed == Utterance(
            id="utt_0001",
            audio="audio/spk_7f3a/utt_0001.flac",
            text="เดี๋ยว deploy ขึ้น production ก่อน",
            speaker_id="spk_7f3a",
            split=Split.TEST,
            source=Source.READ,
            prompt_id="p_0001",
            duration_seconds=4.2,
        )

    def test_optional_fields_can_be_left_out(self) -> None:
        record = utterance(source="spontaneous", prompt_id=...)
        parsed, problems = parse_utterance(record)
        assert problems == []
        assert parsed is not None
        assert parsed.prompt_id is None
        assert parsed.duration_seconds is None

    def test_integer_duration_becomes_float(self) -> None:
        parsed, _ = parse_utterance(utterance(duration_seconds=3))
        assert parsed is not None
        assert parsed.duration_seconds == 3.0

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            pytest.param({"id": "Utt 1"}, "'id' must be", id="id-format"),
            pytest.param({"id": ...}, "'id' must be", id="id-missing"),
            pytest.param({"audio": "/data/a.flac"}, "relative path", id="absolute-audio"),
            pytest.param({"audio": "C:/data/a.flac"}, "relative path", id="drive-letter"),
            pytest.param({"audio": "../a.flac"}, "relative path", id="parent-directory"),
            pytest.param({"audio": "audio\\a.flac"}, "relative path", id="backslash"),
            pytest.param({"audio": "audio/a.txt"}, "must end in one of", id="extension"),
            pytest.param({"audio": 5}, "'audio' must be a string", id="audio-type"),
            pytest.param({"text": ""}, "'text' must be", id="empty-text"),
            pytest.param({"text": " ?! "}, "'text' must be", id="punctuation-only"),
            pytest.param({"speaker_id": "somchai"}, "'speaker_id' must", id="speaker-name"),
            pytest.param({"split": "dev"}, "'split' must be one of", id="split"),
            pytest.param({"split": ["test"]}, "'split' must be one of", id="split-type"),
            pytest.param({"source": "tts"}, "'source' must be one of", id="source"),
            pytest.param({"prompt_id": ...}, "'prompt_id' is required", id="no-prompt"),
            pytest.param({"prompt_id": None}, "'prompt_id' is required", id="null-prompt"),
            pytest.param({"prompt_id": ""}, "non-empty string", id="empty-prompt"),
            pytest.param({"duration_seconds": 0}, "positive number", id="zero-duration"),
            pytest.param({"duration_seconds": "4"}, "positive number", id="text-duration"),
            pytest.param({"duration_seconds": True}, "positive number", id="bool-duration"),
            pytest.param({"speaker": "spk_7f3a"}, "unknown field 'speaker'", id="typo"),
        ],
    )
    def test_reports_invalid_fields(self, overrides: dict[str, Any], message: str) -> None:
        parsed, problems = parse_utterance(utterance(**overrides))
        assert parsed is None
        assert any(message in problem for problem in problems), problems

    def test_synthetic_speech_is_not_allowed_in_test(self) -> None:
        record = utterance(source="synthetic", prompt_id=...)
        assert problems_of(record) == [
            "synthetic speech is only allowed in the train split, not in test"
        ]

    def test_synthetic_speech_is_not_allowed_in_validation(self) -> None:
        record = utterance(source="synthetic", split="validation", prompt_id=...)
        assert problems_of(record) == [
            "synthetic speech is only allowed in the train split, not in validation"
        ]

    def test_synthetic_speech_with_an_invalid_split_reports_the_split_only(self) -> None:
        assert problems_of(utterance(source="synthetic", split="dev")) == [
            "'split' must be one of train, validation, test"
        ]

    def test_synthetic_speech_is_allowed_in_train(self) -> None:
        assert problems_of(utterance(source="synthetic", split="train")) == []

    def test_reports_every_problem_at_once(self) -> None:
        assert len(problems_of(utterance(id="X", split="dev", source="tts"))) == 3


class TestTranscriptConventions:
    def test_clean_transcripts_pass(self) -> None:
        assert problems_of(utterance(text="ประชุม 9 โมง เปิด Zoom นะ")) == []

    @pytest.mark.parametrize(
        ("text", "kind"),
        [
            ("[noise] ไป deploy", "tag or brackets"),
            ("โต 50 % เลย", "symbol read aloud"),
            ("เริ่ม 10:30", "time with a colon"),
            ("เอ่อ ไป deploy", "hesitation"),
        ],
    )
    def test_flags_text_that_breaks_the_conventions(self, text: str, kind: str) -> None:
        (problem,) = problems_of(utterance(text=text))
        assert problem.startswith(f"'text' breaks the conventions ({kind}): ")

    def test_invalid_dataset_lists_the_line(self, tmp_path: Path) -> None:
        manifest = write_jsonl(tmp_path / "manifest.jsonl", [utterance(text="ไป ก.ค. นี้")])
        result = validate_dataset(manifest)
        assert [str(issue) for issue in result.issues] == [
            f"{manifest}:1: 'text' breaks the conventions (abbreviation with dots): 'ก.ค.'; "
            "write what is said: Thai words in full, initialisms without dots"
        ]


class TestParseSpeaker:
    def test_full_record(self) -> None:
        record = {
            "speaker_id": "spk_7f3a",
            "age_range": "25-34",
            "gender": "prefer not to say",
            "region": "Bangkok",
            "device": "phone",
            "environment": "quiet room",
        }
        speaker, problems = parse_speaker(record)
        assert problems == []
        assert speaker == Speaker(**record)

    def test_youngest_age_range_starts_at_20(self) -> None:
        speaker, problems = parse_speaker({"speaker_id": "spk_7f3a", "age_range": "20-24"})
        assert problems == []
        assert speaker is not None
        assert speaker.age_range == "20-24"

    def test_only_the_id_is_required(self) -> None:
        assert parse_speaker({"speaker_id": "spk_7f3a"}) == (Speaker("spk_7f3a"), [])

    @pytest.mark.parametrize(
        ("record", "message"),
        [
            pytest.param({}, "'speaker_id' must", id="missing-id"),
            pytest.param({"speaker_id": "spk_7f3a", "age_range": "15-17"}, "age_range", id="minor"),
            pytest.param(
                {"speaker_id": "spk_7f3a", "age_range": "18-24"}, "age_range", id="under-20"
            ),
            pytest.param({"speaker_id": "spk_7f3a", "gender": 1}, "'gender'", id="gender-type"),
            pytest.param({"speaker_id": "spk_7f3a", "name": "x"}, "unknown field", id="name"),
        ],
    )
    def test_reports_invalid_fields(self, record: dict[str, Any], message: str) -> None:
        speaker, problems = parse_speaker(record)
        assert speaker is None
        assert any(message in problem for problem in problems), problems


class TestValidateDataset:
    def test_valid_dataset(self, tmp_path: Path) -> None:
        manifest = write_jsonl(
            tmp_path / "manifest.jsonl",
            [utterance(), utterance(id="utt_0002", audio="audio/spk_7f3a/utt_0002.flac")],
        )
        speakers = write_jsonl(tmp_path / "speakers.jsonl", [{"speaker_id": "spk_7f3a"}])
        result = validate_dataset(manifest, speakers)
        assert result.ok
        assert [item.id for item in result.utterances] == ["utt_0001", "utt_0002"]
        assert result.speakers == (Speaker("spk_7f3a"),)

    def test_reports_problems_with_line_numbers(self, tmp_path: Path) -> None:
        manifest = write_jsonl(tmp_path / "manifest.jsonl", [utterance(), utterance(split="x")])
        result = validate_dataset(manifest)
        assert not result.ok
        assert [issue.line for issue in result.issues] == [2]
        assert str(result.issues[0]).startswith(f"{manifest}:2: 'split' must be one of")

    def test_reports_duplicate_ids(self, tmp_path: Path) -> None:
        manifest = write_jsonl(tmp_path / "manifest.jsonl", [utterance(), utterance()])
        issues = validate_dataset(manifest).issues
        assert [str(issue) for issue in issues] == [
            f"{manifest}:2: duplicate id 'utt_0001' (first on line 1)"
        ]

    def test_speakers_must_stay_in_one_split(self, tmp_path: Path) -> None:
        records = [utterance(), utterance(id="utt_0002", split="train")]
        manifest = write_jsonl(tmp_path / "manifest.jsonl", records)
        issues = validate_dataset(manifest).issues
        assert [str(issue) for issue in issues] == [
            f"{manifest}: speaker 'spk_7f3a' is in several splits: test, train"
        ]

    def test_speakers_in_the_manifest_must_be_listed(self, tmp_path: Path) -> None:
        manifest = write_jsonl(tmp_path / "manifest.jsonl", [utterance()])
        speakers = write_jsonl(tmp_path / "speakers.jsonl", [{"speaker_id": "spk_0000"}])
        issues = validate_dataset(manifest, speakers).issues
        assert issues == (Issue(speakers, None, "speaker 'spk_7f3a' is not listed"),)

    def test_reports_duplicate_and_invalid_speakers(self, tmp_path: Path) -> None:
        manifest = write_jsonl(tmp_path / "manifest.jsonl", [utterance()])
        speakers = write_jsonl(
            tmp_path / "speakers.jsonl",
            [{"speaker_id": "spk_7f3a"}, {"speaker_id": "spk_7f3a"}, {"speaker_id": "bad"}],
        )
        messages = [str(issue) for issue in validate_dataset(manifest, speakers).issues]
        assert messages[0] == f"{speakers}:2: duplicate speaker 'spk_7f3a'"
        assert messages[1].startswith(f"{speakers}:3: 'speaker_id' must")

    def test_reports_malformed_json(self, tmp_path: Path) -> None:
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text("{not json\n", encoding="utf-8")
        speakers = tmp_path / "speakers.jsonl"
        speakers.write_text("[]\n", encoding="utf-8")
        issues = validate_dataset(manifest, speakers).issues
        assert "invalid JSON" in issues[0].message
        assert "expected a JSON object" in issues[1].message

    def test_issue_without_line(self) -> None:
        assert str(Issue(Path("m.jsonl"), None, "problem")) == "m.jsonl: problem"
