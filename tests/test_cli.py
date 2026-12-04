import hashlib
import json
import runpy
import sys
from pathlib import Path

import pytest

from thai_codeswitch_asr import __version__
from thai_codeswitch_asr.cli import main

REFERENCES = [
    {"id": "u1", "text": "เดี๋ยว Deploy ขึ้น Production ก่อน", "speaker": "spk_1"},
    {"id": "u2", "text": "ประชุม ๙ โมง"},
    {"id": "u3", "text": "review PR แล้ว merge"},
]
HYPOTHESES = [
    {"id": "u3", "text": "รีวิว pr แล้ว merge"},
    {"id": "u1", "text": "เดี๋ยวดีพลอยขึ้น production ก่อน"},
    {"id": "u2", "text": "ประชุม 9 โมง"},
]


def write_jsonl(path: Path, records: list[dict[str, str]]) -> Path:
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    return (
        write_jsonl(tmp_path / "refs.jsonl", REFERENCES),
        write_jsonl(tmp_path / "hyps.jsonl", HYPOTHESES),
    )


class TestScore:
    def test_prints_a_summary(
        self, files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["score", *map(str, files)]) == 0
        output = capsys.readouterr().out
        assert "utterances: 3 (missing hypotheses: 0)" in output
        assert "MER: " in output
        assert "English-term recall: 60.00%" in output  # 3 of 5 terms

    def test_writes_json_results(self, files: tuple[Path, Path], tmp_path: Path) -> None:
        references, hypotheses = files
        output = tmp_path / "out" / "results.json"
        assert main(["score", str(references), str(hypotheses), "--json", str(output)]) == 0
        document = json.loads(output.read_text(encoding="utf-8"))
        metadata = document["metadata"]
        assert metadata["version"] == __version__
        assert metadata["references"]["path"] == references.as_posix()
        assert (
            metadata["references"]["sha256"] == hashlib.sha256(references.read_bytes()).hexdigest()
        )
        assert metadata["missing_hypotheses"] == 0
        assert [item["id"] for item in document["utterances"]] == ["u1", "u2", "u3"]
        assert document["utterances"][1]["mer"]["rate"] == 0.0
        assert document["overall"]["utterances"] == 3

    def test_json_keeps_thai_readable(self, files: tuple[Path, Path], tmp_path: Path) -> None:
        output = tmp_path / "results.json"
        main(["score", *map(str, files), "--json", str(output)])
        assert "ประชุม" in output.read_text(encoding="utf-8")

    def test_writes_markdown_report(self, files: tuple[Path, Path], tmp_path: Path) -> None:
        output = tmp_path / "reports" / "report.md"
        assert main(["score", *map(str, files), "--markdown", str(output), "--top", "1"]) == 0
        report = output.read_text(encoding="utf-8")
        assert report.startswith("# Evaluation report\n")
        assert f"thai-codeswitch-asr {__version__}" in report
        assert "## Highest MER (top 1)" in report
        assert b"\r\n" not in output.read_bytes()

    def test_missing_hypothesis_fails_by_default(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        references = write_jsonl(tmp_path / "refs.jsonl", REFERENCES)
        hypotheses = write_jsonl(tmp_path / "hyps.jsonl", HYPOTHESES[:2])
        assert main(["score", str(references), str(hypotheses)]) == 1
        error = capsys.readouterr().err
        assert "references with no hypothesis: 1 (first: 'u2')" in error
        assert "--allow-missing" in error

    def test_allow_missing_scores_missing_as_empty(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        references = write_jsonl(tmp_path / "refs.jsonl", REFERENCES)
        hypotheses = write_jsonl(tmp_path / "hyps.jsonl", HYPOTHESES[:2])
        output = tmp_path / "results.json"
        arguments = ["score", str(references), str(hypotheses), "--allow-missing"]
        assert main([*arguments, "--json", str(output)]) == 0
        assert "missing hypotheses: 1" in capsys.readouterr().out
        document = json.loads(output.read_text(encoding="utf-8"))
        missing = document["utterances"][1]
        assert missing["hypothesis"] == ""
        assert missing["mer"]["deletions"] == missing["mer"]["reference_length"]

    def test_extra_hypothesis_fails(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        references = write_jsonl(tmp_path / "refs.jsonl", REFERENCES[:1])
        hypotheses = write_jsonl(tmp_path / "hyps.jsonl", HYPOTHESES)
        assert main(["score", str(references), str(hypotheses), "--allow-missing"]) == 1
        assert "hypotheses with no reference: 2 (first: 'u3')" in capsys.readouterr().err

    def test_reports_malformed_input(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        references = write_jsonl(tmp_path / "refs.jsonl", REFERENCES)
        hypotheses = tmp_path / "hyps.jsonl"
        hypotheses.write_text('{"id": "u1", "text": "ok"}\nnot json\n', encoding="utf-8")
        assert main(["score", str(references), str(hypotheses)]) == 1
        assert "hyps.jsonl:2: invalid JSON" in capsys.readouterr().err

    def test_reports_missing_file(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        references = write_jsonl(tmp_path / "refs.jsonl", REFERENCES)
        assert main(["score", str(references), str(tmp_path / "absent.jsonl")]) == 1
        assert "thai-codeswitch-asr: error:" in capsys.readouterr().err

    def test_rejects_negative_top(
        self, files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["score", *map(str, files), "--top", "-1"]) == 1
        assert "--top must not be negative" in capsys.readouterr().err

    def test_custom_field_names(self, tmp_path: Path) -> None:
        references = write_jsonl(tmp_path / "refs.jsonl", [{"key": "a", "sentence": "ไป"}])
        hypotheses = write_jsonl(tmp_path / "hyps.jsonl", [{"key": "a", "sentence": "ไป"}])
        arguments = ["score", str(references), str(hypotheses)]
        assert main([*arguments, "--id-field", "key", "--text-field", "sentence"]) == 0


class TestArguments:
    def test_version(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main(["--version"])
        assert exit_info.value.code == 0
        assert capsys.readouterr().out.strip() == f"thai-codeswitch-asr {__version__}"

    def test_command_is_required(self) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main([])
        assert exit_info.value.code == 2

    def test_runs_as_a_module(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["thai_codeswitch_asr", "--version"])
        with pytest.raises(SystemExit) as exit_info:
            runpy.run_module("thai_codeswitch_asr", run_name="__main__")
        assert exit_info.value.code == 0
        assert __version__ in capsys.readouterr().out


def manifest_record(index: int, split: str, speaker: str, **extra: object) -> dict[str, object]:
    return {
        "id": f"utt_{index:04d}",
        "audio": f"audio/{speaker}/utt_{index:04d}.flac",
        "text": "เดี๋ยว deploy ก่อน" if index % 2 else "ไปกินข้าว",
        "speaker_id": speaker,
        "split": split,
        "source": "spontaneous",
        **extra,
    }


class TestValidateDataset:
    def test_valid_dataset_prints_a_summary(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        records = [
            manifest_record(1, "test", "spk_aaaa", duration_seconds=1800),
            manifest_record(2, "test", "spk_aaaa", duration_seconds=1800),
            manifest_record(3, "train", "spk_bbbb"),
        ]
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        speakers = tmp_path / "speakers.jsonl"
        speakers.write_text('{"speaker_id": "spk_aaaa"}\n{"speaker_id": "spk_bbbb"}\n')
        arguments = ["validate-dataset", str(manifest), "--speakers", str(speakers)]
        assert main(arguments) == 0
        output = capsys.readouterr().out.splitlines()
        assert output[0] == f"{manifest.as_posix()}: valid"
        assert output[1] == (
            "train: 1 utterances, 1 speakers, duration unknown; "
            "English density: 0% 0, 1-20% 0, 21-50% 1, >50% 0"
        )
        assert output[2] == (
            "test: 2 utterances, 1 speakers, 1.00 h; "
            "English density: 0% 1, 1-20% 0, 21-50% 1, >50% 0"
        )

    def test_partly_known_durations_are_flagged(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        records = [
            manifest_record(1, "test", "spk_aaaa", duration_seconds=36),
            manifest_record(2, "test", "spk_aaaa"),
        ]
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        assert main(["validate-dataset", str(manifest)]) == 0
        assert "0.01 h (1 without duration)" in capsys.readouterr().out

    def test_invalid_dataset_lists_problems(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        records = [
            manifest_record(1, "test", "spk_aaaa"),
            manifest_record(2, "train", "spk_aaaa", source="synthetic"),
            manifest_record(3, "test", "spk_bbbb", source="synthetic"),
        ]
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        assert main(["validate-dataset", str(manifest)]) == 1
        error = capsys.readouterr().err
        assert "manifest.jsonl:3: synthetic speech is not allowed in the test split" in error
        assert "speaker 'spk_aaaa' is in several splits: test, train" in error
        assert "error: 2 problems found" in error

    def test_missing_manifest(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["validate-dataset", str(tmp_path / "absent.jsonl")]) == 1
        assert "error:" in capsys.readouterr().err


class TestCheckPrompts:
    def write_prompts(self, tmp_path: Path, texts: list[str]) -> Path:
        records = [{"id": f"p_{index}", "text": text} for index, text in enumerate(texts)]
        return write_jsonl(tmp_path / "prompts.jsonl", records)

    def test_clean_prompts(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        path = self.write_prompts(tmp_path, ["ไปกินข้าว", "review PR เลย"])
        assert main(["check-prompts", str(path), "--min-share", "0"]) == 0
        output = capsys.readouterr().out.splitlines()
        assert output == [
            f"{path.as_posix()}: 2 prompts",
            "English density: 0% 1, 1-20% 0, 21-50% 0, >50% 1",
        ]

    def test_problems_fail_the_check(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = self.write_prompts(tmp_path, ["ไปกินข้าว", "โทร 0812345678 นะ"])
        assert main(["check-prompts", str(path)]) == 1
        error = capsys.readouterr().err
        assert "possible personal information (phone number): '0812345678'" in error
        assert "English-density bucket >50% has 0 of 2 prompts" in error

    @pytest.mark.parametrize("share", ["-0.1", "1.5"])
    def test_rejects_shares_outside_zero_to_one(
        self, tmp_path: Path, share: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = self.write_prompts(tmp_path, ["ไป"])
        assert main(["check-prompts", str(path), "--min-share", share]) == 1
        assert "--min-share must be between 0 and 1" in capsys.readouterr().err
