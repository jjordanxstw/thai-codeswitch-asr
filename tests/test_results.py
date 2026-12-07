import json
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr.report import corpus_to_dict
from thai_codeswitch_asr.results import ResultsError, load_run
from thai_codeswitch_asr.scoring import score_corpus

PAIRS = [
    ("u1", "เดี๋ยว deploy ขึ้น production ก่อน", "เดี๋ยวดีพลอยขึ้น production ก่อน"),
    ("u2", "review PR แล้ว merge", "รีวิว pr แล้ว merge"),
]


def write(path: Path, document: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return path


def results_document(metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    return corpus_to_dict(score_corpus(PAIRS), metadata=metadata)


class TestLoadRun:
    def test_rescoring_reproduces_the_stored_counts(self, tmp_path: Path) -> None:
        run = load_run(write(tmp_path / "x.json", results_document()))
        assert run.corpus.overall == score_corpus(PAIRS).overall
        assert list(run.corpus.utterances) == ["u1", "u2"]
        assert run.corpus.utterances["u2"].reference == "review pr แล้ว merge"

    def test_name_from_the_run_metadata(self, tmp_path: Path) -> None:
        document = results_document({"run": {"name": "whisper-small"}, "tool": "t"})
        run = load_run(write(tmp_path / "outputs" / "x" / "results.json", document))
        assert run.name == "whisper-small"
        assert run.metadata["tool"] == "t"
        assert run.path == tmp_path / "outputs" / "x" / "results.json"

    def test_name_from_the_folder_of_a_results_json(self, tmp_path: Path) -> None:
        path = write(tmp_path / "whisper-tiny" / "results.json", results_document({"run": {}}))
        assert load_run(path).name == "whisper-tiny"

    def test_name_from_the_file_name(self, tmp_path: Path) -> None:
        assert load_run(write(tmp_path / "score-run.json", results_document())).name == "score-run"

    def test_files_without_totals_are_accepted(self, tmp_path: Path) -> None:
        document = {"utterances": results_document()["utterances"]}
        run = load_run(write(tmp_path / "x.json", document))
        assert run.metadata == {}
        assert run.corpus.overall.utterances == 2

    def test_detects_edited_totals(self, tmp_path: Path) -> None:
        document = results_document()
        document["overall"]["mer"]["errors"] = 0
        with pytest.raises(ResultsError, match="stored totals do not match"):
            load_run(write(tmp_path / "x.json", document))

    def test_detects_a_truncated_utterance_list(self, tmp_path: Path) -> None:
        document = results_document()
        document["utterances"].pop()
        with pytest.raises(ResultsError, match="stored totals do not match"):
            load_run(write(tmp_path / "x.json", document))

    @pytest.mark.parametrize(
        ("document", "message"),
        [
            ([], "expected a JSON object"),
            ({"utterances": {}}, "no 'utterances' list"),
            ({}, "no 'utterances' list"),
            ({"metadata": [], "utterances": []}, "'metadata' must be an object"),
            ({"utterances": ["x"]}, "utterance 1 needs string 'id', 'reference'"),
            ({"utterances": [{"id": "a", "reference": "ไป"}]}, "utterance 1 needs"),
            (
                {"utterances": [{"id": "a", "reference": "ไป", "hypothesis": "ไป"}] * 2},
                "duplicate utterance ID: 'a'",
            ),
        ],
    )
    def test_rejects_other_files(self, tmp_path: Path, document: Any, message: str) -> None:
        with pytest.raises(ResultsError, match=message):
            load_run(write(tmp_path / "x.json", document))

    def test_rejects_invalid_json(self, tmp_path: Path) -> None:
        path = tmp_path / "x.json"
        path.write_text("{", encoding="utf-8")
        with pytest.raises(ResultsError, match=r"x\.json: not valid JSON"):
            load_run(path)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_run(tmp_path / "absent.json")


class TestSpeakers:
    def test_reads_the_speaker_of_every_utterance(self, tmp_path: Path) -> None:
        document = results_document()
        for item, speaker in zip(document["utterances"], ["spk_a", "spk_b"], strict=True):
            item["speaker_id"] = speaker
        run = load_run(write(tmp_path / "x.json", document))
        assert run.speakers == {"u1": "spk_a", "u2": "spk_b"}

    def test_no_speakers_when_any_utterance_lacks_one(self, tmp_path: Path) -> None:
        document = results_document()
        document["utterances"][0]["speaker_id"] = "spk_a"
        assert load_run(write(tmp_path / "x.json", document)).speakers is None
        assert load_run(write(tmp_path / "y.json", results_document())).speakers is None
