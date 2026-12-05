import json

import pytest

from thai_codeswitch_asr.report import (
    corpus_to_dict,
    describe_run,
    format_rate,
    markdown_table,
    render_markdown,
)
from thai_codeswitch_asr.scoring import CorpusScore, score_corpus


@pytest.fixture
def corpus() -> CorpusScore:
    return score_corpus(
        [
            ("deploy", "เดี๋ยว deploy ขึ้น server ก่อน", "เดี๋ยวดีพลอยขึ้น server ก่อน"),
            ("thai", "ไปกินข้าว", "ไปกินข้าว"),
            ("review", "review PR แล้ว merge", "รีวิว pr แล้ว merge"),
        ]
    )


class TestFormatRate:
    @pytest.mark.parametrize(
        ("rate", "text"),
        [(0.0, "0.00%"), (0.12345, "12.35%"), (1.5, "150.00%"), (None, "n/a")],
    )
    def test_formats_percentages(self, rate: float | None, text: str) -> None:
        assert format_rate(rate) == text


class TestCorpusToDict:
    def test_is_json_serializable(self, corpus: CorpusScore) -> None:
        document = corpus_to_dict(corpus, metadata={"version": "0.1.0"})
        assert json.loads(json.dumps(document, ensure_ascii=False)) == document

    def test_overall_totals(self, corpus: CorpusScore) -> None:
        overall = corpus_to_dict(corpus)["overall"]
        assert overall["utterances"] == 3
        assert overall["mer"] == {
            "rate": pytest.approx(11 / 32),
            "errors": 11,
            "reference_length": 32,
            "substitutions": 2,
            "deletions": 0,
            "insertions": 9,
            "matches": 30,
        }
        assert overall["english_terms"]["recall"] == pytest.approx(3 / 5)

    def test_lists_every_bucket_by_label(self, corpus: CorpusScore) -> None:
        buckets = corpus_to_dict(corpus)["by_density_bucket"]
        assert list(buckets) == ["0%", "1-20%", "21-50%", ">50%"]
        assert buckets["1-20%"]["utterances"] == 0
        assert buckets["1-20%"]["mer"]["rate"] is None

    def test_utterances_keep_input_order_and_details(self, corpus: CorpusScore) -> None:
        utterances = corpus_to_dict(corpus)["utterances"]
        assert [item["id"] for item in utterances] == ["deploy", "thai", "review"]
        review = utterances[2]
        assert review["reference"] == "review pr แล้ว merge"
        assert review["missed_terms"] == ["review"]
        assert review["density_bucket"] == ">50%"

    def test_metadata_is_copied(self, corpus: CorpusScore) -> None:
        metadata = {"references": {"path": "refs.jsonl", "sha256": "abc"}}
        assert corpus_to_dict(corpus, metadata=metadata)["metadata"] == metadata
        assert corpus_to_dict(corpus)["metadata"] == {}


class TestRenderMarkdown:
    def test_has_every_section(self, corpus: CorpusScore) -> None:
        report = render_markdown(corpus)
        for heading in [
            "# Evaluation report",
            "## Overall",
            "## By English density",
            "## Highest MER (top 10)",
            "## Most missed English terms (top 10)",
        ]:
            assert f"\n{heading}\n" in f"\n{report}"

    def test_summary_values(self, corpus: CorpusScore) -> None:
        report = render_markdown(corpus)
        assert "| MER | 34.38% |" in report
        assert "| English-term recall | 60.00% (3 of 5) |" in report
        assert "2 substitutions, 0 deletions, 9 insertions in 32 tokens" in report

    def test_bucket_table_includes_empty_buckets(self, corpus: CorpusScore) -> None:
        assert "| 1-20% | 0 | 0 | n/a | n/a | n/a |" in render_markdown(corpus)

    def test_worst_utterances_come_first_and_perfect_ones_are_left_out(
        self, corpus: CorpusScore
    ) -> None:
        report = render_markdown(corpus)
        assert report.index("| review | 71.43% |") < report.index("| deploy | 37.50% |")
        assert "| thai |" not in report

    def test_top_limits_the_lists(self, corpus: CorpusScore) -> None:
        report = render_markdown(corpus, top=1)
        assert "| review | 71.43% |" in report
        assert "| deploy | 37.50% |" not in report
        assert "| deploy | 1 | 1 |" in report
        assert "| review | 1 | 1 |" not in report

    def test_missed_terms_are_counted(self, corpus: CorpusScore) -> None:
        report = render_markdown(corpus)
        assert "| deploy | 1 | 1 |" in report
        assert "| review | 1 | 1 |" in report

    def test_metadata_is_listed(self, corpus: CorpusScore) -> None:
        report = render_markdown(corpus, metadata={"tool version": "0.1.0"})
        assert "- **tool version:** 0.1.0" in report

    def test_escapes_table_separators(self) -> None:
        corpus = score_corpus([("a|b", "ไป", "มา")])
        assert "| a\\|b | 100.00% |" in render_markdown(corpus)

    def test_perfect_corpus(self) -> None:
        report = render_markdown(score_corpus([("a", "deploy ก่อน", "deploy ก่อน")]))
        assert "No utterance has errors." in report
        assert "No English term was missed." in report

    def test_ends_with_a_single_newline(self, corpus: CorpusScore) -> None:
        report = render_markdown(corpus)
        assert report.endswith("\n")
        assert not report.endswith("\n\n")


COMMIT = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
METADATA = {
    "tool": "thai-codeswitch-asr",
    "version": "0.1.0",
    "run": {"name": "whisper-tiny", "created": "2026-12-04T10:00:00+00:00"},
    "config": {"path": "configs/tiny.toml", "sha256": "ab" * 32},
    "git": {"commit": "e" * 40, "dirty": False},
    "backend": {
        "type": "whisper",
        "model": "openai/whisper-tiny",
        "revision": COMMIT,
        "resolved_revision": COMMIT,
        "decoding": {"language": "th", "num_beams": 1, "max_new_tokens": None},
        "device": "cpu",
        "dtype": "float32",
    },
    "dataset": {"source": "local", "path": "data/release", "split": "test"},
    "runtime": {"real_time_factor": 0.25, "transcribe_seconds": 2.0, "audio_seconds": 8.0},
}


class TestDescribeRun:
    def test_summarizes_an_evaluation(self) -> None:
        assert describe_run(METADATA) == {
            "Run": "whisper-tiny",
            "Model": "openai/whisper-tiny at 169d4a4341b3",
            "Decoding": "language=th, num_beams=1, max_new_tokens=None",
            "Device": "cpu, float32",
            "Dataset": "data/release, split test",
            "Real-time factor": "0.250 (2.0 s for 8.0 s of audio)",
            "Config": "configs/tiny.toml (sha256 abababababab)",
            "Code": "thai-codeswitch-asr 0.1.0, commit eeeeeeeeeeee",
            "Created": "2026-12-04T10:00:00+00:00",
        }

    def test_tag_with_its_commit_and_a_hub_dataset(self) -> None:
        metadata = {
            "backend": {"model": "m", "revision": "v1.0", "resolved_revision": "f" * 40},
            "dataset": {
                "source": "hub",
                "repo_id": "user/thai-cs",
                "revision": "v0.1.0",
                "commit": "a" * 40,
                "split": None,
            },
        }
        lines = describe_run(metadata)
        assert lines["Model"] == "m at v1.0 (commit ffffffffffff)"
        assert lines["Dataset"] == "user/thai-cs at v0.1.0 (commit aaaaaaaaaaaa), split all"

    def test_lora_adapter(self) -> None:
        metadata = {"backend": {"model": "m", "adapter": {"path": "out/a", "sha256": "c" * 64}}}
        assert describe_run(metadata)["Model"] == "m with LoRA adapter out/a (sha256 cccccccccccc)"

    def test_hub_dataset_without_commit(self) -> None:
        metadata = {
            "dataset": {"source": "hub", "repo_id": "u/d", "revision": "v1", "split": "test"}
        }
        assert describe_run(metadata)["Dataset"] == "u/d at v1, split test"

    def test_backend_without_model_or_revision(self) -> None:
        assert describe_run({"backend": {"type": "fake"}}) == {"Model": "fake"}

    def test_uncommitted_changes_are_flagged(self) -> None:
        metadata = {"tool": "t", "version": "1", "git": {"commit": "abc", "dirty": True}}
        assert describe_run(metadata)["Code"] == "t 1, commit abc with uncommitted changes"

    def test_score_results_and_missing_parts(self) -> None:
        assert describe_run({"tool": "thai-codeswitch-asr", "version": "0.1.0"}) == {
            "Code": "thai-codeswitch-asr 0.1.0"
        }
        assert describe_run({}) == {}
        assert "Real-time factor" not in describe_run({"runtime": {"real_time_factor": None}})


class TestMarkdownTable:
    def test_escapes_cells(self) -> None:
        assert markdown_table(["a"], [["x|y\nz\\"]]) == ["| a |", "|---|", "| x\\|y z\\\\ |"]


def test_describe_run_without_timings() -> None:
    assert describe_run({"runtime": {"real_time_factor": 0.5}}) == {"Real-time factor": "0.500"}
