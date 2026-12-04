import json

import pytest

from thai_codeswitch_asr.report import corpus_to_dict, format_rate, render_markdown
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
