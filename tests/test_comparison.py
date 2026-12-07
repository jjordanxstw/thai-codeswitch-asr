import dataclasses
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr import comparison
from thai_codeswitch_asr.comparison import render_comparison
from thai_codeswitch_asr.results import Run
from thai_codeswitch_asr.scoring import score_corpus

REFERENCES = [
    ("u1", "เดี๋ยว deploy ขึ้น production ก่อน"),
    ("u2", "ประชุม 9 โมง"),
    ("u3", "review PR แล้ว merge"),
]
GOOD = ["เดี๋ยว deploy ขึ้น production ก่อน", "ประชุม 9 โมง", "review pr แล้ว marge"]
BAD = ["เดี๋ยวดีพลอยขึ้น ก่อน", "ประชุม 15 โมง", "รีวิว pr แล้ว merge"]


def make_run(
    name: str,
    hypotheses: list[str],
    *,
    metadata: dict[str, Any] | None = None,
    references: list[tuple[str, str]] = REFERENCES,
    path: str | None = None,
) -> Run:
    corpus = score_corpus(
        (key, reference, hypothesis)
        for (key, reference), hypothesis in zip(references, hypotheses, strict=True)
    )
    return Run(
        name=name,
        path=Path(path or f"outputs/{name}/results.json"),
        metadata=metadata if metadata is not None else {"run": {"name": name}},
        corpus=corpus,
    )


def section(report: str, heading: str) -> str:
    """Return the text under a heading, up to the next heading of the same level."""
    level = heading.split(" ")[0]
    start = report.index(heading + "\n")
    rest = report[start + len(heading) + 1 :]
    ends = [rest.find(f"\n{level} ")] if f"\n{level} " in rest else []
    return rest[: ends[0]] if ends else rest


@pytest.fixture
def report() -> str:
    good = make_run(
        "good",
        GOOD,
        metadata={
            "run": {"name": "good"},
            "backend": {"model": "openai/whisper-small", "revision": "v1"},
            "runtime": {"real_time_factor": 0.25},
        },
    )
    return render_comparison([good, make_run("bad", BAD)], top=10)


class TestResultsTable:
    def test_one_row_per_run(self, report: str) -> None:
        table = section(report, "## Results")
        assert (
            "| Run | Model | Utterances | MER | CER | Term recall | Term precision | RTF |" in table
        )
        assert "| good | openai/whisper-small | 3 | " in table
        assert table.count("| bad | n/a | 3 | ") == 1
        assert "| 0.250 |" in table

    def test_heading_counts_runs(self, report: str) -> None:
        assert report.startswith("# Benchmark report\n\n2 runs. ")
        assert render_comparison([make_run("only", GOOD)]).startswith(
            "# Benchmark report\n\n1 run. "
        )

    def test_comparable_runs_have_no_warning(self, report: str) -> None:
        assert "Warning" not in report
        assert "Note" not in report

    def test_needs_a_run(self) -> None:
        with pytest.raises(ValueError, match="no runs to compare"):
            render_comparison([])

    def test_odd_metadata_is_shown_as_unknown(self) -> None:
        run = make_run("odd", GOOD, metadata={"runtime": [], "backend": "x", "run": "y"})
        table = section(render_comparison([run]), "## Results")
        assert "| odd | n/a | 3 |" in table
        assert table.strip().splitlines()[2].endswith("| n/a |")


class TestDensityTables:
    def test_rates_side_by_side_with_utterance_counts(self, report: str) -> None:
        table = section(report, "## MER by English density")
        assert "| English density | Utterances | good | bad |" in table
        assert "| 0% | 1 | 0.00% | " in table
        assert "| 1-20% | 0 | n/a | n/a |" in table

    def test_term_recall_by_density(self, report: str) -> None:
        table = section(report, "## English-term recall by English density")
        assert "| >50% | 2 | 80.00% | 40.00% |" in table

    def test_different_references_are_flagged(self) -> None:
        other = [("u1", "ไป deploy"), ("u2", "ประชุม 9 โมง"), ("u3", "review PR")]
        runs = [
            make_run("a", GOOD),
            make_run("b", ["ไป deploy", "ประชุม", "review"], references=other),
        ]
        report = render_comparison(runs)
        assert "> **Warning:** the runs were not scored on the same utterances" in report
        table = section(report, "## MER by English density")
        assert "| English density | a | b |" in table
        assert "| 0% | 0.00% (1) | 40.00% (1) |" in table
        missed = section(report, "## Most missed English terms (top 10)")
        assert "| Term | a | b |" in missed
        assert "| merge | 1 of 1 | 0 of 0 |" in missed


class TestMissedTerms:
    def test_ranked_by_total_misses(self, report: str) -> None:
        table = section(report, "## Most missed English terms (top 10)")
        rows = [line for line in table.splitlines() if line.startswith("| ") and "Term" not in line]
        assert rows == [
            "| deploy | 1 | 0 | 1 |",
            "| merge | 1 | 1 | 0 |",
            "| production | 1 | 0 | 1 |",
            "| review | 1 | 0 | 1 |",
        ]

    def test_top_limits_the_list(self) -> None:
        report = render_comparison([make_run("bad", BAD)], top=1)
        table = section(report, "## Most missed English terms (top 1)")
        assert "| deploy |" in table
        assert "| review |" not in table

    def test_perfect_runs(self) -> None:
        perfect = [reference for _, reference in REFERENCES]
        report = render_comparison([make_run("perfect", perfect)])
        assert "No English term was missed." in report
        assert "No English term is inside an error region." in report
        assert report.count("None.") == 2


class TestErrorAnalysis:
    def test_one_section_per_run(self, report: str) -> None:
        analysis = section(report, "## Error analysis")
        assert "### good" in analysis
        assert "### bad" in analysis

    def test_errors_by_script(self, report: str) -> None:
        bad = section(section(report, "## Error analysis"), "### bad")
        assert "| Script | Reference tokens | Substitutions | Deletions | Insertions |" in bad
        assert "| Number | 1 | 1 | 0 | 0 | 100.00% |" in bad
        assert "| Other |" not in bad

    def test_how_english_terms_were_missed(self, report: str) -> None:
        bad = section(section(report, "## Error analysis"), "### bad")
        assert "| written in Thai script | 2 | 40.00% |" in bad
        assert "| left out | 1 | 20.00% |" in bad
        assert "| replaced by another word | 0 | 0.00% |" in bad

    def test_confusions_and_substitutions(self, report: str) -> None:
        analysis = section(report, "## Error analysis")
        good, bad = section(analysis, "### good"), section(analysis, "### bad")
        assert "| deploy | ดีพลอย | 1 |" in bad
        assert "| production | (nothing) | 1 |" in bad
        assert "| Number | 15 | 9 | 1 |" not in bad
        assert "| Number | 9 | 15 | 1 |" in bad
        assert "| English | merge | marge | 1 |" in good

    def test_thai_marks_are_shown_on_a_dotted_circle(self) -> None:
        run = make_run("tones", ["ข่าว"], references=[("u1", "ข้าว")])
        report = render_comparison([run])
        assert "| Thai | \N{DOTTED CIRCLE}\N{THAI CHARACTER MAI THO} | " in report

    def test_empty_run(self) -> None:
        run = make_run("empty", [], references=[])
        report = render_comparison([run])
        assert "No tokens." in report
        assert "| empty | n/a | 0 | n/a |" in report


class TestRunDetails:
    def test_lists_the_file_and_run_details(self, report: str) -> None:
        details = section(report, "## Runs")
        good = section(details, "### good")
        assert "- **Results file:** outputs/good/results.json" in good
        assert "- **Model:** openai/whisper-small at v1" in good

    def test_duplicate_names_are_told_apart_by_path(self) -> None:
        runs = [make_run("same", GOOD, path="a/results.json"), make_run("same", BAD, path="b.json")]
        report = render_comparison(runs)
        assert "| same (a/results.json) |" in report
        assert "### same (b.json)" in report

    def test_partial_runs_are_noted(self) -> None:
        runs = [make_run("quick", GOOD, metadata={"run": {"name": "quick", "limit": 3}})]
        report = render_comparison(runs)
        assert "> **Note:** only part of the dataset was evaluated in: quick." in report
        assert "- **Limit:** first 3 utterances only" in report


class TestConfidenceIntervals:
    def test_intervals_of_every_run(self, report: str) -> None:
        text = section(report, "## Confidence intervals")
        assert (
            "95% bootstrap intervals from 1000 draws of utterances with replacement (seed 0)"
            in (text)
        )
        assert "| Run | MER | MER 95% interval | Term recall | Term recall 95% interval |" in text
        assert text.count("| good | ") == 1
        assert text.count("| bad | ") == 1
        assert "% to " in text

    def test_paired_comparison_against_the_best_run(self, report: str) -> None:
        text = section(report, "## Paired comparison")
        assert "Each run against good, the run with the lowest MER" in text
        assert (
            "| Run | MER minus good (points) | 95% interval | Draws where good is lower |" in text
        )
        row = next(line for line in text.splitlines() if line.startswith("| bad | "))
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        assert cells[1].startswith("+")
        assert " to " in cells[2]
        assert cells[3].endswith("%")
        assert "| good | " not in text

    def test_the_seed_makes_reports_repeatable(self) -> None:
        runs = [make_run("good", GOOD), make_run("bad", BAD)]
        assert render_comparison(runs, resamples=50, seed=3) == render_comparison(
            runs, resamples=50, seed=3
        )
        assert "from 50 draws" in render_comparison(runs, resamples=50, seed=3)
        assert "(seed 3)" in render_comparison(runs, resamples=50, seed=3)

    def test_zero_resamples_leave_the_intervals_out(self) -> None:
        report = render_comparison([make_run("good", GOOD), make_run("bad", BAD)], resamples=0)
        assert "## Confidence intervals" not in report
        assert "## Paired comparison" not in report
        assert "## MER by English density" in report

    def test_rejects_negative_resamples(self) -> None:
        with pytest.raises(ValueError, match="resamples must not be negative, got -1"):
            render_comparison([make_run("good", GOOD)], resamples=-1)

    def test_a_single_run_has_no_paired_comparison(self) -> None:
        report = render_comparison([make_run("good", GOOD)])
        assert "## Confidence intervals" in report
        assert "## Paired comparison" not in report

    def test_runs_on_other_utterances_have_no_paired_comparison(self) -> None:
        other = [("x1", "ไป deploy"), ("x2", "ประชุม"), ("x3", "review")]
        runs = [
            make_run("a", GOOD),
            make_run("b", ["ไป deploy", "ประชุม", "review"], references=other),
        ]
        report = render_comparison(runs)
        assert "## Confidence intervals" in report
        assert "## Paired comparison" not in report

    def test_runs_without_a_rate(self) -> None:
        runs = [make_run(name, [""], references=[("u1", "")]) for name in ("a", "b")]
        report = render_comparison(runs)
        assert "| a | n/a | n/a | n/a | n/a |" in section(report, "## Confidence intervals")
        assert "No run has an MER to compare." in section(report, "## Paired comparison")

    def test_a_comparison_without_usable_draws(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(comparison, "paired_difference", lambda *args, **kwargs: None)
        report = render_comparison([make_run("good", GOOD), make_run("bad", BAD)])
        assert "| bad | n/a | n/a | n/a |" in section(report, "## Paired comparison")


def with_speakers(run: Run, speakers: tuple[str, ...]) -> Run:
    return dataclasses.replace(
        run, speakers=dict(zip(run.corpus.utterances, speakers, strict=True))
    )


class TestSpeakerDraws:
    SPEAKERS = ("spk_a", "spk_a", "spk_b")

    def test_draws_speakers_when_every_run_gives_them(self) -> None:
        runs = [
            with_speakers(make_run("good", GOOD), self.SPEAKERS),
            with_speakers(make_run("bad", BAD), self.SPEAKERS),
        ]
        report = render_comparison(runs)
        intervals = section(report, "## Confidence intervals")
        assert (
            "95% bootstrap intervals from 1000 draws of speakers with replacement, each with "
            "all of its utterances (2 speakers; seed 0)" in intervals
        )
        assert "on the same draws of speakers" in section(report, "## Paired comparison")

    def test_draws_utterances_when_asked(self) -> None:
        runs = [
            with_speakers(make_run("good", GOOD), self.SPEAKERS),
            with_speakers(make_run("bad", BAD), self.SPEAKERS),
        ]
        report = render_comparison(runs, by_speaker=False)
        intervals = section(report, "## Confidence intervals")
        assert "draws of utterances with replacement (seed 0). Utterances are drawn" in intervals
        assert "on the same draws of utterances" in section(report, "## Paired comparison")

    def test_draws_utterances_when_a_run_has_no_speakers(self) -> None:
        runs = [with_speakers(make_run("good", GOOD), self.SPEAKERS), make_run("bad", BAD)]
        intervals = section(render_comparison(runs), "## Confidence intervals")
        assert "Some results files give no speaker for their utterances" in intervals

    def test_speakers_can_change_the_intervals(self) -> None:
        runs = [
            with_speakers(make_run("good", GOOD), self.SPEAKERS),
            with_speakers(make_run("bad", BAD), self.SPEAKERS),
        ]
        by_speaker = section(render_comparison(runs), "## Confidence intervals")
        by_utterance = section(render_comparison(runs, by_speaker=False), "## Confidence intervals")
        rows = [line for line in by_speaker.splitlines() if line.startswith("| bad |")]
        other_rows = [line for line in by_utterance.splitlines() if line.startswith("| bad |")]
        assert rows != other_rows

    def test_draws_utterances_when_a_run_has_one_speaker(self) -> None:
        one = ("spk_a", "spk_a", "spk_a")
        runs = [
            with_speakers(make_run("good", GOOD), one),
            with_speakers(make_run("bad", BAD), one),
        ]
        intervals = section(render_comparison(runs), "## Confidence intervals")
        assert "A run has a single speaker, so utterances are drawn one by one" in intervals
        assert "% to " in intervals
