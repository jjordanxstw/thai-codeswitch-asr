"""Compare evaluation runs: a results table and an error analysis in Markdown.

:func:`render_comparison` takes runs read with
:func:`~thai_codeswitch_asr.results.load_run` and renders:

- a results table with MER, CER, English-term recall and precision and the
  real-time factor of every run;
- bootstrap confidence intervals of MER and English-term recall, and, for
  runs on the same utterances, how each run's MER compares with the best
  run's (:mod:`thai_codeswitch_asr.significance`);
- MER and English-term recall per English-density bucket, side by side;
- the English terms missed most often, per run;
- per run, an error analysis (:mod:`thai_codeswitch_asr.analysis`): errors
  by script, how English terms were missed, the most frequent English-term
  confusions and the most frequent substitutions within each script;
- the details of every run: model, revisions, decoding, dataset and code.

The sections are described in ``docs/evaluation.md``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

from thai_codeswitch_asr.analysis import TermError, analyze, show
from thai_codeswitch_asr.metrics import DensityBucket, english_terms
from thai_codeswitch_asr.report import describe_run, format_rate, markdown_table
from thai_codeswitch_asr.results import Run
from thai_codeswitch_asr.scoring import AggregateScore
from thai_codeswitch_asr.significance import (
    DEFAULT_CONFIDENCE,
    DEFAULT_RESAMPLES,
    Ratio,
    interval,
    mer_ratio,
    paired_difference,
    term_recall_ratio,
)
from thai_codeswitch_asr.tokens import TokenKind

__all__ = ["SCRIPT_NAMES", "render_comparison"]

SCRIPT_NAMES = {
    TokenKind.THAI: "Thai",
    TokenKind.LATIN: "English",
    TokenKind.NUMBER: "Number",
    TokenKind.OTHER: "Other",
}
"""How each token kind is named in reports."""


def _labels(runs: Sequence[Run]) -> list[str]:
    names = Counter(run.name for run in runs)
    return [
        run.name if names[run.name] == 1 else f"{run.name} ({run.path.as_posix()})" for run in runs
    ]


def _comparable(runs: Sequence[Run]) -> bool:
    def fingerprint(run: Run) -> list[tuple[str, str]]:
        return [(key, score.reference) for key, score in run.corpus.utterances.items()]

    first = fingerprint(runs[0])
    return all(fingerprint(run) == first for run in runs[1:])


def _real_time_factor(run: Run) -> str:
    runtime = run.metadata.get("runtime")
    factor = runtime.get("real_time_factor") if isinstance(runtime, dict) else None
    return f"{factor:.3f}" if isinstance(factor, int | float) else "n/a"


def _limit(run: Run) -> int | None:
    settings = run.metadata.get("run")
    limit = settings.get("limit") if isinstance(settings, dict) else None
    return limit if isinstance(limit, int) else None


def _model(run: Run) -> str:
    backend = run.metadata.get("backend")
    model = backend.get("model") if isinstance(backend, dict) else None
    return str(model) if model else "n/a"


def _results_rows(runs: Sequence[Run], labels: Sequence[str]) -> list[list[str]]:
    rows = []
    for run, label in zip(runs, labels, strict=True):
        overall = run.corpus.overall
        rows.append(
            [
                label,
                _model(run),
                str(overall.utterances),
                format_rate(overall.mer.error_rate),
                format_rate(overall.cer.error_rate),
                format_rate(overall.terms.recall),
                format_rate(overall.terms.precision),
                _real_time_factor(run),
            ]
        )
    return rows


def _groups(runs: Sequence[Run], by_speaker: bool) -> list[list[str]] | None:
    """The speaker of every utterance of every run, or ``None`` to draw utterances.

    A run with a single speaker has nothing to draw from, so it falls back to
    utterances too.
    """
    if not by_speaker or any(run.speakers is None for run in runs):
        return None
    groups = [[(run.speakers or {})[key] for key in run.corpus.utterances] for run in runs]
    return None if any(len(set(run_groups)) < 2 for run_groups in groups) else groups


def _draws_sentence(
    runs: Sequence[Run], groups: list[list[str]] | None, by_speaker: bool, resamples: int, seed: int
) -> str:
    level = f"{DEFAULT_CONFIDENCE:.0%}"
    if groups is not None:
        counts = sorted({len(set(run_groups)) for run_groups in groups})
        speakers = f"{counts[0]} speakers" if len(counts) == 1 else "the speakers of each run"
        return (
            f"{level} bootstrap intervals from {resamples} draws of speakers with replacement, "
            f"each with all of its utterances ({speakers}; seed {seed}). They show how much the "
            "rates could change with other speakers like these; see docs/evaluation.md."
        )
    if not by_speaker:
        why = "Utterances"
    elif any(run.speakers is None for run in runs):
        why = "Some results files give no speaker for their utterances, so utterances"
    else:
        why = "A run has a single speaker, so utterances"
    return (
        f"{level} bootstrap intervals from {resamples} draws of utterances with replacement "
        f"(seed {seed}). {why} are drawn one by one, as if independent; utterances of the same "
        "speaker are not, so the real uncertainty is larger. See docs/evaluation.md."
    )


def _interval_cell(
    run: Run, ratio: Ratio, resamples: int, seed: int, groups: list[str] | None
) -> str:
    scores = list(run.corpus.utterances.values())
    found = interval(scores, ratio, resamples=resamples, seed=seed, groups=groups)
    return "n/a" if found is None else f"{format_rate(found.low)} to {format_rate(found.high)}"


def _interval_lines(
    runs: Sequence[Run],
    labels: Sequence[str],
    resamples: int,
    seed: int,
    groups: list[list[str]] | None,
    by_speaker: bool,
) -> list[str]:
    level = f"{DEFAULT_CONFIDENCE:.0%}"
    rows = []
    for index, (run, label) in enumerate(zip(runs, labels, strict=True)):
        run_groups = None if groups is None else groups[index]
        rows.append(
            [
                label,
                format_rate(run.corpus.overall.mer.error_rate),
                _interval_cell(run, mer_ratio, resamples, seed, run_groups),
                format_rate(run.corpus.overall.terms.recall),
                _interval_cell(run, term_recall_ratio, resamples, seed, run_groups),
            ]
        )
    header = ["Run", "MER", f"MER {level} interval", "Term recall", f"Term recall {level} interval"]
    return [
        _draws_sentence(runs, groups, by_speaker, resamples, seed),
        "",
        *markdown_table(header, rows),
    ]


def _points(difference: float) -> str:
    return f"{difference * 100:+.2f}"


def _paired_lines(
    runs: Sequence[Run],
    labels: Sequence[str],
    resamples: int,
    seed: int,
    groups: list[list[str]] | None,
) -> list[str]:
    rated = [i for i, run in enumerate(runs) if run.corpus.overall.mer.error_rate is not None]
    if not rated:
        return ["No run has an MER to compare."]
    best = min(rated, key=lambda i: runs[i].corpus.overall.mer.error_rate or 0.0)
    best_scores = list(runs[best].corpus.utterances.values())
    level = f"{DEFAULT_CONFIDENCE:.0%}"
    rows = []
    for index in rated:
        if index == best:
            continue
        found = paired_difference(
            list(runs[index].corpus.utterances.values()),
            best_scores,
            resamples=resamples,
            seed=seed,
            groups=None if groups is None else groups[best],
        )
        # No draw has a rate only when nearly every reference is empty.
        cells = (
            ["n/a"] * 3
            if found is None
            else [
                _points(found.difference),
                f"{_points(found.interval.low)} to {_points(found.interval.high)}",
                format_rate(1.0 - found.lower_share),
            ]
        )
        rows.append([labels[index], *cells])
    header = [
        "Run",
        f"MER minus {labels[best]} (points)",
        f"{level} interval",
        f"Draws where {labels[best]} is lower",
    ]
    drawn = "speakers" if groups is not None else "utterances"
    return [
        f"Each run against {labels[best]}, the run with the lowest MER, on the same draws of "
        f"{drawn}. When the interval does not include zero, the gap is unlikely to come from "
        f"the choice of {drawn} alone.",
        "",
        *markdown_table(header, rows),
    ]


def _bucket_table(
    runs: Sequence[Run],
    labels: Sequence[str],
    rate: Callable[[AggregateScore], float | None],
    comparable: bool,
) -> list[str]:
    header = ["English density", *(["Utterances"] if comparable else []), *labels]
    rows = []
    for bucket in DensityBucket:
        totals = [run.corpus.by_bucket[bucket] for run in runs]
        if comparable:
            cells = [format_rate(rate(total)) for total in totals]
            rows.append([bucket.value, str(totals[0].utterances), *cells])
        else:
            cells = [f"{format_rate(rate(total))} ({total.utterances})" for total in totals]
            rows.append([bucket.value, *cells])
    return markdown_table(header, rows)


def _missed_terms_table(
    runs: Sequence[Run], labels: Sequence[str], top: int, comparable: bool
) -> list[str]:
    missed: list[Counter[str]] = []
    seen: list[Counter[str]] = []
    for run in runs:
        missed.append(Counter(t for s in run.corpus.utterances.values() for t in s.missed_terms))
        seen.append(
            Counter(t for s in run.corpus.utterances.values() for t in english_terms(s.reference))
        )
    total = sum(missed, Counter[str]())
    ranked = sorted(total, key=lambda term: (-total[term], term))[:top]
    if not ranked:
        return ["No English term was missed."]
    header = ["Term", *(["In references"] if comparable else []), *labels]
    rows = []
    for term in ranked:
        if comparable:
            rows.append([term, str(seen[0][term]), *(str(counts[term]) for counts in missed)])
        else:
            cells = [f"{m[term]} of {s[term]}" for m, s in zip(missed, seen, strict=True)]
            rows.append([term, *cells])
    return markdown_table(header, rows)


def _analysis_lines(run: Run, top: int) -> list[str]:
    analysis = analyze(
        (score.reference, score.hypothesis) for score in run.corpus.utterances.values()
    )
    lines = ["Errors by script (insertions count under the script of the inserted token):", ""]
    script_rows = [
        [
            SCRIPT_NAMES[kind],
            str(counts.reference_length),
            str(counts.substitutions),
            str(counts.deletions),
            str(counts.insertions),
            format_rate(counts.error_rate),
        ]
        for kind, counts in analysis.by_script.items()
        if counts.reference_length or counts.insertions
    ]
    header = [
        "Script",
        "Reference tokens",
        "Substitutions",
        "Deletions",
        "Insertions",
        "Error rate",
    ]
    lines += [*markdown_table(header, script_rows), ""] if script_rows else ["No tokens.", ""]

    terms = run.corpus.overall.terms.reference_terms
    lines += ["English reference terms inside error regions, by what the model wrote instead:", ""]
    if analysis.term_errors:
        term_rows = [
            [
                kind.value,
                str(analysis.term_errors[kind]),
                format_rate(analysis.term_errors[kind] / terms),
            ]
            for kind in TermError
        ]
        lines += markdown_table(["Model wrote", "Terms", "Share of English terms"], term_rows)
    else:
        lines.append("No English term is inside an error region.")

    lines += ["", f"Most frequent English-term confusions (top {top}):", ""]
    confusions = sorted(analysis.term_confusions.items(), key=lambda item: (-item[1], item[0]))
    if confusions:
        rows = [[show(ref), show(hyp), str(count)] for (ref, hyp), count in confusions[:top]]
        lines += markdown_table(["Reference", "Hypothesis", "Count"], rows)
    else:
        lines.append("None.")

    lines += ["", f"Most frequent substitutions within each script (top {top} per script):", ""]
    substitution_rows = []
    for kind, pairs in analysis.substitutions.items():
        ranked = sorted(pairs.items(), key=lambda item: (-item[1], item[0]))[:top]
        substitution_rows += [
            [SCRIPT_NAMES[kind], show(ref), show(hyp), str(count)] for (ref, hyp), count in ranked
        ]
    if substitution_rows:
        lines += markdown_table(["Script", "Reference", "Hypothesis", "Count"], substitution_rows)
    else:
        lines.append("None.")
    return lines


def render_comparison(
    runs: Sequence[Run],
    *,
    top: int = 10,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    by_speaker: bool = True,
) -> str:
    """Return a Markdown report comparing runs, with an error analysis of each.

    ``top`` limits the lists of missed terms, confusions and substitutions.
    ``resamples`` is the number of bootstrap draws for the confidence
    intervals, made with ``seed``; 0 leaves the intervals out. The draws
    pick whole speakers when ``by_speaker`` is true and every run gives the
    speaker of each utterance, and single utterances otherwise. Raises
    :class:`ValueError` if ``runs`` is empty or ``resamples`` is negative.
    """
    if not runs:
        raise ValueError("no runs to compare")
    if resamples < 0:
        raise ValueError(f"resamples must not be negative, got {resamples}")
    labels = _labels(runs)
    comparable = _comparable(runs)
    lines = [
        "# Benchmark report",
        "",
        f"{len(runs)} {'run' if len(runs) == 1 else 'runs'}. Corpus rates are total edits divided "
        "by total reference length (see docs/metrics.md).",
        "",
    ]
    if not comparable:
        lines += [
            "> **Warning:** the runs were not scored on the same utterances and references, "
            "so their numbers are not directly comparable. Utterance counts are shown in "
            "brackets.",
            "",
        ]
    limited = [label for run, label in zip(runs, labels, strict=True) if _limit(run)]
    if limited:
        lines += [
            f"> **Note:** only part of the dataset was evaluated in: {', '.join(limited)}.",
            "",
        ]
    header = ["Run", "Model", "Utterances", "MER", "CER", "Term recall", "Term precision", "RTF"]
    lines += ["## Results", "", *markdown_table(header, _results_rows(runs, labels)), ""]
    lines += [
        "RTF is the real-time factor: time spent in the model divided by audio length.",
        "",
    ]
    if resamples:
        groups = _groups(runs, by_speaker)
        lines += [
            "## Confidence intervals",
            "",
            *_interval_lines(runs, labels, resamples, seed, groups, by_speaker),
            "",
        ]
        if comparable and len(runs) > 1:
            lines += [
                "## Paired comparison",
                "",
                *_paired_lines(runs, labels, resamples, seed, groups),
                "",
            ]
    lines += [
        "## MER by English density",
        "",
        *_bucket_table(runs, labels, lambda total: total.mer.error_rate, comparable),
        "",
        "## English-term recall by English density",
        "",
        *_bucket_table(runs, labels, lambda total: total.terms.recall, comparable),
        "",
        f"## Most missed English terms (top {top})",
        "",
        *_missed_terms_table(runs, labels, top, comparable),
        "",
        "## Error analysis",
        "",
        "Error regions are stretches of the alignment where the hypothesis differs from "
        "the reference (see docs/evaluation.md).",
    ]
    for run, label in zip(runs, labels, strict=True):
        lines += ["", f"### {label}", "", *_analysis_lines(run, top)]
    lines += ["", "## Runs"]
    for run, label in zip(runs, labels, strict=True):
        details: dict[str, Any] = {
            "Results file": run.path.as_posix(),
            **describe_run(run.metadata),
        }
        lines += ["", f"### {label}", ""]
        lines += [f"- **{key}:** {value}" for key, value in details.items()]
    return "\n".join(lines) + "\n"
