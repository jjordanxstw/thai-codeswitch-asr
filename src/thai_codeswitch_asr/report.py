"""Turn corpus scores into a JSON document and a Markdown report.

The JSON document holds every count, so any number in the Markdown report
can be recomputed from it. Rates are fractions in JSON (``0.125``) and
percentages in Markdown (``12.50%``). Undefined rates are ``null`` in JSON
and ``n/a`` in Markdown.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any

from thai_codeswitch_asr.align import EditCounts
from thai_codeswitch_asr.metrics import TermCounts, UtteranceScore, english_terms
from thai_codeswitch_asr.scoring import AggregateScore, CorpusScore

__all__ = ["corpus_to_dict", "format_rate", "render_markdown"]


def _edit_counts_to_dict(counts: EditCounts) -> dict[str, Any]:
    return {
        "rate": counts.error_rate,
        "errors": counts.errors,
        "reference_length": counts.reference_length,
        "substitutions": counts.substitutions,
        "deletions": counts.deletions,
        "insertions": counts.insertions,
        "matches": counts.matches,
    }


def _term_counts_to_dict(counts: TermCounts) -> dict[str, Any]:
    return {
        "recall": counts.recall,
        "precision": counts.precision,
        "matched": counts.matched,
        "reference_terms": counts.reference_terms,
        "hypothesis_terms": counts.hypothesis_terms,
    }


def _aggregate_to_dict(total: AggregateScore) -> dict[str, Any]:
    return {
        "utterances": total.utterances,
        "empty_references": total.empty_references,
        "mer": _edit_counts_to_dict(total.mer),
        "cer": _edit_counts_to_dict(total.cer),
        "english_terms": _term_counts_to_dict(total.terms),
    }


def _utterance_to_dict(utterance_id: str, score: UtteranceScore) -> dict[str, Any]:
    return {
        "id": utterance_id,
        "reference": score.reference,
        "hypothesis": score.hypothesis,
        "mer": _edit_counts_to_dict(score.mer),
        "cer": _edit_counts_to_dict(score.cer),
        "english_terms": _term_counts_to_dict(score.terms),
        "missed_terms": list(score.missed_terms),
        "english_density": score.english_density,
        "density_bucket": score.density_bucket.value,
    }


def corpus_to_dict(
    corpus: CorpusScore, *, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Return the corpus scores as a JSON-serializable dictionary.

    ``metadata`` (for example the input files and the package version) is
    stored as given under the ``"metadata"`` key.
    """
    return {
        "metadata": dict(metadata or {}),
        "overall": _aggregate_to_dict(corpus.overall),
        "by_density_bucket": {
            bucket.value: _aggregate_to_dict(total) for bucket, total in corpus.by_bucket.items()
        },
        "utterances": [
            _utterance_to_dict(utterance_id, score)
            for utterance_id, score in corpus.utterances.items()
        ],
    }


def format_rate(rate: float | None) -> str:
    """Format a rate as a percentage with two decimals, or ``n/a`` if undefined.

    >>> format_rate(0.12345), format_rate(None)
    ('12.35%', 'n/a')
    """
    return "n/a" if rate is None else f"{rate:.2%}"


def _cell(text: str) -> str:
    """Make text safe to put in a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    lines.extend("| " + " | ".join(_cell(value) for value in row) + " |" for row in rows)
    return lines


def _metadata_lines(metadata: Mapping[str, Any]) -> list[str]:
    return [f"- **{_cell(str(key))}:** {_cell(str(value))}" for key, value in metadata.items()]


def _summary_rows(total: AggregateScore) -> list[list[str]]:
    mer, cer, terms = total.mer, total.cer, total.terms
    return [
        ["Utterances", str(total.utterances)],
        ["MER", format_rate(mer.error_rate)],
        [
            "MER edits",
            f"{mer.substitutions} substitutions, {mer.deletions} deletions, "
            f"{mer.insertions} insertions in {mer.reference_length} tokens",
        ],
        ["CER", format_rate(cer.error_rate)],
        [
            "English-term recall",
            f"{format_rate(terms.recall)} ({terms.matched} of {terms.reference_terms})",
        ],
        [
            "English-term precision",
            f"{format_rate(terms.precision)} ({terms.matched} of {terms.hypothesis_terms})",
        ],
        ["Empty references", str(total.empty_references)],
    ]


def _bucket_rows(corpus: CorpusScore) -> list[list[str]]:
    return [
        [
            bucket.value,
            str(total.utterances),
            str(total.mer.reference_length),
            format_rate(total.mer.error_rate),
            format_rate(total.cer.error_rate),
            format_rate(total.terms.recall),
        ]
        for bucket, total in corpus.by_bucket.items()
    ]


def _worst_rows(corpus: CorpusScore, count: int) -> list[list[str]]:
    with_errors = [
        (utterance_id, score, rate)
        for utterance_id, score in corpus.utterances.items()
        if (rate := score.mer.error_rate) is not None and score.mer.errors > 0
    ]
    # Highest MER first, then the most errors, then by ID.
    with_errors.sort(key=lambda item: (-item[2], -item[1].mer.errors, item[0]))
    return [
        [utterance_id, format_rate(rate), score.reference, score.hypothesis]
        for utterance_id, score, rate in with_errors[:count]
    ]


def _missed_term_rows(corpus: CorpusScore, count: int) -> list[list[str]]:
    missed: Counter[str] = Counter()
    seen: Counter[str] = Counter()
    for score in corpus.utterances.values():
        missed.update(score.missed_terms)
        seen.update(english_terms(score.reference))
    ranked = sorted(missed.items(), key=lambda item: (-item[1], item[0]))[:count]
    return [[term, str(times), str(seen[term])] for term, times in ranked]


def render_markdown(
    corpus: CorpusScore, *, metadata: Mapping[str, Any] | None = None, top: int = 10
) -> str:
    """Return a Markdown report of the corpus scores.

    The report has an overall summary, a breakdown by English density, the
    ``top`` utterances with the highest MER, and the ``top`` most often
    missed English terms.
    """
    lines = ["# Evaluation report", ""]
    if metadata:
        lines += [*_metadata_lines(metadata), ""]
    lines += ["## Overall", ""]
    lines += [*_table(["Metric", "Value"], _summary_rows(corpus.overall)), ""]
    lines += [
        "Corpus rates are total edits divided by total reference length.",
        "",
        "## By English density",
        "",
        *_table(
            ["English density", "Utterances", "Tokens", "MER", "CER", "Term recall"],
            _bucket_rows(corpus),
        ),
        "",
        f"## Highest MER (top {top})",
        "",
    ]
    worst = _worst_rows(corpus, top)
    if worst:
        lines += _table(["ID", "MER", "Reference", "Hypothesis"], worst)
    else:
        lines.append("No utterance has errors.")
    lines += ["", f"## Most missed English terms (top {top})", ""]
    missed = _missed_term_rows(corpus, top)
    if missed:
        lines += _table(["Term", "Missed", "In references"], missed)
    else:
        lines.append("No English term was missed.")
    return "\n".join(lines) + "\n"
