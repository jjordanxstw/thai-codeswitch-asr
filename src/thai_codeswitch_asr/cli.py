"""Command-line interface.

- ``thai-codeswitch-asr score`` scores a hypotheses file against a
  references file, both JSON Lines with ``id`` and ``text`` fields, and
  writes the results as JSON and as a Markdown report.
- ``thai-codeswitch-asr validate-dataset`` checks a dataset manifest and
  speakers file and summarizes each split.
- ``thai-codeswitch-asr check-prompts`` checks prompt sentences for
  personal information and English-density coverage before recording.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from thai_codeswitch_asr import __version__
from thai_codeswitch_asr.jsonl import JsonlError, read_transcripts
from thai_codeswitch_asr.manifest import Split, Utterance, validate_dataset
from thai_codeswitch_asr.metrics import DensityBucket, english_density
from thai_codeswitch_asr.normalize import normalize
from thai_codeswitch_asr.prompts import check_prompts
from thai_codeswitch_asr.report import corpus_to_dict, format_rate, render_markdown
from thai_codeswitch_asr.scoring import CorpusScore, score_corpus

__all__ = ["build_parser", "main"]

PROGRAM = "thai-codeswitch-asr"


class InputError(Exception):
    """The input files cannot be scored together."""


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the command-line tool."""
    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description="Benchmark tools for Thai-English code-switched speech recognition.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    score = commands.add_parser(
        "score",
        help="score hypotheses against references",
        description=(
            "Score a hypotheses JSONL file against a references JSONL file with MER, CER "
            "and English-term recall, overall and by English density. Both files hold "
            "one JSON object per line with an ID and a text."
        ),
    )
    score.add_argument("references", type=Path, help="references JSONL file")
    score.add_argument("hypotheses", type=Path, help="hypotheses JSONL file")
    score.add_argument("--json", type=Path, metavar="PATH", help="write the full results as JSON")
    score.add_argument("--markdown", type=Path, metavar="PATH", help="write a Markdown report")
    score.add_argument(
        "--allow-missing",
        action="store_true",
        help="score references without a hypothesis as empty hypotheses instead of failing",
    )
    score.add_argument(
        "--top",
        type=int,
        default=10,
        metavar="N",
        help="number of worst utterances and missed terms in the report (default: 10)",
    )
    score.add_argument("--id-field", default="id", help="name of the ID field (default: id)")
    score.add_argument(
        "--text-field", default="text", help="name of the text field (default: text)"
    )
    score.set_defaults(handler=_run_score)

    validate = commands.add_parser(
        "validate-dataset",
        help="check a dataset manifest and speakers file",
        description=(
            "Check a dataset manifest (and optionally its speakers file) against the format "
            "in docs/dataset-format.md, then summarize each split."
        ),
    )
    validate.add_argument("manifest", type=Path, help="manifest JSONL file")
    validate.add_argument("--speakers", type=Path, metavar="PATH", help="speakers JSONL file")
    validate.set_defaults(handler=_run_validate)

    prompts = commands.add_parser(
        "check-prompts",
        help="check prompt sentences before recording",
        description=(
            "Check a prompts JSONL file for format problems, duplicates and anything that "
            "looks like personal information, and check that every English-density bucket "
            "holds enough prompts. See docs/prompts.md."
        ),
    )
    prompts.add_argument("prompts", type=Path, help="prompts JSONL file")
    prompts.add_argument(
        "--min-share",
        type=float,
        default=0.1,
        metavar="FRACTION",
        help="minimum share of prompts in each English-density bucket (default: 0.1)",
    )
    prompts.set_defaults(handler=_run_check_prompts)
    return parser


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _example(ids: Sequence[str]) -> str:
    return f"{len(ids)} (first: {ids[0]!r})"


def _score_files(args: argparse.Namespace) -> tuple[CorpusScore, int]:
    """Read both files and score them; return the scores and the missing count."""
    references = read_transcripts(
        args.references, id_field=args.id_field, text_field=args.text_field
    )
    hypotheses = read_transcripts(
        args.hypotheses, id_field=args.id_field, text_field=args.text_field
    )
    extra = [key for key in hypotheses if key not in references]
    if extra:
        raise InputError(f"hypotheses with no reference: {_example(extra)}")
    missing = [key for key in references if key not in hypotheses]
    if missing and not args.allow_missing:
        raise InputError(
            f"references with no hypothesis: {_example(missing)}; "
            "use --allow-missing to score them as empty"
        )
    triples = ((key, text, hypotheses.get(key, "")) for key, text in references.items())
    return score_corpus(triples), len(missing)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _run_score(args: argparse.Namespace) -> int:
    if args.top < 0:
        raise InputError("--top must not be negative")
    corpus, missing = _score_files(args)
    if args.json:
        metadata: dict[str, Any] = {
            "tool": PROGRAM,
            "version": __version__,
            "references": {"path": args.references.as_posix(), "sha256": _sha256(args.references)},
            "hypotheses": {"path": args.hypotheses.as_posix(), "sha256": _sha256(args.hypotheses)},
            "missing_hypotheses": missing,
        }
        document = corpus_to_dict(corpus, metadata=metadata)
        _write_text(args.json, json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    if args.markdown:
        summary = {
            "References": f"{args.references.as_posix()} (sha256 {_sha256(args.references)[:12]})",
            "Hypotheses": f"{args.hypotheses.as_posix()} (sha256 {_sha256(args.hypotheses)[:12]})",
            "Tool": f"{PROGRAM} {__version__}",
            "Missing hypotheses": missing,
        }
        _write_text(args.markdown, render_markdown(corpus, metadata=summary, top=args.top))
    overall = corpus.overall
    print(f"utterances: {overall.utterances} (missing hypotheses: {missing})")
    print(f"MER: {format_rate(overall.mer.error_rate)}")
    print(f"CER: {format_rate(overall.cer.error_rate)}")
    print(f"English-term recall: {format_rate(overall.terms.recall)}")
    return 0


def _split_summary(utterances: Sequence[Utterance]) -> list[str]:
    lines: list[str] = []
    for split in Split:
        items = [utterance for utterance in utterances if utterance.split is split]
        if not items:
            continue
        speakers = len({utterance.speaker_id for utterance in items})
        known = [item.duration_seconds for item in items if item.duration_seconds is not None]
        hours = f"{sum(known) / 3600:.2f} h" if known else "duration unknown"
        if known and len(known) < len(items):
            hours += f" ({len(items) - len(known)} without duration)"
        buckets = Counter(DensityBucket.of(english_density(normalize(item.text))) for item in items)
        density = ", ".join(f"{bucket.value} {buckets[bucket]}" for bucket in DensityBucket)
        lines.append(
            f"{split}: {len(items)} utterances, {speakers} speakers, {hours}; "
            f"English density: {density}"
        )
    return lines


def _run_validate(args: argparse.Namespace) -> int:
    result = validate_dataset(args.manifest, args.speakers)
    for issue in result.issues:
        print(f"{PROGRAM}: {issue}", file=sys.stderr)
    if not result.ok:
        print(f"{PROGRAM}: error: {len(result.issues)} problems found", file=sys.stderr)
        return 1
    print(f"{args.manifest.as_posix()}: valid")
    for line in _split_summary(result.utterances):
        print(line)
    return 0


def _run_check_prompts(args: argparse.Namespace) -> int:
    if not 0.0 <= args.min_share <= 1.0:
        raise InputError("--min-share must be between 0 and 1")
    result = check_prompts(args.prompts, min_share=args.min_share)
    for issue in result.issues:
        print(f"{PROGRAM}: {issue}", file=sys.stderr)
    density = ", ".join(f"{bucket.value} {count}" for bucket, count in result.bucket_counts.items())
    print(f"{args.prompts.as_posix()}: {len(result.prompts)} prompts")
    print(f"English density: {density}")
    if not result.ok:
        print(f"{PROGRAM}: error: {len(result.issues)} problems found", file=sys.stderr)
        return 1
    return 0


def _use_safe_output() -> None:
    """Escape characters the console cannot show instead of crashing on them."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line tool and return its exit code.

    Returns 0 on success and 1 when the input is invalid. Invalid arguments
    make :mod:`argparse` exit with code 2.
    """
    _use_safe_output()
    args = build_parser().parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.handler
    try:
        return handler(args)
    except (InputError, JsonlError, OSError) as error:
        print(f"{PROGRAM}: error: {error}", file=sys.stderr)
        return 1
