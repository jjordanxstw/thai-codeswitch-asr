"""Command-line interface.

- ``thai-codeswitch-asr score`` scores a hypotheses file against a
  references file, both JSON Lines with ``id`` and ``text`` fields, and
  writes the results as JSON and as a Markdown report.
- ``thai-codeswitch-asr validate-dataset`` checks a dataset manifest and
  speakers file and summarizes each split.
- ``thai-codeswitch-asr check-prompts`` checks prompt sentences for
  personal information and English-density coverage before recording.
- ``thai-codeswitch-asr evaluate`` runs a speech recognition model over a
  dataset, scores it and records everything needed to reproduce the run.
- ``thai-codeswitch-asr report`` compares results files in a Markdown
  results table with an error analysis.
- ``thai-codeswitch-asr synthesize`` turns prompt sentences into a
  synthetic training release with a text-to-speech engine.
- ``thai-codeswitch-asr train`` fine-tunes Whisper with a LoRA adapter and
  writes a run config that scores the adapter with ``evaluate``.
- ``thai-codeswitch-asr transcribe`` transcribes audio files with the model
  of a run config, for example a base model plus a trained adapter.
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

from thai_codeswitch_asr import __version__, finetune
from thai_codeswitch_asr.audio import AudioError, read_audio
from thai_codeswitch_asr.backends import create_backend
from thai_codeswitch_asr.comparison import render_comparison
from thai_codeswitch_asr.config import ConfigError, load_run_config
from thai_codeswitch_asr.evaluate import (
    HYPOTHESES_FILE,
    REPORT_FILE,
    RESULTS_FILE,
    EvaluationError,
    describe_dataset,
    evaluate,
)
from thai_codeswitch_asr.jsonl import JsonlError, read_transcripts
from thai_codeswitch_asr.loader import (
    DatasetError,
    download_release,
    load_local,
    require_pinned_revision,
)
from thai_codeswitch_asr.manifest import Split, Utterance, validate_dataset
from thai_codeswitch_asr.metrics import DensityBucket, english_density
from thai_codeswitch_asr.mixing import MixError
from thai_codeswitch_asr.normalize import normalize
from thai_codeswitch_asr.prompts import check_prompts
from thai_codeswitch_asr.report import corpus_to_dict, format_rate, render_markdown
from thai_codeswitch_asr.results import ResultsError, load_run
from thai_codeswitch_asr.scoring import AggregateScore, CorpusScore, score_corpus
from thai_codeswitch_asr.significance import DEFAULT_RESAMPLES
from thai_codeswitch_asr.synthesis import (
    SynthesisError,
    load_synthesis_config,
    synthesize_release,
)
from thai_codeswitch_asr.training import (
    TrainingError,
    load_train_config,
    load_training_data,
    run_training,
)
from thai_codeswitch_asr.tts import TtsError, create_tts_backend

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

    evaluation = commands.add_parser(
        "evaluate",
        help="run a speech recognition model over a dataset and score it",
        description=(
            "Transcribe a dataset release with the model that a run config names, score "
            "the transcripts and write hypotheses.jsonl, results.json and report.md. "
            "Running a model needs the 'asr' extra. See docs/evaluation.md."
        ),
    )
    evaluation.add_argument("config", type=Path, help="run config file (TOML)")
    source = evaluation.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, metavar="DIR", help="local dataset release folder")
    source.add_argument("--hub", metavar="REPO_ID", help="Hugging Face dataset repository")
    evaluation.add_argument(
        "--revision", help="commit hash or tag of the Hub dataset (required with --hub)"
    )
    evaluation.add_argument(
        "--split",
        choices=[split.value for split in Split],
        default=Split.TEST.value,
        help="split to evaluate (default: test)",
    )
    evaluation.add_argument(
        "--output-dir",
        type=Path,
        metavar="DIR",
        help="folder for the output files (default: outputs/<run name>)",
    )
    evaluation.add_argument(
        "--limit", type=int, metavar="N", help="evaluate only the first N utterances"
    )
    evaluation.set_defaults(handler=_run_evaluate)

    report = commands.add_parser(
        "report",
        help="compare results files in a Markdown report",
        description=(
            "Compare the results files of evaluate (or score --json) in a Markdown report: "
            "a results table, rates by English density, the most missed English terms and "
            "an error analysis of each run. See docs/evaluation.md."
        ),
    )
    report.add_argument("results", type=Path, nargs="+", help="results JSON files")
    report.add_argument(
        "-o", "--output", type=Path, metavar="PATH", help="write the report to a file"
    )
    report.add_argument(
        "--top",
        type=int,
        default=10,
        metavar="N",
        help="length of the lists of missed terms, confusions and substitutions (default: 10)",
    )
    report.add_argument(
        "--resamples",
        type=int,
        default=DEFAULT_RESAMPLES,
        metavar="N",
        help=(
            "bootstrap draws for the confidence intervals; 0 leaves them out "
            f"(default: {DEFAULT_RESAMPLES})"
        ),
    )
    report.add_argument(
        "--seed", type=int, default=0, help="seed of the bootstrap draws (default: 0)"
    )
    report.add_argument(
        "--resample-by",
        choices=("speaker", "utterance"),
        default="speaker",
        help=(
            "draw whole speakers, or single utterances, in the bootstrap; speakers need "
            "results files from evaluate (default: speaker)"
        ),
    )
    report.set_defaults(handler=_run_report)

    synthesize = commands.add_parser(
        "synthesize",
        help="turn prompts into synthetic training speech",
        description=(
            "Check a prompts file, read every prompt aloud with the text-to-speech engine "
            "and synthetic speakers of a synthesis config, and write a training release "
            "(manifest.jsonl, speakers.jsonl, audio/, synthesis.json). Synthetic speech "
            "goes to the train split only. Needs the 'tts' extra and eSpeak NG. See "
            "docs/synthetic-speech.md."
        ),
    )
    synthesize.add_argument("config", type=Path, help="synthesis config file (TOML)")
    synthesize.add_argument("prompts", type=Path, help="prompts JSONL file")
    synthesize.add_argument(
        "--output-dir",
        type=Path,
        metavar="DIR",
        help="new folder for the release (default: data/synthetic/<config name>)",
    )
    synthesize.add_argument(
        "--limit", type=int, metavar="N", help="synthesize only the first N prompts"
    )
    synthesize.set_defaults(handler=_run_synthesize)

    train = commands.add_parser(
        "train",
        help="fine-tune Whisper with a LoRA adapter",
        description=(
            "Fine-tune the Whisper model of a training config with a LoRA adapter on the "
            "train split of its datasets, mixing real and synthetic speech as configured. "
            "Writes run.json, metrics.jsonl, the adapter and evaluate.toml, a run config "
            "that scores the adapter. Needs the 'train' extra. See docs/training.md."
        ),
    )
    train.add_argument("config", type=Path, help="training config file (TOML)")
    train.add_argument(
        "--output-dir",
        type=Path,
        metavar="DIR",
        help="new folder for the run (default: outputs/train/<config name>)",
    )
    train.set_defaults(handler=_run_train)

    transcribe = commands.add_parser(
        "transcribe",
        help="transcribe audio files with a model",
        description=(
            "Transcribe audio files with the backend of a run config, such as a baseline "
            "config or the evaluate.toml that train writes for an adapter. Prints one line "
            "per file: the path, a tab and the transcript. Needs the 'asr' extra, and the "
            "'train' extra for an adapter."
        ),
    )
    transcribe.add_argument("config", type=Path, help="run config file (TOML)")
    transcribe.add_argument("audio", type=Path, nargs="+", help="audio files")
    transcribe.add_argument(
        "--json", action="store_true", help="print JSON lines with 'audio' and 'text'"
    )
    transcribe.set_defaults(handler=_run_transcribe)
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
    print(f"utterances: {corpus.overall.utterances} (missing hypotheses: {missing})")
    _print_rates(corpus.overall)
    return 0


def _print_rates(overall: AggregateScore) -> None:
    print(f"MER: {format_rate(overall.mer.error_rate)}")
    print(f"CER: {format_rate(overall.cer.error_rate)}")
    print(f"English-term recall: {format_rate(overall.terms.recall)}")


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


def _print_progress(done: int, total: int) -> None:
    print(f"transcribed {done}/{total} utterances", file=sys.stderr)


def _run_evaluate(args: argparse.Namespace) -> int:
    if args.limit is not None and args.limit < 1:
        raise InputError("--limit must be at least 1")
    if args.hub is not None and args.revision is None:
        raise InputError("--revision is required with --hub")
    if args.hub is None and args.revision is not None:
        raise InputError("--revision only applies to --hub")
    config = load_run_config(args.config)
    split = Split(args.split)
    if args.hub is not None:
        try:
            require_pinned_revision(args.revision)
        except ValueError as error:
            raise InputError(f"--revision: {error}") from error
        dataset, commit = download_release(args.hub, revision=args.revision, split=split)
        hub = {"repo_id": args.hub, "revision": args.revision, "commit": commit}
        info = describe_dataset(dataset, split=split, hub=hub)
    else:
        dataset = load_local(args.dataset, split=split)
        info = describe_dataset(dataset, split=split)
    output_dir: Path = args.output_dir or Path("outputs") / config.name
    result = evaluate(
        config,
        dataset,
        output_dir=output_dir,
        dataset_info=info,
        limit=args.limit,
        progress=_print_progress,
    )
    runtime = result.runtime
    print(f"{config.name}: {runtime.utterances} utterances from the {split} split")
    _print_rates(result.corpus.overall)
    factor = runtime.real_time_factor
    print(
        f"real-time factor: {'n/a' if factor is None else f'{factor:.3f}'} "
        f"({runtime.transcribe_seconds:.1f} s for {runtime.audio_seconds:.1f} s of audio)"
    )
    print(f"wrote {HYPOTHESES_FILE}, {RESULTS_FILE} and {REPORT_FILE} to {output_dir.as_posix()}")
    return 0


def _run_report(args: argparse.Namespace) -> int:
    if args.top < 0:
        raise InputError("--top must not be negative")
    if args.resamples < 0:
        raise InputError("--resamples must not be negative")
    runs = [load_run(path) for path in args.results]
    text = render_comparison(
        runs,
        top=args.top,
        resamples=args.resamples,
        seed=args.seed,
        by_speaker=args.resample_by == "speaker",
    )
    if args.output is None:
        sys.stdout.write(text)
        return 0
    _write_text(args.output, text)
    print(f"wrote a report on {len(runs)} runs to {args.output.as_posix()}")
    return 0


def _run_synthesize(args: argparse.Namespace) -> int:
    if args.limit is not None and args.limit < 1:
        raise InputError("--limit must be at least 1")
    config = load_synthesis_config(args.config)
    checked = check_prompts(args.prompts, min_share=0.0)
    for issue in checked.issues:
        print(f"{PROGRAM}: {issue}", file=sys.stderr)
    if not checked.ok:
        raise InputError(f"{len(checked.issues)} problems in the prompts; fix them first")
    backend = create_tts_backend(config.backend)
    output_dir: Path = args.output_dir or Path("data") / "synthetic" / config.name
    prompts_info = {
        "path": args.prompts.as_posix(),
        "sha256": _sha256(args.prompts),
        "prompts": len(checked.prompts),
        "limit": args.limit,
    }
    result = synthesize_release(
        config,
        checked.prompts[: args.limit],
        backend,
        output_dir,
        prompts_info=prompts_info,
        progress=lambda done, total: print(f"synthesized {done}/{total}", file=sys.stderr),
    )
    print(
        f"{config.name}: {result.utterances} utterances, {result.speakers} speakers, "
        f"{result.audio_seconds / 60:.1f} min of synthetic speech (train split)"
    )
    print(f"wrote the release to {output_dir.as_posix()}")
    return 0


def _run_train(args: argparse.Namespace) -> int:
    config = load_train_config(args.config)
    output_dir: Path = args.output_dir or Path("outputs") / "train" / config.name
    if output_dir.exists() and any(output_dir.iterdir()):
        raise InputError(f"{output_dir.as_posix()} is not empty; choose a new folder")
    data = load_training_data(config)
    print(
        f"{config.name}: {len(data.pool)} training and {len(data.validation)} validation "
        "utterances",
        file=sys.stderr,
    )
    engine = finetune.WhisperLoraEngine(config)
    every = max(1, config.optimization.max_steps // 100)

    def progress(step: int, total: int, loss: float) -> None:
        if step % every == 0 or step == total:
            print(f"step {step}/{total}: training loss {loss:.4f}", file=sys.stderr)

    result = run_training(config, engine, data, output_dir, progress=progress)
    summary = result.summary
    print(
        f"{config.name}: {summary['steps']} steps, "
        f"final training loss {summary['final_train_loss']:.4f}"
    )
    if summary["best_validation_loss"] is not None:
        print(
            f"best validation loss {summary['best_validation_loss']:.4f} "
            f"at step {summary['best_validation_step']}"
        )
    print(f"adapter: {result.adapter.as_posix()}")
    print(f"score it: {PROGRAM} evaluate {result.evaluate_config.as_posix()} --dataset DIR")
    return 0


def _run_transcribe(args: argparse.Namespace) -> int:
    config = load_run_config(args.config)
    backend = create_backend(config.backend, seed=config.seed)
    paths: list[Path] = args.audio
    for start in range(0, len(paths), config.batch_size):
        batch = paths[start : start + config.batch_size]
        texts = backend.transcribe([read_audio(path) for path in batch])
        for path, text in zip(batch, texts, strict=True):
            if args.json:
                print(json.dumps({"audio": path.as_posix(), "text": text}, ensure_ascii=False))
            else:
                print(f"{path.as_posix()}	{text}")
    return 0


def _use_safe_output() -> None:
    """Escape characters the console cannot show instead of crashing on them."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line tool and return its exit code.

    Returns 0 on success and 1 when the input is invalid or an optional
    dependency is missing. Invalid arguments make :mod:`argparse` exit with
    code 2.
    """
    _use_safe_output()
    args = build_parser().parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.handler
    try:
        return handler(args)
    except (
        AudioError,
        ConfigError,
        DatasetError,
        EvaluationError,
        ImportError,
        InputError,
        JsonlError,
        MixError,
        OSError,
        ResultsError,
        SynthesisError,
        TrainingError,
        TtsError,
    ) as error:
        print(f"{PROGRAM}: error: {error}", file=sys.stderr)
        return 1
