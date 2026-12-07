"""Run a speech recognition backend over a dataset, then score and record it.

:func:`evaluate` transcribes the utterances of a dataset with the backend a
run config names, scores the transcripts with the same metrics as
``thai-codeswitch-asr score``, and writes three files to an output folder:

- ``hypotheses.jsonl``: one ``{"id": ..., "text": ...}`` object per
  utterance, in dataset order, so it can be scored again with ``score``;
- ``results.json``: every count, overall, per English-density bucket and
  per utterance (with its speaker), and everything needed to reproduce the
  run: the config, the model and its revision, the decoding options, the
  dataset and its revision, the code version and the runtime;
- ``report.md``: a Markdown report of the scores.

The format of the results is described in ``docs/evaluation.md`` and the
design in ADR 0008.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from thai_codeswitch_asr import __version__
from thai_codeswitch_asr.audio import read_audio
from thai_codeswitch_asr.backends import AsrBackend, AudioClip, create_backend
from thai_codeswitch_asr.config import RunConfig
from thai_codeswitch_asr.loader import LocalDataset
from thai_codeswitch_asr.manifest import Split, Utterance
from thai_codeswitch_asr.report import corpus_to_dict, describe_run, render_markdown
from thai_codeswitch_asr.scoring import CorpusScore, score_corpus

__all__ = [
    "HYPOTHESES_FILE",
    "REPORT_FILE",
    "RESULTS_FILE",
    "Evaluation",
    "EvaluationError",
    "Runtime",
    "Transcripts",
    "describe_dataset",
    "evaluate",
    "git_state",
    "transcribe_dataset",
]

HYPOTHESES_FILE = "hypotheses.jsonl"
RESULTS_FILE = "results.json"
REPORT_FILE = "report.md"
_TOOL = "thai-codeswitch-asr"

AudioReader = Callable[[Path], AudioClip]
"""Decodes an audio file into a 16 kHz mono clip, such as :func:`read_audio`."""
Progress = Callable[[int, int], None]
"""Called after each batch with the number of utterances done and the total."""


class EvaluationError(Exception):
    """An evaluation cannot run, or a backend misbehaved."""


@dataclass(frozen=True, slots=True)
class Transcripts:
    """What a backend produced for a list of utterances."""

    texts: Mapping[str, str]
    """Transcripts by utterance ID, in dataset order."""
    audio_seconds: float
    """Total length of the audio."""
    transcribe_seconds: float
    """Time spent in the backend, not counting audio decoding."""


@dataclass(frozen=True, slots=True)
class Runtime:
    """How long an evaluation took."""

    utterances: int
    audio_seconds: float
    transcribe_seconds: float
    model_load_seconds: float | None
    """Time to create the backend; ``None`` if it was created elsewhere."""

    @property
    def real_time_factor(self) -> float | None:
        """Transcription time divided by audio length; below 1 is faster than real time."""
        if self.audio_seconds <= 0:
            return None
        return self.transcribe_seconds / self.audio_seconds

    def to_dict(self) -> dict[str, Any]:
        """Return the timings as a JSON-serializable dictionary."""
        return {
            "utterances": self.utterances,
            "audio_seconds": self.audio_seconds,
            "transcribe_seconds": self.transcribe_seconds,
            "real_time_factor": self.real_time_factor,
            "model_load_seconds": self.model_load_seconds,
        }


@dataclass(frozen=True)
class Evaluation:
    """The outcome of :func:`evaluate`."""

    corpus: CorpusScore
    runtime: Runtime
    metadata: Mapping[str, Any]
    """Everything recorded about the run, as stored in the results file."""
    hypotheses_path: Path
    results_path: Path
    report_path: Path


def transcribe_dataset(
    dataset: LocalDataset,
    backend: AsrBackend,
    *,
    utterances: Sequence[Utterance] | None = None,
    batch_size: int = 8,
    read: AudioReader = read_audio,
    progress: Progress | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> Transcripts:
    """Transcribe utterances of a dataset (all of them by default) in batches.

    Raises :class:`EvaluationError` if the backend does not return one
    string per clip.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    items = dataset.utterances if utterances is None else utterances
    texts: dict[str, str] = {}
    audio_seconds = 0.0
    transcribe_seconds = 0.0
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        clips = [read(dataset.audio_path(utterance)) for utterance in batch]
        audio_seconds += sum(clip.duration_seconds for clip in clips)
        started = clock()
        outputs = backend.transcribe(clips)
        transcribe_seconds += clock() - started
        if len(outputs) != len(clips) or not all(isinstance(text, str) for text in outputs):
            raise EvaluationError(
                f"the backend returned {len(outputs)} results for {len(clips)} clips; "
                "expected one string per clip"
            )
        texts.update((utterance.id, text) for utterance, text in zip(batch, outputs, strict=True))
        if progress is not None:
            progress(len(texts), len(items))
    return Transcripts(texts, audio_seconds, transcribe_seconds)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe_dataset(
    dataset: LocalDataset, *, split: Split | None, hub: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Return what the results record about a dataset.

    ``hub`` holds the ``repo_id``, ``revision`` and ``commit`` of a release
    downloaded with :func:`~thai_codeswitch_asr.loader.download_release`.
    """
    info: dict[str, Any] = {"source": "hub", **hub} if hub else {"source": "local"}
    info["path"] = dataset.root.as_posix()
    info["split"] = None if split is None else split.value
    info["manifest_sha256"] = _sha256_file(dataset.root / "manifest.jsonl")
    info["utterances"] = len(dataset.utterances)
    return info


def git_state(directory: Path | None = None) -> dict[str, Any] | None:
    """Return the commit of the git checkout holding this package, if any.

    ``dirty`` is true when files differ from that commit, so the commit
    alone does not reproduce the run. Returns ``None`` outside a git
    checkout, for example for an installed wheel.
    """
    directory = directory or Path(__file__).resolve().parent

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout

    try:
        commit = git("rev-parse", "HEAD").strip()
        status = git("status", "--porcelain")
    except (OSError, subprocess.SubprocessError):
        return None
    return {"commit": commit, "dirty": bool(status.strip())}


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def evaluate(
    config: RunConfig,
    dataset: LocalDataset,
    *,
    output_dir: Path,
    dataset_info: Mapping[str, Any],
    limit: int | None = None,
    backend: AsrBackend | None = None,
    read: AudioReader = read_audio,
    progress: Progress | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> Evaluation:
    """Transcribe a dataset, score it and write the results to ``output_dir``.

    The backend is created from ``config`` unless one is passed. ``limit``
    evaluates only the first utterances, for a quick check; it is recorded
    in the results. ``dataset_info`` is stored as given (see
    :func:`describe_dataset`).

    Raises :class:`EvaluationError` if there is nothing to evaluate.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    utterances = dataset.utterances[:limit]
    if not utterances:
        raise EvaluationError("the dataset has no utterances to evaluate")
    model_load_seconds: float | None = None
    if backend is None:
        started = clock()
        backend = create_backend(config.backend, seed=config.seed)
        model_load_seconds = clock() - started
    transcripts = transcribe_dataset(
        dataset,
        backend,
        utterances=utterances,
        batch_size=config.batch_size,
        read=read,
        progress=progress,
        clock=clock,
    )
    corpus = score_corpus(
        (utterance.id, utterance.text, transcripts.texts[utterance.id]) for utterance in utterances
    )
    runtime = Runtime(
        utterances=len(utterances),
        audio_seconds=transcripts.audio_seconds,
        transcribe_seconds=transcripts.transcribe_seconds,
        model_load_seconds=model_load_seconds,
    )

    hypotheses = "".join(
        json.dumps({"id": key, "text": text}, ensure_ascii=False) + "\n"
        for key, text in transcripts.texts.items()
    )
    hypotheses_path = output_dir / HYPOTHESES_FILE
    _write_text(hypotheses_path, hypotheses)
    metadata: dict[str, Any] = {
        "tool": _TOOL,
        "version": __version__,
        "command": "evaluate",
        "run": {
            "name": config.name,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "seed": config.seed,
            "batch_size": config.batch_size,
            "limit": limit,
        },
        "config": {
            "path": None if config.path is None else config.path.as_posix(),
            "sha256": config.sha256,
            "values": config.to_dict(),
        },
        "git": git_state(),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "backend": backend.describe(),
        "dataset": dict(dataset_info),
        "runtime": runtime.to_dict(),
        "hypotheses": {
            "path": HYPOTHESES_FILE,
            "sha256": hashlib.sha256(hypotheses.encode("utf-8")).hexdigest(),
        },
    }
    results_path = output_dir / RESULTS_FILE
    document = corpus_to_dict(corpus, metadata=metadata)
    # The speaker of each utterance lets ``report`` draw whole speakers in its
    # bootstrap intervals (ADR 0014).
    speakers = {utterance.id: utterance.speaker_id for utterance in utterances}
    for item in document["utterances"]:
        item["speaker_id"] = speakers[item["id"]]
    _write_text(results_path, json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    report_path = output_dir / REPORT_FILE
    _write_text(report_path, render_markdown(corpus, metadata=describe_run(metadata)))
    return Evaluation(corpus, runtime, metadata, hypotheses_path, results_path, report_path)
