"""Fine-tuning configs, and the training loop that runs any training engine.

A fine-tuning config is a TOML file committed to git (``docs/training.md``,
ADR 0011)::

    name = "lora-whisper-small-real"
    seed = 0

    [model]
    base = "openai/whisper-small"
    revision = "973afd24965f72e36ca33b3055d56a652f456b4d"

    [lora]
    r = 16

    [data]
    datasets = ["data/release"]
    synthetic_share = 0.0

    [training]
    max_steps = 2000

The training engine, which owns the model and the optimizer, is separate
from the loop that draws data, logs, validates and saves, so the loop is
tested without PyTorch (``thai_codeswitch_asr.finetune`` has the Whisper
engine).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from thai_codeswitch_asr.audio import read_audio
from thai_codeswitch_asr.backends import AudioClip
from thai_codeswitch_asr.config import ConfigError, Options, check_name
from thai_codeswitch_asr.evaluate import git_state
from thai_codeswitch_asr.loader import (
    LocalDataset,
    download_release,
    load_local,
    require_pinned_revision,
)
from thai_codeswitch_asr.manifest import Split, Utterance
from thai_codeswitch_asr.metrics import DensityBucket
from thai_codeswitch_asr.mixing import MixError, MixSettings, TrainingMix
from thai_codeswitch_asr.tracking import RunLog

__all__ = [
    "ADAPTER_FOLDER",
    "EVALUATE_CONFIG",
    "Batch",
    "DataSource",
    "LoraSettings",
    "ModelSettings",
    "OptimizationSettings",
    "StepResult",
    "TrainConfig",
    "TrainingData",
    "TrainingEngine",
    "TrainingError",
    "TrainingResult",
    "linear_schedule",
    "load_train_config",
    "load_training_data",
    "parse_train_config",
    "run_training",
    "write_evaluate_config",
]

ADAPTER_FOLDER = "adapter"
"""Folder of the final adapter inside a run folder."""
EVALUATE_CONFIG = "evaluate.toml"
"""Run config, written next to the adapter, that scores it with ``evaluate``."""

_DEVICE = re.compile(r"auto|cpu|mps|cuda(?::\d+)?")
TRAINING_DTYPES = ("float32", "bfloat16")
"""Precisions for training. ``float16`` needs loss scaling, which is not implemented."""


@dataclass(frozen=True, slots=True)
class ModelSettings:
    """The base model and where to train it."""

    base: str
    """Hub ID of a Whisper checkpoint."""
    revision: str
    """Commit hash or tag of the base model."""
    language: str = "th"
    """Language token placed before every training transcript."""
    device: str = "cpu"
    dtype: str = "float32"


@dataclass(frozen=True, slots=True)
class LoraSettings:
    """The LoRA adapter: its rank, scaling, dropout and the layers it adapts."""

    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")


@dataclass(frozen=True, slots=True)
class DataSource:
    """A dataset release: a local folder, or a Hub repository at a revision."""

    path: str | None = None
    repo_id: str | None = None
    revision: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the source as a JSON-serializable dictionary."""
        if self.path is not None:
            return {"path": self.path}
        return {"repo": self.repo_id, "revision": self.revision}


@dataclass(frozen=True, slots=True)
class OptimizationSettings:
    """How long and how fast to train, and when to validate and save."""

    max_steps: int
    """Number of optimizer steps."""
    batch_size: int = 8
    gradient_accumulation: int = 1
    """Batches whose gradients are added up before each optimizer step."""
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    warmup_steps: int = 0
    """Steps over which the learning rate rises from 0; it then falls linearly to 0."""
    max_grad_norm: float = 1.0
    eval_every: int = 0
    """Steps between validation losses; 0 validates only after the last step."""
    save_every: int = 0
    """Steps between checkpoints; 0 saves only the final adapter."""
    max_validation_utterances: int | None = None
    """Use only the first utterances of the validation split, to save time."""


@dataclass(frozen=True)
class TrainConfig:
    """Everything a fine-tuning run needs."""

    name: str
    model: ModelSettings
    optimization: OptimizationSettings
    sources: tuple[DataSource, ...]
    lora: LoraSettings = field(default_factory=LoraSettings)
    mix: MixSettings = field(default_factory=MixSettings)
    seed: int = 0
    path: Path | None = field(default=None, compare=False)
    sha256: str | None = field(default=None, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as a JSON-serializable dictionary."""
        model, lora, optimization = self.model, self.lora, self.optimization
        return {
            "name": self.name,
            "seed": self.seed,
            "model": {
                "base": model.base,
                "revision": model.revision,
                "language": model.language,
                "device": model.device,
                "dtype": model.dtype,
            },
            "lora": {
                "r": lora.r,
                "alpha": lora.alpha,
                "dropout": lora.dropout,
                "target_modules": list(lora.target_modules),
            },
            "data": {
                "datasets": [source.to_dict() for source in self.sources],
                **self.mix.to_dict(),
            },
            "training": {
                "max_steps": optimization.max_steps,
                "batch_size": optimization.batch_size,
                "gradient_accumulation": optimization.gradient_accumulation,
                "learning_rate": optimization.learning_rate,
                "weight_decay": optimization.weight_decay,
                "warmup_steps": optimization.warmup_steps,
                "max_grad_norm": optimization.max_grad_norm,
                "eval_every": optimization.eval_every,
                "save_every": optimization.save_every,
                "max_validation_utterances": optimization.max_validation_utterances,
            },
        }


def _pinned(revision: str, where: str) -> str:
    try:
        return require_pinned_revision(revision)
    except ValueError as error:
        raise ConfigError(f"{where}: {error}") from error


def _model(table: Mapping[str, Any]) -> ModelSettings:
    options = Options(table, "[model]")
    base = options.string("base")
    revision = _pinned(options.string("revision"), "[model]")
    language = options.string("language", default="th")
    device = options.string("device", default="cpu")
    if not _DEVICE.fullmatch(device):
        raise ConfigError("[model]: 'device' must be cpu, cuda, cuda:N, mps or auto")
    dtype = options.choice("dtype", TRAINING_DTYPES, default="float32")
    options.finish()
    return ModelSettings(base, revision, language, device, dtype)


def _lora(table: Mapping[str, Any]) -> LoraSettings:
    options = Options(table, "[lora]")
    settings = LoraSettings(
        r=options.integer("r", default=16, minimum=1),
        alpha=options.integer("alpha", default=32, minimum=1),
        dropout=options.number("dropout", default=0.05, minimum=0.0, maximum=0.9),
        target_modules=tuple(options.strings("target_modules", default=("q_proj", "v_proj"))),
    )
    options.finish()
    return settings


def _source(entry: Any, index: int) -> DataSource:
    where = f"[data] datasets[{index}]"
    if isinstance(entry, str) and entry.strip():
        return DataSource(path=entry)
    if not isinstance(entry, dict):
        raise ConfigError(f"{where}: must be a folder or a table with 'repo' and 'revision'")
    options = Options(entry, where)
    repo = options.string("repo")
    revision = _pinned(options.string("revision"), where)
    options.finish()
    return DataSource(repo_id=repo, revision=revision)


def _data(table: Mapping[str, Any]) -> tuple[tuple[DataSource, ...], MixSettings]:
    options = Options(table, "[data]")
    entries = options.raw("datasets")
    if not isinstance(entries, list) or not entries:
        raise ConfigError("[data]: 'datasets' must list one or more dataset releases")
    sources = tuple(_source(entry, index) for index, entry in enumerate(entries))
    share = options.number("synthetic_share", default=0.0, minimum=0.0, maximum=1.0)
    weights_table = options.table("density_weights", required=False)
    options.finish()
    labels = {bucket.value: bucket for bucket in DensityBucket}
    unknown = sorted(set(weights_table) - set(labels))
    if unknown:
        raise ConfigError(
            f"[data] density_weights: unknown bucket {', '.join(map(repr, unknown))}; "
            f"use {', '.join(labels)}"
        )
    weights_reader = Options(weights_table, "[data] density_weights")
    weights = {
        bucket: weights_reader.number(label, default=1.0, minimum=0.0)
        for label, bucket in labels.items()
    }
    try:
        mix = MixSettings(synthetic_share=share, density_weights=weights)
    except MixError as error:
        raise ConfigError(f"[data]: {error}") from error
    return sources, mix


def _optimization(table: Mapping[str, Any]) -> OptimizationSettings:
    options = Options(table, "[training]")
    settings = OptimizationSettings(
        max_steps=options.integer("max_steps", minimum=1),
        batch_size=options.integer("batch_size", default=8, minimum=1),
        gradient_accumulation=options.integer("gradient_accumulation", default=1, minimum=1),
        learning_rate=options.number("learning_rate", default=1e-4, greater_than=0.0),
        weight_decay=options.number("weight_decay", default=0.0, minimum=0.0),
        warmup_steps=options.integer("warmup_steps", default=0, minimum=0),
        max_grad_norm=options.number("max_grad_norm", default=1.0, greater_than=0.0),
        eval_every=options.integer("eval_every", default=0, minimum=0),
        save_every=options.integer("save_every", default=0, minimum=0),
        max_validation_utterances=options.optional_integer("max_validation_utterances", minimum=1),
    )
    options.finish()
    if settings.warmup_steps >= settings.max_steps:
        raise ConfigError("[training]: 'warmup_steps' must be less than 'max_steps'")
    return settings


def parse_train_config(table: Mapping[str, Any]) -> TrainConfig:
    """Validate a fine-tuning config."""
    options = Options(table, "config")
    name = check_name(options.string("name"))
    seed = options.integer("seed", default=0, minimum=0)
    model = _model(options.table("model"))
    lora = _lora(options.table("lora", required=False))
    sources, mix = _data(options.table("data"))
    optimization = _optimization(options.table("training"))
    options.finish()
    return TrainConfig(
        name=name,
        model=model,
        optimization=optimization,
        sources=sources,
        lora=lora,
        mix=mix,
        seed=seed,
    )


def load_train_config(path: Path) -> TrainConfig:
    """Read and validate a fine-tuning config file (UTF-8 TOML)."""
    data = path.read_bytes()
    try:
        config = parse_train_config(tomllib.loads(data.decode("utf-8")))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"{path}: not a valid UTF-8 TOML file: {error}") from error
    except ConfigError as error:
        raise ConfigError(f"{path}: {error}") from error
    return replace(config, path=path, sha256=hashlib.sha256(data).hexdigest())


class TrainingError(Exception):
    """Training cannot start, or it diverged."""


Batch = tuple[list[AudioClip], list[str]]
"""Clips and their transcripts."""


@dataclass(frozen=True, slots=True)
class StepResult:
    """What one optimizer step reports."""

    loss: float
    """Mean training loss over the step's batches."""
    learning_rate: float
    grad_norm: float
    """Gradient norm before clipping."""


class TrainingEngine(Protocol):
    """What the training loop needs from a model and its optimizer."""

    def describe(self) -> dict[str, Any]:
        """Return a JSON-serializable description: model, adapter settings, versions."""
        ...

    def train_step(self, batches: Sequence[Batch]) -> StepResult:
        """Run one optimizer step over ``batches`` (gradient accumulation)."""
        ...

    def validation_loss(self, batches: Sequence[Batch]) -> float:
        """Return the mean loss over ``batches`` without training."""
        ...

    def save(self, directory: Path) -> None:
        """Save the adapter (and what is needed to load it) to ``directory``."""
        ...


def linear_schedule(step: int, warmup_steps: int, max_steps: int) -> float:
    """Return the learning-rate multiplier after ``step`` optimizer steps.

    It rises linearly from 0 over the warmup, then falls linearly to 0 at
    ``max_steps``, as in common Transformers recipes.

    >>> [linear_schedule(step, 2, 6) for step in range(7)]
    [0.0, 0.5, 1.0, 0.75, 0.5, 0.25, 0.0]
    """
    if step < warmup_steps:
        return step / warmup_steps
    return max(0.0, (max_steps - step) / max(1, max_steps - warmup_steps))


@dataclass(frozen=True)
class TrainingData:
    """Training and validation utterances, with audio paths made absolute."""

    pool: tuple[Utterance, ...]
    """Train-split utterances of every source."""
    validation: tuple[Utterance, ...]
    """Validation-split utterances (real speech only, by the manifest rules)."""
    sources: tuple[dict[str, Any], ...]
    """Where each source came from, for the run log."""


Downloader = Callable[..., tuple[LocalDataset, str]]


def _manifest_sha256(dataset: LocalDataset) -> str:
    return hashlib.sha256((dataset.root / "manifest.jsonl").read_bytes()).hexdigest()


def load_training_data(
    config: TrainConfig, *, download: Downloader = download_release
) -> TrainingData:
    """Load every source of a config; keep the train and validation splits.

    Test-split utterances are never loaded for training. Raises
    :class:`TrainingError` if there is nothing to train on or if two sources
    share an utterance ID.
    """
    pool: list[Utterance] = []
    validation: list[Utterance] = []
    sources: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source in config.sources:
        if source.path is not None:
            dataset = load_local(Path(source.path))
            info: dict[str, Any] = {"path": source.path}
        else:
            dataset, commit = download(source.repo_id, revision=source.revision)
            info = {"repo": source.repo_id, "revision": source.revision, "commit": commit}
        counts = {split.value: 0 for split in (Split.TRAIN, Split.VALIDATION)}
        for utterance in dataset.utterances:
            if utterance.split is Split.TEST:
                continue
            if utterance.id in seen:
                raise TrainingError(f"utterance ID {utterance.id!r} appears in two datasets")
            seen.add(utterance.id)
            located = replace(utterance, audio=dataset.audio_path(utterance).as_posix())
            (pool if utterance.split is Split.TRAIN else validation).append(located)
            counts[utterance.split.value] += 1
        sources.append({**info, "manifest_sha256": _manifest_sha256(dataset), **counts})
    if not pool:
        raise TrainingError("the datasets have no train-split utterances")
    limit = config.optimization.max_validation_utterances
    return TrainingData(tuple(pool), tuple(validation[:limit]), tuple(sources))


def _toml_string(value: str) -> str:
    return json.dumps(value)  # A JSON string is a valid TOML basic string.


def write_evaluate_config(path: Path, config: TrainConfig, adapter: Path) -> None:
    """Write a run config that scores ``adapter`` with ``thai-codeswitch-asr evaluate``."""
    model = config.model
    dtype = model.dtype
    lines = [
        "# Written by thai-codeswitch-asr train"
        + (f" from {config.path.as_posix()}" if config.path is not None else "")
        + ".",
        "# Score the adapter with:",
        f"#   thai-codeswitch-asr evaluate {path.as_posix()} --dataset DIR",
        f"name = {_toml_string(config.name)}",
        f"batch_size = {config.optimization.batch_size}",
        f"seed = {config.seed}",
        "",
        "[backend]",
        'type = "whisper"',
        f"model = {_toml_string(model.base)}",
        f"revision = {_toml_string(model.revision)}",
        f"language = {_toml_string(model.language)}",
        f"device = {_toml_string(model.device)}",
        f"dtype = {_toml_string(dtype)}",
        f"adapter = {_toml_string(adapter.as_posix())}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


@dataclass(frozen=True)
class TrainingResult:
    """What :func:`run_training` produced."""

    directory: Path
    adapter: Path
    evaluate_config: Path
    summary: Mapping[str, Any]


Progress = Callable[[int, int, float], None]
"""Called after each step with the step, the number of steps and the training loss."""
AudioReader = Callable[[Path], AudioClip]


def _batches(utterances: Sequence[Utterance], size: int, read: AudioReader) -> list[Batch]:
    return [
        (
            [read(Path(utterance.audio)) for utterance in utterances[start : start + size]],
            [utterance.text for utterance in utterances[start : start + size]],
        )
        for start in range(0, len(utterances), size)
    ]


def run_training(
    config: TrainConfig,
    engine: TrainingEngine,
    data: TrainingData,
    output_dir: Path,
    *,
    read: AudioReader = read_audio,
    progress: Progress | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> TrainingResult:
    """Train for ``max_steps`` steps and record everything in ``output_dir``.

    The run folder gets ``run.json`` and ``metrics.jsonl`` (ADR 0010),
    checkpoints every ``save_every`` steps, the final adapter in
    ``adapter/`` and ``evaluate.toml`` to score it. Raises
    :class:`TrainingError` if the training loss stops being finite.
    """
    settings = config.optimization
    mix = TrainingMix(data.pool, config.mix, seed=config.seed)
    validation: list[Batch] | None = None
    extra = {
        "command": "train",
        "config": {
            "path": None if config.path is None else config.path.as_posix(),
            "sha256": config.sha256,
        },
        "git": git_state(),
        "engine": engine.describe(),
        "data": {
            "sources": list(data.sources),
            "train_utterances": len(data.pool),
            "validation_utterances": len(data.validation),
            "mix": mix.describe(),
        },
    }
    with RunLog(
        output_dir, name=config.name, params=config.to_dict(), extra=extra, clock=clock
    ) as log:
        best: tuple[int, float] | None = None
        loss = math.nan
        for step in range(1, settings.max_steps + 1):
            batches = [
                _batches(mix.draw(settings.batch_size), settings.batch_size, read)[0]
                for _ in range(settings.gradient_accumulation)
            ]
            result = engine.train_step(batches)
            loss = result.loss
            if not math.isfinite(loss):
                raise TrainingError(f"the training loss is {loss} at step {step}")
            log.log(
                step,
                train_loss=loss,
                learning_rate=result.learning_rate,
                grad_norm=result.grad_norm,
            )
            last = step == settings.max_steps
            due = settings.eval_every > 0 and step % settings.eval_every == 0
            if data.validation and (last or due):
                if validation is None:
                    validation = _batches(data.validation, settings.batch_size, read)
                validation_loss = engine.validation_loss(validation)
                log.log(step, validation_loss=validation_loss)
                if best is None or validation_loss < best[1]:
                    best = (step, validation_loss)
            if settings.save_every > 0 and step % settings.save_every == 0 and not last:
                checkpoint = output_dir / "checkpoints" / f"step-{step:06d}"
                engine.save(checkpoint)
                log.artifact(f"checkpoint_{step}", checkpoint)
            if progress is not None:
                progress(step, settings.max_steps, loss)
        adapter = output_dir / ADAPTER_FOLDER
        engine.save(adapter)
        log.artifact("adapter", adapter)
        evaluate_config = output_dir / EVALUATE_CONFIG
        write_evaluate_config(evaluate_config, config, adapter)
        log.artifact("evaluate_config", evaluate_config)
        summary = {
            "steps": settings.max_steps,
            "final_train_loss": loss,
            "best_validation_loss": None if best is None else best[1],
            "best_validation_step": None if best is None else best[0],
        }
        log.finish(**summary)
    return TrainingResult(output_dir, adapter, evaluate_config, summary)
