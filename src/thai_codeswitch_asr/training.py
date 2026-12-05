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
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from thai_codeswitch_asr.config import ConfigError, Options, check_name
from thai_codeswitch_asr.loader import require_pinned_revision
from thai_codeswitch_asr.metrics import DensityBucket
from thai_codeswitch_asr.mixing import MixError, MixSettings

__all__ = [
    "DataSource",
    "LoraSettings",
    "ModelSettings",
    "OptimizationSettings",
    "TrainConfig",
    "load_train_config",
    "parse_train_config",
]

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
