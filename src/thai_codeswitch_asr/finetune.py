"""LoRA fine-tuning of Whisper with PEFT and Transformers.

Needs the optional ``train`` extra::

    uv sync --extra train      # or: pip install "thai-codeswitch-asr[train]"

:class:`WhisperLoraEngine` implements the
:class:`~thai_codeswitch_asr.training.TrainingEngine` interface: it loads the
base model at its pinned revision, wraps it with a LoRA adapter, and runs
optimizer steps with AdamW, gradient clipping and a linear learning-rate
schedule with warmup. Only the adapter is trained and saved, so a run's
output is a few megabytes. ADR 0011 explains the choices.

Training transcripts start with the same prefix tokens that decoding forces
(start of transcript, language, transcribe, no timestamps), and padding is
masked out of the loss.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from thai_codeswitch_asr.loader import SAMPLING_RATE
from thai_codeswitch_asr.training import Batch, StepResult, TrainConfig, linear_schedule

__all__ = ["IGNORE_INDEX", "WhisperLoraEngine"]

IGNORE_INDEX = -100
"""Label value that the loss ignores, used for padding."""


def _import_libraries() -> tuple[Any, Any, Any]:
    try:
        import peft
        import torch
        import transformers
    except ImportError as error:
        raise ImportError(
            "fine-tuning needs the 'train' extra: "
            "uv sync --extra train, or pip install 'thai-codeswitch-asr[train]'"
        ) from error
    return torch, transformers, peft


def _pick_device(device: str, torch: Any) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class WhisperLoraEngine:
    """A Whisper model with a trainable LoRA adapter, and its optimizer."""

    def __init__(self, config: TrainConfig) -> None:
        torch, transformers, peft = _import_libraries()
        self._torch = torch
        model_settings, lora, settings = config.model, config.lora, config.optimization
        transformers.set_seed(config.seed)
        self._device = _pick_device(model_settings.device, torch)
        self._dtype = getattr(torch, model_settings.dtype)
        self._processor = transformers.AutoProcessor.from_pretrained(
            model_settings.base, revision=model_settings.revision
        )
        self._processor.tokenizer.set_prefix_tokens(
            language=model_settings.language, task="transcribe"
        )
        base = transformers.AutoModelForSpeechSeq2Seq.from_pretrained(
            model_settings.base, revision=model_settings.revision, dtype=self._dtype
        )
        self._start_token = base.config.decoder_start_token_id
        adapter = peft.LoraConfig(
            r=lora.r,
            lora_alpha=lora.alpha,
            lora_dropout=lora.dropout,
            target_modules=list(lora.target_modules),
            bias="none",
        )
        self._model = peft.get_peft_model(base, adapter).to(self._device)
        self._parameters = [p for p in self._model.parameters() if p.requires_grad]
        self._optimizer = torch.optim.AdamW(
            self._parameters, lr=settings.learning_rate, weight_decay=settings.weight_decay
        )
        warmup, total = settings.warmup_steps, settings.max_steps
        self._scheduler = torch.optim.lr_scheduler.LambdaLR(
            self._optimizer, lambda step: linear_schedule(step, warmup, total)
        )
        self._max_grad_norm = settings.max_grad_norm
        self._description = {
            "type": "whisper-lora",
            "base_model": model_settings.base,
            "revision": model_settings.revision,
            "language": model_settings.language,
            "device": self._device,
            "dtype": model_settings.dtype,
            "trainable_parameters": sum(p.numel() for p in self._parameters),
            "total_parameters": sum(p.numel() for p in self._model.parameters()),
            "packages": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "peft": peft.__version__,
            },
        }

    def describe(self) -> dict[str, Any]:
        """Return the base model, the parameter counts, the device and versions."""
        return dict(self._description)

    def _inputs(self, batch: Batch) -> dict[str, Any]:
        clips, texts = batch
        for clip in clips:
            if clip.sampling_rate != SAMPLING_RATE:
                raise ValueError(f"expected {SAMPLING_RATE} Hz audio, got {clip.sampling_rate} Hz")
        features = self._processor.feature_extractor(
            [clip.samples for clip in clips], sampling_rate=SAMPLING_RATE, return_tensors="pt"
        ).input_features
        tokens = self._processor.tokenizer(texts, padding=True, return_tensors="pt")
        labels = tokens.input_ids.masked_fill(tokens.attention_mask == 0, IGNORE_INDEX)
        # The model adds the start-of-transcript token itself when it shifts the labels.
        if bool((labels[:, 0] == self._start_token).all()):
            labels = labels[:, 1:]
        return {
            "input_features": features.to(device=self._device, dtype=self._dtype),
            "labels": labels.to(device=self._device),
        }

    def train_step(self, batches: Sequence[Batch]) -> StepResult:
        """Accumulate gradients over ``batches``, then take one optimizer step."""
        self._model.train()
        total = 0.0
        for batch in batches:
            loss = self._model(**self._inputs(batch)).loss / len(batches)
            loss.backward()
            total += float(loss.detach())
        norm = self._torch.nn.utils.clip_grad_norm_(self._parameters, self._max_grad_norm)
        learning_rate = float(self._scheduler.get_last_lr()[0])
        self._optimizer.step()
        self._scheduler.step()
        self._optimizer.zero_grad()
        return StepResult(loss=total, learning_rate=learning_rate, grad_norm=float(norm))

    def validation_loss(self, batches: Sequence[Batch]) -> float:
        """Return the loss averaged over every utterance in ``batches``."""
        self._model.eval()
        weighted, count = 0.0, 0
        with self._torch.inference_mode():
            for batch in batches:
                size = len(batch[1])
                weighted += float(self._model(**self._inputs(batch)).loss) * size
                count += size
        return weighted / count if count else float("nan")

    def save(self, directory: Path) -> None:
        """Save the adapter and the processor, so the folder loads on its own."""
        directory.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(str(directory))
        self._processor.save_pretrained(str(directory))
