"""Whisper models, run with Hugging Face Transformers.

Needs the optional ``asr`` extra::

    uv sync --extra asr        # or: pip install "thai-codeswitch-asr[asr]"

Any Whisper checkpoint on the Hugging Face Hub works, including Thai
fine-tunes, at an exact revision. The ``[backend]`` table of a run config
takes these options:

========================  ===========  ==========================================
Option                    Default      Meaning
========================  ===========  ==========================================
``model``                 (required)   Hub model ID, e.g. ``openai/whisper-small``
``revision``              (required)   Commit hash or tag of the model repository
``language``              ``"th"``     Language token to force, or ``"auto"``
``num_beams``             ``1``        Beam width; 1 is greedy decoding
``max_new_tokens``        model limit  Most tokens to generate per clip
``device``                ``"cpu"``    ``cpu``, ``cuda``, ``cuda:N``, ``mps`` or ``auto``
``dtype``                 ``float32``  ``float32``, ``float16`` or ``bfloat16``
``adapter``               none         Folder of a LoRA adapter trained on ``model``
``prompt``                none         Text Whisper reads as the preceding transcript
========================  ===========  ==========================================

An adapter is merged into the model after loading, so decoding is as fast
as without it. Loading one needs the ``train`` extra (PEFT).

A prompt conditions every clip on the same text, as if it had just been
said, without adding it to the transcript. A prompt that writes English
terms in Latin script inside Thai sentences shows the model that style.

Decoding never samples, so results do not depend on the seed. Clips up to
30 seconds are decoded in batches. Longer clips are decoded one at a time
with Whisper's long-form algorithm, which needs timestamp tokens: decoding
them in a batch with short clips would change how the short clips are
decoded, and a transcript must not depend on its neighbours.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_codeswitch_asr.backends import AudioClip
from thai_codeswitch_asr.config import ConfigError, Options
from thai_codeswitch_asr.loader import SAMPLING_RATE, require_pinned_revision

__all__ = ["DTYPES", "MAX_SHORT_FORM_SECONDS", "WhisperBackend", "WhisperOptions"]

DTYPES = ("float32", "float16", "bfloat16")
"""Model precisions. CPUs should use ``float32``."""
MAX_SHORT_FORM_SECONDS = 30
"""Longest clip, in seconds, that Whisper decodes in one window."""

_DEVICE = re.compile(r"auto|cpu|mps|cuda(?::\d+)?")
_COMMIT_HASH = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True, slots=True)
class WhisperOptions:
    """The options of a Whisper backend, validated."""

    model: str
    revision: str
    language: str | None = "th"
    """Language to force, or ``None`` to let the model detect it."""
    num_beams: int = 1
    max_new_tokens: int | None = None
    """``None`` keeps the limit in the model's generation config."""
    device: str = "cpu"
    dtype: str = "float32"
    adapter: str | None = None
    """Folder of a LoRA adapter to merge into the model, relative to the working folder."""
    prompt: str | None = None
    """Text to condition every clip on, as the preceding transcript."""

    @classmethod
    def from_mapping(cls, table: Mapping[str, Any]) -> WhisperOptions:
        """Validate a ``[backend]`` config table.

        >>> WhisperOptions.from_mapping({"type": "whisper", "model": "openai/whisper-tiny",
        ...     "revision": "v1", "language": "auto"}).language is None
        True
        """
        options = Options(table, "[backend]")
        options.string("type")
        model = options.string("model")
        try:
            revision = require_pinned_revision(options.string("revision"))
        except ValueError as error:
            raise ConfigError(f"[backend]: {error}") from error
        language = options.string("language", default="th")
        num_beams = options.integer("num_beams", default=1, minimum=1)
        max_new_tokens = options.optional_integer("max_new_tokens", minimum=1)
        device = options.string("device", default="cpu")
        if not _DEVICE.fullmatch(device):
            raise ConfigError("[backend]: 'device' must be cpu, cuda, cuda:N, mps or auto")
        dtype = options.choice("dtype", DTYPES, default="float32")
        adapter = options.optional_string("adapter")
        prompt = options.optional_string("prompt")
        options.finish()
        return cls(
            model=model,
            revision=revision,
            language=None if language == "auto" else language,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            device=device,
            dtype=dtype,
            adapter=adapter,
            prompt=prompt,
        )


def _adapter_info(folder: Path, model: str) -> dict[str, Any]:
    """Check that ``folder`` holds a LoRA adapter for ``model``; describe it."""
    settings_file = folder / "adapter_config.json"
    if not settings_file.is_file():
        raise ConfigError(f"[backend]: 'adapter' {folder.as_posix()} has no adapter_config.json")
    settings = json.loads(settings_file.read_text(encoding="utf-8"))
    base = settings.get("base_model_name_or_path")
    if base != model:
        raise ConfigError(f"[backend]: the adapter was trained on {base!r}, not on {model!r}")
    weights = sorted(folder.glob("adapter_model.*"))
    if not weights:
        raise ConfigError(f"[backend]: 'adapter' {folder.as_posix()} has no adapter_model file")
    digest = hashlib.sha256()
    for path in weights:
        digest.update(path.read_bytes())
    return {
        "path": folder.as_posix(),
        "sha256": digest.hexdigest(),
        "r": settings.get("r"),
        "lora_alpha": settings.get("lora_alpha"),
        "target_modules": sorted(settings.get("target_modules") or []),
    }


def _import_peft() -> Any:
    try:
        import peft
    except ImportError as error:
        raise ImportError(
            "loading a LoRA adapter needs the 'train' extra: "
            "uv sync --extra train, or pip install 'thai-codeswitch-asr[train]'"
        ) from error
    return peft


def _import_libraries() -> tuple[Any, Any]:
    try:
        import torch
        import transformers
    except ImportError as error:
        raise ImportError(
            "the whisper backend needs the 'asr' extra: "
            "uv sync --extra asr, or pip install 'thai-codeswitch-asr[asr]'"
        ) from error
    return torch, transformers


def _pick_device(device: str, torch: Any) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_revision(model: str, revision: str) -> str | None:
    """Return the commit hash that ``revision`` points to, if it can be found."""
    if _COMMIT_HASH.fullmatch(revision):
        return revision
    try:
        import huggingface_hub

        commit: str = huggingface_hub.model_info(model, revision=revision).sha
    except Exception:  # Offline or unknown: the results then record no commit.
        return None
    return commit


class WhisperBackend:
    """A Whisper model that transcribes 16 kHz clips.

    Loading downloads the model from the Hub on first use; the Hugging Face
    cache keeps it for later runs.
    """

    def __init__(self, options: WhisperOptions, *, seed: int = 0) -> None:
        torch, transformers = _import_libraries()
        adapter = None if options.adapter is None else Path(options.adapter)
        self._adapter = None if adapter is None else _adapter_info(adapter, options.model)
        peft = None if adapter is None else _import_peft()
        self.options = options
        self.seed = seed
        self._torch = torch
        transformers.set_seed(seed)
        self._device = _pick_device(options.device, torch)
        self._dtype = getattr(torch, options.dtype)
        self._processor = transformers.AutoProcessor.from_pretrained(
            options.model, revision=options.revision
        )
        model = transformers.AutoModelForSpeechSeq2Seq.from_pretrained(
            options.model, revision=options.revision, dtype=self._dtype
        )
        if peft is not None:
            model = peft.PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
        self._model = model.to(self._device).eval()
        self._resolved_revision = _resolve_revision(options.model, options.revision)
        self._packages = {"torch": torch.__version__, "transformers": transformers.__version__}
        self._threads: int = torch.get_num_threads()
        self._prompt_ids = (
            None
            if options.prompt is None
            else self._processor.get_prompt_ids(options.prompt, return_tensors="pt").to(
                self._device
            )
        )

    @classmethod
    def from_options(cls, table: Mapping[str, Any], *, seed: int = 0) -> WhisperBackend:
        """Validate a ``[backend]`` config table and load the model."""
        return cls(WhisperOptions.from_mapping(table), seed=seed)

    def describe(self) -> dict[str, Any]:
        """Return the model, its revisions, the decoding options and versions."""
        options = self.options
        return {
            "type": "whisper",
            "model": options.model,
            "revision": options.revision,
            "resolved_revision": self._resolved_revision,
            "adapter": self._adapter,
            "decoding": {
                "language": options.language,
                "task": "transcribe",
                "num_beams": options.num_beams,
                "do_sample": False,
                "max_new_tokens": options.max_new_tokens,
                "max_short_form_seconds": MAX_SHORT_FORM_SECONDS,
                "prompt": options.prompt,
            },
            "device": self._device,
            "dtype": options.dtype,
            "cpu_threads": self._threads,
            "seed": self.seed,
            "packages": dict(self._packages),
        }

    def transcribe(self, clips: Sequence[AudioClip]) -> list[str]:
        """Transcribe 16 kHz clips; return one stripped transcript per clip."""
        for clip in clips:
            if clip.sampling_rate != SAMPLING_RATE:
                raise ValueError(f"expected {SAMPLING_RATE} Hz audio, got {clip.sampling_rate} Hz")
        limit = MAX_SHORT_FORM_SECONDS * SAMPLING_RATE
        texts = [""] * len(clips)
        short = [index for index, clip in enumerate(clips) if len(clip.samples) <= limit]
        if short:
            outputs = self._generate([clips[index] for index in short], long_form=False)
            for index, text in zip(short, outputs, strict=True):
                texts[index] = text
        for index, clip in enumerate(clips):
            if len(clip.samples) > limit:
                (texts[index],) = self._generate([clip], long_form=True)
        return texts

    def _generate(self, clips: Sequence[AudioClip], *, long_form: bool) -> list[str]:
        audio = [clip.samples for clip in clips]
        padding: dict[str, Any] = {"truncation": False, "padding": "longest"} if long_form else {}
        features = self._processor(
            audio=audio,
            sampling_rate=SAMPLING_RATE,
            return_tensors="pt",
            return_attention_mask=True,
            **padding,
        ).to(device=self._device, dtype=self._dtype)
        options = self.options
        generate: dict[str, Any] = {
            "task": "transcribe",
            "num_beams": options.num_beams,
            "do_sample": False,
        }
        if options.language is not None:
            generate["language"] = options.language
        if options.max_new_tokens is not None:
            generate["max_new_tokens"] = options.max_new_tokens
        if self._prompt_ids is not None:
            generate["prompt_ids"] = self._prompt_ids
        if long_form:
            generate["return_timestamps"] = True
        with self._torch.inference_mode():
            token_ids = self._model.generate(**features, **generate)
        decoded = self._processor.batch_decode(token_ids, skip_special_tokens=True)
        return [text.strip() for text in decoded]
