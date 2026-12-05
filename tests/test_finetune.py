"""Unit tests for the Whisper LoRA engine, with fake torch, transformers and peft.

The real libraries are exercised by the opt-in smoke test (``pytest -m train``),
which trains a tiny Whisper model for a few steps.
"""

import contextlib
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr.backends import AudioClip
from thai_codeswitch_asr.finetune import IGNORE_INDEX, WhisperLoraEngine
from thai_codeswitch_asr.training import TrainConfig, parse_train_config

START = 50258


class FakeTensor:
    """Just enough of a 2-D integer tensor for label preparation."""

    def __init__(self, rows: list[list[Any]]) -> None:
        self.rows = rows
        self.device: str | None = None

    def __eq__(self, other: object) -> "FakeTensor":  # type: ignore[override]
        return FakeTensor([[value == other for value in row] for row in self.rows])

    def masked_fill(self, mask: "FakeTensor", value: int) -> "FakeTensor":
        return FakeTensor(
            [
                [value if hidden else item for item, hidden in zip(row, row_mask, strict=True)]
                for row, row_mask in zip(self.rows, mask.rows, strict=True)
            ]
        )

    def __getitem__(self, index: tuple[slice, Any]) -> "FakeTensor":
        _, columns = index
        if isinstance(columns, int):
            return FakeTensor([[row[columns]] for row in self.rows])
        return FakeTensor([row[columns] for row in self.rows])

    def all(self) -> bool:
        return all(all(row) for row in self.rows)

    def to(self, device: str, dtype: Any = None) -> "FakeTensor":
        self.device, self.dtype = device, dtype
        return self


class FakeLoss:
    def __init__(self, state: types.SimpleNamespace, value: float) -> None:
        self.state, self.value = state, value

    def __truediv__(self, divisor: int) -> "FakeLoss":
        return FakeLoss(self.state, self.value / divisor)

    def backward(self) -> None:
        self.state.backward.append(self.value)

    def detach(self) -> "FakeLoss":
        return self

    def __float__(self) -> float:
        return self.value


class FakeParameter:
    def __init__(self, size: int, trainable: bool) -> None:
        self.size, self.requires_grad = size, trainable

    def numel(self) -> int:
        return self.size


class FakePeftModel:
    def __init__(self, state: types.SimpleNamespace) -> None:
        self.state = state

    def to(self, device: str) -> "FakePeftModel":
        self.state.device = device
        return self

    def parameters(self) -> list[FakeParameter]:
        return [FakeParameter(1000, False), FakeParameter(24, True), FakeParameter(8, True)]

    def train(self) -> None:
        self.state.modes.append("train")

    def eval(self) -> None:
        self.state.modes.append("eval")

    def __call__(self, *, input_features: Any, labels: FakeTensor) -> types.SimpleNamespace:
        assert self.state.modes, "train() or eval() must be called first"
        self.state.forward.append((input_features, labels))
        if self.state.modes[-1] == "eval":
            assert self.state.inference, "validation must run under inference_mode()"
        return types.SimpleNamespace(loss=FakeLoss(self.state, 2.0 * len(labels.rows)))

    def save_pretrained(self, directory: str) -> None:
        self.state.saved.append(("adapter", directory))


class FakeScheduler:
    def __init__(self, optimizer: Any, schedule: Any) -> None:
        self.schedule, self.steps = schedule, 0
        optimizer.state.scheduler = self

    def get_last_lr(self) -> list[float]:
        return [1e-3 * self.schedule(self.steps)]

    def step(self) -> None:
        self.steps += 1


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    state = types.SimpleNamespace(
        loads=[],
        seeds=[],
        prefix=None,
        lora=None,
        device=None,
        modes=[],
        forward=[],
        backward=[],
        optimizer=None,
        events=[],
        saved=[],
        inference=False,
        cuda=False,
        mps=False,
        features=[],
    )

    @contextlib.contextmanager
    def inference_mode() -> Iterator[None]:
        state.inference = True
        try:
            yield
        finally:
            state.inference = False

    class Optimizer:
        def __init__(self, parameters: list[FakeParameter], **kwargs: Any) -> None:
            state.optimizer = (len(parameters), kwargs)
            self.state = state

        def step(self) -> None:
            state.events.append("step")

        def zero_grad(self) -> None:
            state.events.append("zero_grad")

    def clip_grad_norm_(parameters: list[FakeParameter], max_norm: float) -> float:
        state.events.append(("clip", len(parameters), max_norm))
        return 0.75

    torch = types.ModuleType("torch")
    torch.__version__ = "2.15.0+cpu"  # type: ignore[attr-defined]
    torch.float32, torch.bfloat16 = "f32", "bf16"  # type: ignore[attr-defined]
    torch.cuda = types.SimpleNamespace(is_available=lambda: state.cuda)  # type: ignore[attr-defined]
    torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
        mps=types.SimpleNamespace(is_available=lambda: state.mps)
    )
    torch.inference_mode = inference_mode  # type: ignore[attr-defined]
    torch.optim = types.SimpleNamespace(  # type: ignore[attr-defined]
        AdamW=Optimizer, lr_scheduler=types.SimpleNamespace(LambdaLR=FakeScheduler)
    )
    torch.nn = types.SimpleNamespace(  # type: ignore[attr-defined]
        utils=types.SimpleNamespace(clip_grad_norm_=clip_grad_norm_)
    )

    class Tokenizer:
        def set_prefix_tokens(self, **kwargs: Any) -> None:
            state.prefix = kwargs

        def __call__(self, texts: list[str], **kwargs: Any) -> types.SimpleNamespace:
            assert kwargs == {"padding": True, "return_tensors": "pt"}
            longest = max(len(text.split()) for text in texts)
            ids, mask = [], []
            for text in texts:
                words = len(text.split())
                ids.append([START, 1, *range(10, 10 + words), 2] + [2] * (longest - words))
                mask.append([1] * (words + 3) + [0] * (longest - words))
            return types.SimpleNamespace(input_ids=FakeTensor(ids), attention_mask=FakeTensor(mask))

    class Processor:
        tokenizer = Tokenizer()

        def feature_extractor(self, audio: list[Any], **kwargs: Any) -> types.SimpleNamespace:
            state.features.append((audio, kwargs))
            return types.SimpleNamespace(input_features=FakeTensor([[len(a)] for a in audio]))

        def save_pretrained(self, directory: str) -> None:
            state.saved.append(("processor", directory))

    def load_processor(model: str, **kwargs: Any) -> Processor:
        state.loads.append(("processor", model, kwargs))
        return Processor()

    def load_model(model: str, **kwargs: Any) -> types.SimpleNamespace:
        state.loads.append(("model", model, kwargs))
        return types.SimpleNamespace(config=types.SimpleNamespace(decoder_start_token_id=START))

    transformers = types.ModuleType("transformers")
    transformers.__version__ = "5.26.0"  # type: ignore[attr-defined]
    transformers.set_seed = state.seeds.append  # type: ignore[attr-defined]
    transformers.AutoProcessor = types.SimpleNamespace(from_pretrained=load_processor)  # type: ignore[attr-defined]
    transformers.AutoModelForSpeechSeq2Seq = types.SimpleNamespace(from_pretrained=load_model)  # type: ignore[attr-defined]

    def lora_config(**kwargs: Any) -> dict[str, Any]:
        state.lora = kwargs
        return kwargs

    peft = types.ModuleType("peft")
    peft.__version__ = "0.22.0"  # type: ignore[attr-defined]
    peft.LoraConfig = lora_config  # type: ignore[attr-defined]
    peft.get_peft_model = lambda model, config: FakePeftModel(state)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "peft", peft)
    return state


def config(**sections: dict[str, Any]) -> TrainConfig:
    table: dict[str, Any] = {
        "name": "lora-tiny",
        "seed": 3,
        "model": {"base": "openai/whisper-tiny", "revision": "v1"},
        "lora": {"r": 4, "alpha": 8, "dropout": 0.1, "target_modules": ["q_proj"]},
        "data": {"datasets": ["d"]},
        "training": {
            "max_steps": 4,
            "warmup_steps": 1,
            "learning_rate": 1e-3,
            "max_grad_norm": 0.5,
        },
    }
    for name, values in sections.items():
        table[name].update(values)
    return parse_train_config(table)


def batch(*texts: str) -> tuple[list[AudioClip], list[str]]:
    return [AudioClip([0.0] * (100 * (index + 1)), 16_000) for index in range(len(texts))], list(
        texts
    )


class TestLoading:
    def test_loads_the_base_and_wraps_it_with_lora(self, fake: types.SimpleNamespace) -> None:
        WhisperLoraEngine(config())
        assert fake.loads == [
            ("processor", "openai/whisper-tiny", {"revision": "v1"}),
            ("model", "openai/whisper-tiny", {"revision": "v1", "dtype": "f32"}),
        ]
        assert fake.seeds == [3]
        assert fake.prefix == {"language": "th", "task": "transcribe"}
        assert fake.lora == {
            "r": 4,
            "lora_alpha": 8,
            "lora_dropout": 0.1,
            "target_modules": ["q_proj"],
            "bias": "none",
        }
        assert fake.device == "cpu"
        assert fake.optimizer == (2, {"lr": 1e-3, "weight_decay": 0.0})

    def test_describes_the_model(self, fake: types.SimpleNamespace) -> None:
        description = WhisperLoraEngine(config(model={"dtype": "bfloat16"})).describe()
        assert description == {
            "type": "whisper-lora",
            "base_model": "openai/whisper-tiny",
            "revision": "v1",
            "language": "th",
            "device": "cpu",
            "dtype": "bfloat16",
            "trainable_parameters": 32,
            "total_parameters": 1032,
            "packages": {"torch": "2.15.0+cpu", "transformers": "5.26.0", "peft": "0.22.0"},
        }

    @pytest.mark.parametrize(
        ("cuda", "mps", "device"),
        [(True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
    )
    def test_auto_device(
        self, fake: types.SimpleNamespace, cuda: bool, mps: bool, device: str
    ) -> None:
        fake.cuda, fake.mps = cuda, mps
        assert WhisperLoraEngine(config(model={"device": "auto"})).describe()["device"] == device

    @pytest.mark.parametrize("missing", ["torch", "transformers", "peft"])
    def test_explains_how_to_install_the_extra(
        self, fake: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch, missing: str
    ) -> None:
        monkeypatch.setitem(sys.modules, missing, None)
        with pytest.raises(ImportError, match="needs the 'train' extra"):
            WhisperLoraEngine(config())


class TestTrainStep:
    def test_prepares_features_and_masked_labels(self, fake: types.SimpleNamespace) -> None:
        engine = WhisperLoraEngine(config())
        engine.train_step([batch("ไป deploy", "ok")])
        ((features, labels),) = fake.forward
        assert features.rows == [[100], [200]]
        assert (features.device, features.dtype) == ("cpu", "f32")
        # The start token is dropped and padding is ignored by the loss.
        assert labels.rows == [[1, 10, 11, 2], [1, 10, 2, IGNORE_INDEX]]
        assert labels.device == "cpu"
        assert fake.features[0][1] == {"sampling_rate": 16_000, "return_tensors": "pt"}

    def test_accumulates_then_steps_once(self, fake: types.SimpleNamespace) -> None:
        engine = WhisperLoraEngine(config())
        result = engine.train_step([batch("a", "b"), batch("c")])
        assert fake.modes == ["train"]
        assert fake.backward == [2.0, 1.0]  # losses 4.0 and 2.0, divided by two batches
        assert fake.events == [("clip", 2, 0.5), "step", "zero_grad"]
        assert result.loss == 3.0
        assert result.grad_norm == 0.75
        assert result.learning_rate == 0.0  # the first step of a warmup

    def test_learning_rate_follows_the_schedule(self, fake: types.SimpleNamespace) -> None:
        engine = WhisperLoraEngine(config())
        rates = [engine.train_step([batch("a")]).learning_rate for _ in range(4)]
        assert rates == pytest.approx([0.0, 1e-3, 2e-3 / 3, 1e-3 / 3])

    def test_labels_without_a_start_token_are_kept(self, fake: types.SimpleNamespace) -> None:
        engine = WhisperLoraEngine(config())
        engine._start_token = 99
        engine.train_step([batch("a")])
        assert fake.forward[0][1].rows == [[START, 1, 10, 2]]

    def test_rejects_other_sampling_rates(self, fake: types.SimpleNamespace) -> None:
        engine = WhisperLoraEngine(config())
        with pytest.raises(ValueError, match="expected 16000 Hz audio, got 8000 Hz"):
            engine.train_step([([AudioClip([0.0], 8_000)], ["a"])])


class TestValidationAndSaving:
    def test_validation_loss_is_averaged_per_utterance(self, fake: types.SimpleNamespace) -> None:
        engine = WhisperLoraEngine(config())
        loss = engine.validation_loss([batch("a", "b"), batch("c")])
        # Batch losses 4.0 (2 utterances) and 2.0 (1 utterance).
        assert loss == pytest.approx((4.0 * 2 + 2.0 * 1) / 3)
        assert fake.modes == ["eval"]
        assert fake.backward == []
        assert not fake.inference

    def test_no_validation_batches(self, fake: types.SimpleNamespace) -> None:
        assert str(WhisperLoraEngine(config()).validation_loss([])) == "nan"

    def test_saves_adapter_and_processor(self, fake: types.SimpleNamespace, tmp_path: Path) -> None:
        folder = tmp_path / "run" / "adapter"
        WhisperLoraEngine(config()).save(folder)
        assert folder.is_dir()
        assert fake.saved == [("adapter", str(folder)), ("processor", str(folder))]
