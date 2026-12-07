"""Unit tests for the Whisper backend, with fake torch and transformers modules.

The real libraries are exercised by the opt-in smoke test
(``pytest -m asr``), which runs a tiny Whisper model.
"""

import contextlib
import hashlib
import json
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr.backends import AudioClip, create_backend
from thai_codeswitch_asr.backends.whisper import WhisperBackend, WhisperOptions
from thai_codeswitch_asr.config import ConfigError

COMMIT = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
LONG = 30 * 16_000 + 1  # one sample more than Whisper's 30-second window


def table(**options: Any) -> dict[str, Any]:
    return {"type": "whisper", "model": "openai/whisper-tiny", "revision": COMMIT, **options}


class FakeFeatures(dict[str, Any]):
    def __init__(self, audio: list[Any]) -> None:
        super().__init__(input_features=audio)
        self.moved_to: dict[str, Any] = {}

    def to(self, **kwargs: Any) -> "FakeFeatures":
        self.moved_to = kwargs
        return self


class FakeProcessor:
    def __init__(self, state: types.SimpleNamespace) -> None:
        self.state = state

    def __call__(self, *, audio: list[Any], **kwargs: Any) -> FakeFeatures:
        self.state.processor_calls.append(kwargs)
        features = FakeFeatures(audio)
        self.state.features.append(features)
        return features

    def batch_decode(self, token_ids: list[str], *, skip_special_tokens: bool) -> list[str]:
        assert skip_special_tokens
        return token_ids

    def get_prompt_ids(self, text: str, *, return_tensors: str) -> "FakePromptIds":
        assert return_tensors == "pt"
        return FakePromptIds(text)


class FakePromptIds:
    def __init__(self, text: str) -> None:
        self.text = text
        self.device: str | None = None

    def to(self, device: str) -> "FakePromptIds":
        self.device = device
        return self

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FakePromptIds) and (self.text, self.device) == (
            other.text,
            other.device,
        )

    __hash__ = None  # type: ignore[assignment]


class FakeModel:
    def __init__(self, state: types.SimpleNamespace) -> None:
        self.state = state

    def to(self, device: str) -> "FakeModel":
        self.state.model_device = device
        return self

    def eval(self) -> "FakeModel":
        self.state.evaluating = True
        return self

    def generate(self, *, input_features: list[Any], **kwargs: Any) -> list[str]:
        assert self.state.inference_mode, "generate must run under torch.inference_mode()"
        self.state.generate_calls.append(kwargs)
        return [f"  {len(samples)} samples \n" for samples in input_features]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    state = types.SimpleNamespace(
        processor_calls=[],
        features=[],
        generate_calls=[],
        loads=[],
        seeds=[],
        model_info_calls=[],
        cuda=False,
        mps=False,
        inference_mode=False,
        model_device=None,
        evaluating=False,
    )

    @contextlib.contextmanager
    def inference_mode() -> Iterator[None]:
        state.inference_mode = True
        try:
            yield
        finally:
            state.inference_mode = False

    torch = types.ModuleType("torch")
    torch.__version__ = "2.15.0+cpu"  # type: ignore[attr-defined]
    torch.float32, torch.float16, torch.bfloat16 = "f32", "f16", "bf16"  # type: ignore[attr-defined]
    torch.cuda = types.SimpleNamespace(is_available=lambda: state.cuda)  # type: ignore[attr-defined]
    torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
        mps=types.SimpleNamespace(is_available=lambda: state.mps)
    )
    torch.inference_mode = inference_mode  # type: ignore[attr-defined]
    torch.get_num_threads = lambda: 4  # type: ignore[attr-defined]

    def load_processor(model: str, **kwargs: Any) -> FakeProcessor:
        state.loads.append(("processor", model, kwargs))
        return FakeProcessor(state)

    def load_model(model: str, **kwargs: Any) -> FakeModel:
        state.loads.append(("model", model, kwargs))
        return FakeModel(state)

    transformers = types.ModuleType("transformers")
    transformers.__version__ = "5.26.0"  # type: ignore[attr-defined]
    transformers.set_seed = state.seeds.append  # type: ignore[attr-defined]
    transformers.AutoProcessor = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=load_processor
    )
    transformers.AutoModelForSpeechSeq2Seq = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=load_model
    )

    def model_info(model: str, *, revision: str) -> types.SimpleNamespace:
        state.model_info_calls.append((model, revision))
        if revision == "offline":
            raise OSError("no connection")
        return types.SimpleNamespace(sha="f" * 40)

    hub = types.ModuleType("huggingface_hub")
    hub.model_info = model_info  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return state


def clip(samples: int) -> AudioClip:
    return AudioClip(range(samples), sampling_rate=16_000)


class TestWhisperOptions:
    def test_defaults(self) -> None:
        options = WhisperOptions.from_mapping(table())
        assert options == WhisperOptions(model="openai/whisper-tiny", revision=COMMIT)
        assert (options.language, options.num_beams, options.max_new_tokens) == ("th", 1, None)
        assert (options.device, options.dtype) == ("cpu", "float32")

    def test_every_option(self) -> None:
        options = WhisperOptions.from_mapping(
            table(
                language="en",
                num_beams=5,
                max_new_tokens=128,
                device="cuda:1",
                dtype="bfloat16",
            )
        )
        assert options == WhisperOptions(
            model="openai/whisper-tiny",
            revision=COMMIT,
            language="en",
            num_beams=5,
            max_new_tokens=128,
            device="cuda:1",
            dtype="bfloat16",
        )

    def test_prompt_is_optional_but_not_empty(self) -> None:
        assert WhisperOptions.from_mapping(table()).prompt is None
        assert WhisperOptions.from_mapping(table(prompt="deploy ก่อน")).prompt == "deploy ก่อน"
        with pytest.raises(ConfigError, match="'prompt' must be a non-empty string"):
            WhisperOptions.from_mapping(table(prompt="  "))

    def test_auto_language_means_detection(self) -> None:
        assert WhisperOptions.from_mapping(table(language="auto")).language is None

    @pytest.mark.parametrize("device", ["auto", "cpu", "cuda", "cuda:0", "mps"])
    def test_accepts_devices(self, device: str) -> None:
        assert WhisperOptions.from_mapping(table(device=device)).device == device

    @pytest.mark.parametrize("device", ["gpu", "cuda:", "cuda:x", "CPU"])
    def test_rejects_unknown_devices(self, device: str) -> None:
        with pytest.raises(ConfigError, match="'device' must be cpu, cuda, cuda:N, mps or auto"):
            WhisperOptions.from_mapping(table(device=device))

    @pytest.mark.parametrize("revision", ["main", "latest"])
    def test_rejects_moving_revisions(self, revision: str) -> None:
        with pytest.raises(ConfigError, match=r"\[backend\]: revision '\w+' can change over time"):
            WhisperOptions.from_mapping(table(revision=revision))

    @pytest.mark.parametrize("missing", ["model", "revision"])
    def test_model_and_revision_are_required(self, missing: str) -> None:
        options = table()
        del options[missing]
        with pytest.raises(ConfigError, match=f"'{missing}' is required"):
            WhisperOptions.from_mapping(options)

    def test_rejects_unknown_options(self) -> None:
        with pytest.raises(ConfigError, match="unknown option 'temperature'"):
            WhisperOptions.from_mapping(table(temperature=0.2))

    def test_rejects_unknown_dtypes(self) -> None:
        with pytest.raises(ConfigError, match="'dtype' must be one of"):
            WhisperOptions.from_mapping(table(dtype="int8"))

    def test_rejects_zero_beams(self) -> None:
        with pytest.raises(ConfigError, match="'num_beams' must be at least 1"):
            WhisperOptions.from_mapping(table(num_beams=0))


class TestLoading:
    def test_loads_the_exact_revision_on_the_device(self, fake: types.SimpleNamespace) -> None:
        WhisperBackend.from_options(table(dtype="float16", device="cuda"), seed=3)
        assert fake.loads == [
            ("processor", "openai/whisper-tiny", {"revision": COMMIT}),
            ("model", "openai/whisper-tiny", {"revision": COMMIT, "dtype": "f16"}),
        ]
        assert fake.seeds == [3]
        assert fake.model_device == "cuda"
        assert fake.evaluating

    def test_is_registered_as_the_whisper_type(self, fake: types.SimpleNamespace) -> None:
        backend = create_backend(table(), seed=5)
        assert isinstance(backend, WhisperBackend)
        assert backend.describe()["seed"] == 5

    def test_describes_model_decoding_and_versions(self, fake: types.SimpleNamespace) -> None:
        backend = WhisperBackend.from_options(table(max_new_tokens=64))
        assert backend.describe() == {
            "type": "whisper",
            "model": "openai/whisper-tiny",
            "revision": COMMIT,
            "resolved_revision": COMMIT,
            "adapter": None,
            "decoding": {
                "language": "th",
                "task": "transcribe",
                "num_beams": 1,
                "do_sample": False,
                "max_new_tokens": 64,
                "max_short_form_seconds": 30,
                "prompt": None,
            },
            "device": "cpu",
            "dtype": "float32",
            "cpu_threads": 4,
            "seed": 0,
            "packages": {"torch": "2.15.0+cpu", "transformers": "5.26.0"},
        }

    @pytest.mark.parametrize(
        ("cuda", "mps", "device"),
        [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
    )
    def test_auto_device(
        self, fake: types.SimpleNamespace, cuda: bool, mps: bool, device: str
    ) -> None:
        fake.cuda, fake.mps = cuda, mps
        backend = WhisperBackend.from_options(table(device="auto"))
        assert backend.describe()["device"] == device
        assert fake.model_device == device

    def test_a_commit_hash_needs_no_lookup(self, fake: types.SimpleNamespace) -> None:
        WhisperBackend.from_options(table())
        assert fake.model_info_calls == []

    def test_resolves_a_tag_to_its_commit(self, fake: types.SimpleNamespace) -> None:
        backend = WhisperBackend.from_options(table(revision="v1.0"))
        assert fake.model_info_calls == [("openai/whisper-tiny", "v1.0")]
        assert backend.describe()["resolved_revision"] == "f" * 40

    def test_unresolved_tag_is_recorded_as_unknown(self, fake: types.SimpleNamespace) -> None:
        backend = WhisperBackend.from_options(table(revision="offline"))
        assert backend.describe()["resolved_revision"] is None

    def test_missing_hub_library_leaves_the_commit_unknown(
        self, fake: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "huggingface_hub", None)
        backend = WhisperBackend.from_options(table(revision="v1.0"))
        assert backend.describe()["resolved_revision"] is None

    @pytest.mark.parametrize("missing", ["torch", "transformers"])
    def test_explains_how_to_install_the_extra(
        self, fake: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch, missing: str
    ) -> None:
        monkeypatch.setitem(sys.modules, missing, None)
        with pytest.raises(ImportError, match="needs the 'asr' extra"):
            WhisperBackend.from_options(table())

    def test_validates_options_before_loading(self, fake: types.SimpleNamespace) -> None:
        with pytest.raises(ConfigError):
            WhisperBackend.from_options(table(revision="main"))
        assert fake.loads == []


class FakePeftModel:
    def __init__(self, state: types.SimpleNamespace, model: FakeModel, folder: str) -> None:
        state.adapters.append((model, folder))
        self.model = model

    def merge_and_unload(self) -> FakeModel:
        self.model.state.merged = True
        return self.model


@pytest.fixture
def adapter(fake: types.SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "adapter"
    folder.mkdir()
    settings = {
        "base_model_name_or_path": "openai/whisper-tiny",
        "r": 8,
        "lora_alpha": 16,
        "target_modules": ["v_proj", "q_proj"],
    }
    (folder / "adapter_config.json").write_text(json.dumps(settings), encoding="utf-8")
    (folder / "adapter_model.safetensors").write_bytes(b"weights")
    fake.adapters, fake.merged = [], False
    peft = types.ModuleType("peft")
    peft.PeftModel = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda model, path: FakePeftModel(fake, model, path)
    )
    monkeypatch.setitem(sys.modules, "peft", peft)
    return folder


class TestAdapter:
    def test_option_is_optional(self) -> None:
        assert WhisperOptions.from_mapping(table()).adapter is None
        assert WhisperOptions.from_mapping(table(adapter="out/a")).adapter == "out/a"

    def test_merges_the_adapter_into_the_model(
        self, fake: types.SimpleNamespace, adapter: Path
    ) -> None:
        backend = WhisperBackend.from_options(table(adapter=str(adapter)))
        assert [folder for _, folder in fake.adapters] == [str(adapter)]
        assert fake.merged
        assert fake.evaluating
        assert backend.describe()["adapter"] == {
            "path": adapter.as_posix(),
            "sha256": hashlib.sha256(b"weights").hexdigest(),
            "r": 8,
            "lora_alpha": 16,
            "target_modules": ["q_proj", "v_proj"],
        }
        assert backend.transcribe([clip(10)]) == ["10 samples"]

    def test_folder_without_settings(self, fake: types.SimpleNamespace, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match=r"has no adapter_config\.json"):
            WhisperBackend.from_options(table(adapter=str(tmp_path)))
        assert fake.loads == []

    def test_folder_without_weights(self, fake: types.SimpleNamespace, adapter: Path) -> None:
        (adapter / "adapter_model.safetensors").unlink()
        with pytest.raises(ConfigError, match="has no adapter_model file"):
            WhisperBackend.from_options(table(adapter=str(adapter)))

    def test_adapter_for_another_model(self, fake: types.SimpleNamespace, adapter: Path) -> None:
        options = table(adapter=str(adapter), model="openai/whisper-small")
        with pytest.raises(ConfigError, match="trained on 'openai/whisper-tiny', not on"):
            WhisperBackend.from_options(options)

    def test_explains_how_to_install_peft(
        self, fake: types.SimpleNamespace, adapter: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "peft", None)
        with pytest.raises(ImportError, match="needs the 'train' extra"):
            WhisperBackend.from_options(table(adapter=str(adapter)))
        assert fake.loads == []


class TestTranscribe:
    def test_decodes_short_clips_in_one_batch(self, fake: types.SimpleNamespace) -> None:
        backend = WhisperBackend.from_options(table())
        assert backend.transcribe([clip(16_000), clip(8_000)]) == [
            "16000 samples",
            "8000 samples",
        ]
        assert fake.processor_calls == [
            {"sampling_rate": 16_000, "return_tensors": "pt", "return_attention_mask": True}
        ]
        assert fake.features[0].moved_to == {"device": "cpu", "dtype": "f32"}
        assert fake.generate_calls == [
            {"task": "transcribe", "num_beams": 1, "do_sample": False, "language": "th"}
        ]

    def test_decodes_long_clips_one_at_a_time(self, fake: types.SimpleNamespace) -> None:
        backend = WhisperBackend.from_options(table())
        texts = backend.transcribe([clip(LONG), clip(100), clip(LONG + 1), clip(30 * 16_000)])
        assert texts == [
            f"{LONG} samples",
            "100 samples",
            f"{LONG + 1} samples",
            "480000 samples",
        ]
        short, *long = fake.processor_calls
        assert "truncation" not in short
        assert (
            long
            == [
                {
                    "sampling_rate": 16_000,
                    "return_tensors": "pt",
                    "return_attention_mask": True,
                    "truncation": False,
                    "padding": "longest",
                }
            ]
            * 2
        )
        assert [len(features["input_features"]) for features in fake.features] == [2, 1, 1]
        assert [call.get("return_timestamps") for call in fake.generate_calls] == [
            None,
            True,
            True,
        ]

    def test_only_long_clips(self, fake: types.SimpleNamespace) -> None:
        backend = WhisperBackend.from_options(table())
        assert backend.transcribe([clip(LONG)]) == [f"{LONG} samples"]
        assert len(fake.generate_calls) == 1

    def test_no_clips(self, fake: types.SimpleNamespace) -> None:
        assert WhisperBackend.from_options(table()).transcribe([]) == []
        assert fake.generate_calls == []

    def test_language_detection_and_token_limit(self, fake: types.SimpleNamespace) -> None:
        backend = WhisperBackend.from_options(
            table(language="auto", max_new_tokens=32, num_beams=4)
        )
        backend.transcribe([clip(10)])
        assert fake.generate_calls == [
            {"task": "transcribe", "num_beams": 4, "do_sample": False, "max_new_tokens": 32}
        ]

    def test_prompt_conditions_every_batch(self, fake: types.SimpleNamespace) -> None:
        prompt = "วันนี้คุยเรื่อง AI และ startup"
        backend = WhisperBackend.from_options(table(prompt=prompt))
        backend.transcribe([clip(LONG), clip(10)])
        expected = FakePromptIds(prompt).to("cpu")
        assert [call["prompt_ids"] for call in fake.generate_calls] == [expected, expected]
        assert backend.describe()["decoding"]["prompt"] == prompt

    def test_rejects_other_sampling_rates(self, fake: types.SimpleNamespace) -> None:
        backend = WhisperBackend.from_options(table())
        with pytest.raises(ValueError, match="expected 16000 Hz audio, got 8000 Hz"):
            backend.transcribe([clip(10), AudioClip([0.0], sampling_rate=8_000)])
        assert fake.generate_calls == []
