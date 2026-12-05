"""Opt-in smoke test: LoRA fine-tuning of a tiny Whisper model on a CPU.

It trains ``openai/whisper-tiny`` for a few steps on generated tones (no
recording of a person), with real and synthetic utterances mixed, then
scores the adapter through the ``evaluate.toml`` that the run writes. It
checks that the pipeline works end to end with the real libraries, not that
the model improves. It needs the ``train`` extra and downloads the model on
the first run::

    uv sync --extra train
    uv run pytest -m train
"""

import hashlib
import json
import math
import struct
import wave
from pathlib import Path

import pytest

from thai_codeswitch_asr.cli import main

pytestmark = pytest.mark.train

REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
UTTERANCES = [
    ("real-1", "train", "spontaneous", "เดี๋ยว deploy ขึ้น production ก่อน"),
    ("real-2", "train", "spontaneous", "ไปกินข้าวกันไหม"),
    ("syn-1", "train", "synthetic", "review PR แล้ว merge"),
    ("syn-2", "train", "synthetic", "ประชุม 9 โมง"),
    ("val-1", "validation", "spontaneous", "เปิด Zoom ก่อนนะ"),
]
SPEAKERS = {"spontaneous": "spk_00a1", "synthetic": "spk_00a2", "validation": "spk_00b1"}


@pytest.fixture(scope="module", autouse=True)
def train_libraries() -> None:
    """Skip, rather than fail, where the train extra is not installed."""
    for module in ("torch", "transformers", "peft", "soundfile", "soxr"):
        pytest.importorskip(module)


def write_tone(path: Path, frequency: float, seconds: float = 1.0) -> None:
    rate = 16_000
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        samples = (
            round(8000 * math.sin(2 * math.pi * frequency * n / rate))
            for n in range(int(seconds * rate))
        )
        file.writeframes(b"".join(struct.pack("<h", value) for value in samples))


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("train")
    release = folder / "release"
    (release / "audio").mkdir(parents=True)
    records = []
    for index, (key, split, source, text) in enumerate(UTTERANCES):
        write_tone(release / "audio" / f"{key}.wav", 200.0 * (index + 1))
        speaker = SPEAKERS["validation" if split == "validation" else source]
        records.append(
            {
                "id": key,
                "audio": f"audio/{key}.wav",
                "text": text,
                "speaker_id": speaker,
                "split": split,
                "source": source,
            }
        )
    (release / "manifest.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    config = folder / "lora-tiny-smoke.toml"
    config.write_text(
        f"""name = "lora-tiny-smoke"
[model]
base = "openai/whisper-tiny"
revision = "{REVISION}"
[lora]
r = 4
alpha = 8
dropout = 0.0
[data]
datasets = ["{release.as_posix()}"]
synthetic_share = 0.5
[training]
max_steps = 4
batch_size = 2
learning_rate = 1e-3
warmup_steps = 1
eval_every = 2
save_every = 2
""",
        encoding="utf-8",
    )
    output = folder / "outputs"
    assert main(["train", str(config), "--output-dir", str(output)]) == 0
    return output


class TestTraining:
    def test_records_a_completed_run(self, run: Path) -> None:
        record = json.loads((run / "run.json").read_text(encoding="utf-8"))
        assert record["status"] == "completed"
        assert record["engine"]["base_model"] == "openai/whisper-tiny"
        assert 0 < record["engine"]["trainable_parameters"] < record["engine"]["total_parameters"]
        assert record["data"]["mix"]["pool"]["synthetic"]
        assert math.isfinite(record["summary"]["final_train_loss"])
        assert record["summary"]["best_validation_step"] in (2, 4)

    def test_logs_every_step(self, run: Path) -> None:
        lines = (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        steps = [json.loads(line) for line in lines]
        assert [entry["step"] for entry in steps if "train_loss" in entry] == [1, 2, 3, 4]
        assert [entry["step"] for entry in steps if "validation_loss" in entry] == [2, 4]
        assert steps[0]["learning_rate"] == 0.0

    def test_saves_the_adapter_and_a_checkpoint(self, run: Path) -> None:
        for folder in (run / "adapter", run / "checkpoints" / "step-000002"):
            assert (folder / "adapter_config.json").is_file()
            assert (folder / "adapter_model.safetensors").is_file()
        settings = json.loads((run / "adapter" / "adapter_config.json").read_text("utf-8"))
        assert settings["base_model_name_or_path"] == "openai/whisper-tiny"
        assert settings["r"] == 4


class TestScoringTheAdapter:
    def test_evaluate_scores_the_trained_adapter(self, run: Path) -> None:
        release = run.parent / "release"
        scored = run.parent / "scored"
        arguments = ["evaluate", str(run / "evaluate.toml"), "--dataset", str(release)]
        assert main([*arguments, "--split", "validation", "--output-dir", str(scored)]) == 0
        metadata = json.loads((scored / "results.json").read_text(encoding="utf-8"))["metadata"]
        adapter = metadata["backend"]["adapter"]
        weights = (run / "adapter" / "adapter_model.safetensors").read_bytes()
        assert adapter["sha256"] == hashlib.sha256(weights).hexdigest()
        assert metadata["backend"]["resolved_revision"] == REVISION
