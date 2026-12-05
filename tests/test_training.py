import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr.backends import AudioClip
from thai_codeswitch_asr.backends.whisper import WhisperOptions
from thai_codeswitch_asr.config import load_run_config
from thai_codeswitch_asr.loader import LocalDataset, load_local
from thai_codeswitch_asr.manifest import Split
from thai_codeswitch_asr.tracking import read_metrics, read_run
from thai_codeswitch_asr.training import (
    Batch,
    DataSource,
    StepResult,
    TrainConfig,
    TrainingData,
    TrainingError,
    linear_schedule,
    load_training_data,
    parse_train_config,
    run_training,
    write_evaluate_config,
)

COMMIT = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"


def write_release(root: Path, records: list[tuple[str, str, str, str]]) -> Path:
    """Write a release from (id, split, source, text) tuples; audio holds the ID."""
    lines = []
    for key, split, source, text in records:
        speaker = {"train": "spk_00a0", "validation": "spk_00b0", "test": "spk_00c0"}[split]
        audio = f"audio/{key}.flac"
        (root / audio).parent.mkdir(parents=True, exist_ok=True)
        (root / audio).write_text(key, encoding="utf-8")
        record = {
            "id": key,
            "audio": audio,
            "text": text,
            "speaker_id": speaker,
            "split": split,
            "source": source,
        }
        lines.append(json.dumps(record, ensure_ascii=False))
    (root / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


REAL = [
    ("r1", "train", "spontaneous", "เดี๋ยว deploy ก่อน"),
    ("r2", "train", "spontaneous", "ไปกินข้าว"),
    ("v1", "validation", "spontaneous", "review PR แล้ว merge"),
    ("t1", "test", "spontaneous", "ประชุม 9 โมง"),
]


def read_fake(path: Path) -> AudioClip:
    return AudioClip([path.read_text(encoding="utf-8")], 16_000)


class FakeEngine:
    def __init__(self, losses: Sequence[float] = (2.0, 1.5, 1.0, 0.8)) -> None:
        self.losses = list(losses)
        self.steps: list[list[list[str]]] = []
        self.validations: list[list[str]] = []
        self.saved: list[Path] = []

    def describe(self) -> dict[str, Any]:
        return {"type": "fake"}

    def train_step(self, batches: Sequence[Batch]) -> StepResult:
        self.steps.append([texts for _, texts in batches])
        loss = self.losses[(len(self.steps) - 1) % len(self.losses)]
        return StepResult(loss=loss, learning_rate=1e-4, grad_norm=0.5)

    def validation_loss(self, batches: Sequence[Batch]) -> float:
        self.validations.append([clip.samples[0] for clips, _ in batches for clip in clips])
        return 3.0 - len(self.validations)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "adapter_config.json").write_text("{}", encoding="utf-8")
        self.saved.append(directory)


def config(root: Path, **training: Any) -> TrainConfig:
    return parse_train_config(
        {
            "name": "lora-tiny",
            "model": {"base": "openai/whisper-tiny", "revision": COMMIT},
            "data": {"datasets": [root.as_posix()]},
            "training": {"max_steps": 4, "batch_size": 2, **training},
        }
    )


@pytest.fixture
def release(tmp_path: Path) -> Path:
    return write_release(tmp_path / "release", REAL)


class TestLinearSchedule:
    def test_without_warmup(self) -> None:
        assert [linear_schedule(step, 0, 4) for step in range(5)] == [1.0, 0.75, 0.5, 0.25, 0.0]

    def test_never_negative(self) -> None:
        assert linear_schedule(10, 0, 4) == 0.0


class TestLoadTrainingData:
    def test_keeps_train_and_validation_with_absolute_audio(self, release: Path) -> None:
        data = load_training_data(config(release))
        assert [item.id for item in data.pool] == ["r1", "r2"]
        assert [item.id for item in data.validation] == ["v1"]
        assert Path(data.pool[0].audio) == release / "audio" / "r1.flac"
        (source,) = data.sources
        assert source["path"] == release.as_posix()
        assert (source["train"], source["validation"]) == (2, 1)
        assert len(source["manifest_sha256"]) == 64

    def test_never_uses_the_test_split(self, release: Path) -> None:
        data = load_training_data(config(release))
        assert "t1" not in {item.id for item in data.pool + data.validation}

    def test_limits_validation_utterances(self, tmp_path: Path) -> None:
        root = write_release(
            tmp_path / "r",
            [
                REAL[0],
                ("v1", "validation", "spontaneous", "ไป"),
                ("v2", "validation", "spontaneous", "มา"),
            ],
        )
        data = load_training_data(config(root, max_validation_utterances=1))
        assert [item.id for item in data.validation] == ["v1"]

    def test_combines_local_and_hub_sources(self, release: Path, tmp_path: Path) -> None:
        synthetic = write_release(
            tmp_path / "synthetic", [("s1", "train", "synthetic", "เดี๋ยว deploy ก่อน")]
        )
        calls: list[tuple[str, str]] = []

        def download(repo_id: str, *, revision: str) -> tuple[LocalDataset, str]:
            calls.append((repo_id, revision))
            return load_local(synthetic), "c" * 40

        settings = config(release)
        settings = TrainConfig(
            name=settings.name,
            model=settings.model,
            optimization=settings.optimization,
            sources=(DataSource(path=release.as_posix()), DataSource(repo_id="u/s", revision="v1")),
        )
        data = load_training_data(settings, download=download)
        assert calls == [("u/s", "v1")]
        assert [item.id for item in data.pool] == ["r1", "r2", "s1"]
        assert data.sources[1]["commit"] == "c" * 40

    def test_rejects_ids_shared_by_two_sources(self, release: Path) -> None:
        settings = config(release)
        doubled = TrainConfig(
            name=settings.name,
            model=settings.model,
            optimization=settings.optimization,
            sources=(DataSource(path=release.as_posix()),) * 2,
        )
        with pytest.raises(TrainingError, match="'r1' appears in two datasets"):
            load_training_data(doubled)

    def test_needs_training_speech(self, tmp_path: Path) -> None:
        root = write_release(tmp_path / "r", [REAL[2]])
        with pytest.raises(TrainingError, match="no train-split utterances"):
            load_training_data(config(root))


class TestWriteEvaluateConfig:
    def test_writes_a_valid_run_config_for_the_adapter(self, release: Path, tmp_path: Path) -> None:
        path = tmp_path / "run" / "evaluate.toml"
        write_evaluate_config(path, config(release), Path("outputs/train/lora-tiny/adapter"))
        loaded = load_run_config(path)
        assert loaded.name == "lora-tiny"
        assert loaded.batch_size == 2
        options = WhisperOptions.from_mapping(loaded.backend)
        assert options.model == "openai/whisper-tiny"
        assert options.revision == COMMIT
        assert options.adapter == "outputs/train/lora-tiny/adapter"
        assert "# Written by thai-codeswitch-asr train." in path.read_text(encoding="utf-8")

    def test_names_the_training_config(self, release: Path, tmp_path: Path) -> None:
        settings = config(release)
        settings = TrainConfig(
            name=settings.name,
            model=settings.model,
            optimization=settings.optimization,
            sources=settings.sources,
            path=Path("configs/train/x.toml"),
        )
        path = tmp_path / "evaluate.toml"
        write_evaluate_config(path, settings, Path('odd "name"/adapter'))
        assert "from configs/train/x.toml." in path.read_text(encoding="utf-8")
        assert load_run_config(path).backend["adapter"] == 'odd "name"/adapter'


class TestRunTraining:
    def run(self, release: Path, output: Path, engine: FakeEngine, **training: Any) -> Any:
        settings = config(release, **training)
        progress: list[tuple[int, int, float]] = []
        result = run_training(
            settings,
            engine,
            load_training_data(settings),
            output,
            read=read_fake,
            progress=lambda step, total, loss: progress.append((step, total, loss)),
        )
        return result, progress

    def test_trains_logs_and_saves_the_adapter(self, release: Path, tmp_path: Path) -> None:
        engine = FakeEngine()
        result, progress = self.run(release, tmp_path / "run", engine)
        assert len(engine.steps) == 4
        assert all(len(texts) == 2 for (texts,) in engine.steps)
        assert progress == [(1, 4, 2.0), (2, 4, 1.5), (3, 4, 1.0), (4, 4, 0.8)]
        assert result.adapter == tmp_path / "run" / "adapter"
        assert engine.saved == [result.adapter]
        assert result.summary == {
            "steps": 4,
            "final_train_loss": 0.8,
            "best_validation_loss": 2.0,
            "best_validation_step": 4,
        }
        metrics = read_metrics(tmp_path / "run")
        assert [entry["step"] for entry in metrics] == [1, 2, 3, 4, 4]
        assert metrics[0]["train_loss"] == 2.0
        assert metrics[-1]["validation_loss"] == 2.0

    def test_records_the_run(self, release: Path, tmp_path: Path) -> None:
        self.run(release, tmp_path / "run", FakeEngine())
        run = read_run(tmp_path / "run")
        assert run["status"] == "completed"
        assert run["command"] == "train"
        assert run["engine"] == {"type": "fake"}
        assert run["params"]["model"]["revision"] == COMMIT
        assert run["data"]["train_utterances"] == 2
        assert run["data"]["mix"]["synthetic_share"] == 0.0
        assert run["artifacts"] == {"adapter": "adapter", "evaluate_config": "evaluate.toml"}

    def test_writes_the_evaluate_hook(self, release: Path, tmp_path: Path) -> None:
        result, _ = self.run(release, tmp_path / "run", FakeEngine())
        backend = load_run_config(result.evaluate_config).backend
        assert backend["adapter"] == (tmp_path / "run" / "adapter").as_posix()

    def test_gradient_accumulation_draws_several_batches(
        self, release: Path, tmp_path: Path
    ) -> None:
        engine = FakeEngine()
        self.run(release, tmp_path / "run", engine, max_steps=2, gradient_accumulation=3)
        assert [len(step) for step in engine.steps] == [3, 3]

    def test_validates_and_checkpoints_on_schedule(self, release: Path, tmp_path: Path) -> None:
        engine = FakeEngine()
        result, _ = self.run(
            release, tmp_path / "run", engine, max_steps=4, eval_every=2, save_every=2
        )
        assert engine.validations == [["v1"], ["v1"]]
        assert engine.saved == [tmp_path / "run" / "checkpoints" / "step-000002", result.adapter]
        assert result.summary["best_validation_step"] == 4
        assert "checkpoint_2" in read_run(tmp_path / "run")["artifacts"]

    def test_without_validation_speech(self, tmp_path: Path) -> None:
        root = write_release(tmp_path / "r", REAL[:2])
        engine = FakeEngine()
        result, _ = self.run(root, tmp_path / "run", engine)
        assert engine.validations == []
        assert result.summary["best_validation_loss"] is None

    def test_keeps_the_best_validation_loss(self, release: Path, tmp_path: Path) -> None:
        class Worsening(FakeEngine):
            def validation_loss(self, batches: Sequence[Batch]) -> float:
                self.validations.append([])
                return float(len(self.validations))

        result, _ = self.run(release, tmp_path / "run", Worsening(), eval_every=1)
        assert result.summary["best_validation_loss"] == 1.0
        assert result.summary["best_validation_step"] == 1

    def test_stops_when_the_loss_diverges(self, release: Path, tmp_path: Path) -> None:
        with pytest.raises(TrainingError, match="the training loss is nan at step 2"):
            self.run(release, tmp_path / "run", FakeEngine(losses=(1.0, math.nan)))
        run = read_run(tmp_path / "run")
        assert run["status"] == "failed"
        assert "TrainingError" in run["summary"]["error"]
        assert not (tmp_path / "run" / "adapter").exists()

    def test_same_seed_same_batches(self, release: Path, tmp_path: Path) -> None:
        first, second = FakeEngine(), FakeEngine()
        self.run(release, tmp_path / "a", first)
        self.run(release, tmp_path / "b", second)
        assert first.steps == second.steps


def test_validation_split_is_real_speech(tmp_path: Path) -> None:
    """The manifest rules guarantee validation batches never contain synthetic speech."""
    root = write_release(tmp_path / "r", [("s1", "validation", "synthetic", "ไป")])
    with pytest.raises(Exception, match="only allowed in the train split"):
        load_local(root)
    assert Split.VALIDATION.value == "validation"


def test_training_data_is_frozen(release: Path) -> None:
    data = load_training_data(config(release))
    assert isinstance(data, TrainingData)
    with pytest.raises(AttributeError):
        data.pool = ()  # type: ignore[misc]


def test_progress_is_optional(release: Path, tmp_path: Path) -> None:
    settings = config(release, max_steps=1)
    result = run_training(
        settings, FakeEngine(), load_training_data(settings), tmp_path / "run", read=read_fake
    )
    assert result.summary["steps"] == 1
