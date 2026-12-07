import hashlib
import json
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr import __version__
from thai_codeswitch_asr.backends import BACKENDS, AudioClip
from thai_codeswitch_asr.cli import main
from thai_codeswitch_asr.config import RunConfig
from thai_codeswitch_asr.evaluate import (
    EvaluationError,
    Runtime,
    describe_dataset,
    evaluate,
    git_state,
    transcribe_dataset,
)
from thai_codeswitch_asr.loader import LocalDataset, load_local
from thai_codeswitch_asr.manifest import Split
from thai_codeswitch_asr.scoring import score_corpus

# (reference, what the fake model hears) for each utterance.
UTTERANCES = [
    ("เดี๋ยว deploy ขึ้น production ก่อน", "เดี๋ยวดีพลอยขึ้น production ก่อน"),
    ("ประชุม 9 โมง", "ประชุม ๙ โมง"),
    ("review PR แล้ว merge", "รีวิว pr แล้ว merge"),
]


class FakeBackend:
    """Transcribes a clip by looking up the index stored in its first sample."""

    def __init__(self, texts: Sequence[str]) -> None:
        self.texts = texts
        self.batches: list[int] = []

    def describe(self) -> dict[str, Any]:
        return {"type": "fake", "model": "fake/model", "revision": "v1", "device": "cpu"}

    def transcribe(self, clips: Sequence[AudioClip]) -> list[str]:
        self.batches.append(len(clips))
        return [self.texts[int(clip.samples[0])] for clip in clips]


def read_fake_audio(path: Path) -> AudioClip:
    """Each fake audio file holds its utterance index and its length in samples."""
    index, samples = path.read_text(encoding="utf-8").split()
    return AudioClip([float(index)] * int(samples), sampling_rate=16_000)


def ticking_clock(step: float = 0.5) -> Iterator[float]:
    now = 0.0
    while True:
        yield now
        now += step


@pytest.fixture
def dataset(tmp_path: Path) -> LocalDataset:
    root = tmp_path / "release"
    records = []
    for index, (reference, _) in enumerate(UTTERANCES):
        audio = f"audio/spk_aaaa/utt_{index}.flac"
        (root / audio).parent.mkdir(parents=True, exist_ok=True)
        (root / audio).write_text(f"{index} {16_000 * (index + 1)}", encoding="utf-8")
        records.append(
            {
                "id": f"utt_{index}",
                "audio": audio,
                "text": reference,
                "speaker_id": "spk_aaaa",
                "split": "test",
                "source": "spontaneous",
            }
        )
    lines = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    (root / "manifest.jsonl").write_text(lines, encoding="utf-8", newline="\n")
    return load_local(root)


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend([heard for _, heard in UTTERANCES])


def config(**overrides: Any) -> RunConfig:
    settings: dict[str, Any] = {"name": "fake-run", "backend": {"type": "fake"}, **overrides}
    return RunConfig(**settings)


class TestTranscribeDataset:
    def test_transcribes_in_batches_and_times_the_backend(
        self, dataset: LocalDataset, backend: FakeBackend
    ) -> None:
        progress: list[tuple[int, int]] = []
        clock = ticking_clock()
        transcripts = transcribe_dataset(
            dataset,
            backend,
            batch_size=2,
            read=read_fake_audio,
            progress=lambda done, total: progress.append((done, total)),
            clock=lambda: next(clock),
        )
        assert dict(transcripts.texts) == {
            f"utt_{index}": heard for index, (_, heard) in enumerate(UTTERANCES)
        }
        assert backend.batches == [2, 1]
        assert progress == [(2, 3), (3, 3)]
        assert transcripts.audio_seconds == 6.0  # 1 + 2 + 3 seconds
        assert transcripts.transcribe_seconds == 1.0  # two batches of 0.5 s

    def test_selected_utterances_only(self, dataset: LocalDataset, backend: FakeBackend) -> None:
        transcripts = transcribe_dataset(
            dataset, backend, utterances=dataset.utterances[1:2], read=read_fake_audio
        )
        assert list(transcripts.texts) == ["utt_1"]

    @pytest.mark.parametrize("outputs", [["one"], ["one", 2]])
    def test_rejects_a_misbehaving_backend(self, dataset: LocalDataset, outputs: list[Any]) -> None:
        class Broken(FakeBackend):
            def transcribe(self, clips: Sequence[AudioClip]) -> list[str]:
                return outputs

        with pytest.raises(EvaluationError, match="expected one string per clip"):
            transcribe_dataset(dataset, Broken([]), batch_size=2, read=read_fake_audio)

    def test_rejects_zero_batch_size(self, dataset: LocalDataset, backend: FakeBackend) -> None:
        with pytest.raises(ValueError, match="batch_size must be at least 1"):
            transcribe_dataset(dataset, backend, batch_size=0, read=read_fake_audio)


class TestRuntime:
    def test_real_time_factor(self) -> None:
        runtime = Runtime(
            utterances=2, audio_seconds=8.0, transcribe_seconds=2.0, model_load_seconds=None
        )
        assert runtime.real_time_factor == 0.25
        assert runtime.to_dict() == {
            "utterances": 2,
            "audio_seconds": 8.0,
            "transcribe_seconds": 2.0,
            "real_time_factor": 0.25,
            "model_load_seconds": None,
        }

    def test_no_audio_has_no_real_time_factor(self) -> None:
        runtime = Runtime(
            utterances=1, audio_seconds=0.0, transcribe_seconds=1.0, model_load_seconds=3.0
        )
        assert runtime.real_time_factor is None


class TestDescribeDataset:
    def test_local_release(self, dataset: LocalDataset) -> None:
        manifest = dataset.root / "manifest.jsonl"
        assert describe_dataset(dataset, split=Split.TEST) == {
            "source": "local",
            "path": dataset.root.as_posix(),
            "split": "test",
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "utterances": 3,
        }

    def test_hub_release_and_every_split(self, dataset: LocalDataset) -> None:
        hub = {"repo_id": "user/thai-cs", "revision": "v0.1.0", "commit": "a" * 40}
        info = describe_dataset(dataset, split=None, hub=hub)
        assert info["source"] == "hub"
        assert (info["repo_id"], info["revision"], info["commit"]) == tuple(hub.values())
        assert info["split"] is None


class TestGitState:
    def test_outside_a_checkout(self, tmp_path: Path) -> None:
        assert git_state(tmp_path) is None

    @pytest.mark.parametrize(("status", "dirty"), [("", False), (" M src/x.py\n", True)])
    def test_reports_the_commit_and_changes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: str, dirty: bool
    ) -> None:
        calls: list[tuple[list[str], Path]] = []

        def run(arguments: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append((arguments, kwargs["cwd"]))
            output = "abc123\n" if arguments[1] == "rev-parse" else status
            return subprocess.CompletedProcess(arguments, 0, stdout=output)

        monkeypatch.setattr(subprocess, "run", run)
        assert git_state(tmp_path) == {"commit": "abc123", "dirty": dirty}
        assert calls == [
            (["git", "rev-parse", "HEAD"], tmp_path),
            (["git", "status", "--porcelain"], tmp_path),
        ]

    def test_defaults_to_the_package_folder(self, monkeypatch: pytest.MonkeyPatch) -> None:
        folders: list[Path] = []

        def run(arguments: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            folders.append(kwargs["cwd"])
            return subprocess.CompletedProcess(arguments, 0, stdout="")

        monkeypatch.setattr(subprocess, "run", run)
        git_state()
        assert folders[0].name == "thai_codeswitch_asr"

    def test_git_not_installed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def run(arguments: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            raise FileNotFoundError("git")

        monkeypatch.setattr(subprocess, "run", run)
        assert git_state() is None


class TestEvaluate:
    def run(
        self,
        dataset: LocalDataset,
        backend: FakeBackend | None,
        output_dir: Path,
        **kwargs: Any,
    ) -> Any:
        clock = ticking_clock()
        settings = kwargs.pop("config", config(batch_size=2, seed=4))
        return evaluate(
            settings,
            dataset,
            output_dir=output_dir,
            dataset_info={"source": "local", "split": "test"},
            backend=backend,
            read=read_fake_audio,
            clock=lambda: next(clock),
            **kwargs,
        )

    def test_writes_hypotheses_in_dataset_order(
        self, dataset: LocalDataset, backend: FakeBackend, tmp_path: Path
    ) -> None:
        result = self.run(dataset, backend, tmp_path / "out")
        assert result.hypotheses_path == tmp_path / "out" / "hypotheses.jsonl"
        lines = result.hypotheses_path.read_text(encoding="utf-8").splitlines()
        assert [json.loads(line) for line in lines] == [
            {"id": f"utt_{index}", "text": heard} for index, (_, heard) in enumerate(UTTERANCES)
        ]
        assert b"\r\n" not in result.hypotheses_path.read_bytes()

    def test_scores_with_the_shared_metrics(
        self, dataset: LocalDataset, backend: FakeBackend, tmp_path: Path
    ) -> None:
        result = self.run(dataset, backend, tmp_path)
        expected = score_corpus(
            (f"u{index}", ref, hyp) for index, (ref, hyp) in enumerate(UTTERANCES)
        )
        assert result.corpus.overall == expected.overall
        document = json.loads(result.results_path.read_text(encoding="utf-8"))
        assert document["overall"]["mer"]["errors"] == expected.overall.mer.errors
        assert list(document["by_density_bucket"]) == ["0%", "1-20%", "21-50%", ">50%"]
        assert [item["id"] for item in document["utterances"]] == ["utt_0", "utt_1", "utt_2"]
        assert [item["speaker_id"] for item in document["utterances"]] == [
            utterance.speaker_id for utterance in dataset.utterances
        ]

    def test_records_everything_needed_to_reproduce_the_run(
        self, dataset: LocalDataset, backend: FakeBackend, tmp_path: Path
    ) -> None:
        settings = RunConfig(
            name="fake-run",
            backend={"type": "fake"},
            batch_size=2,
            seed=4,
            path=Path("configs/fake.toml"),
            sha256="c" * 64,
        )
        result = self.run(dataset, backend, tmp_path, config=settings)
        metadata = json.loads(result.results_path.read_text(encoding="utf-8"))["metadata"]
        assert metadata == result.metadata
        assert (metadata["tool"], metadata["version"]) == ("thai-codeswitch-asr", __version__)
        assert metadata["command"] == "evaluate"
        run = metadata["run"]
        assert (run["name"], run["seed"], run["batch_size"], run["limit"]) == (
            "fake-run",
            4,
            2,
            None,
        )
        assert run["created"].endswith("+00:00")
        assert metadata["config"] == {
            "path": "configs/fake.toml",
            "sha256": "c" * 64,
            "values": settings.to_dict(),
        }
        assert metadata["backend"] == backend.describe()
        assert metadata["dataset"] == {"source": "local", "split": "test"}
        assert set(metadata["environment"]) == {"python", "platform"}
        assert metadata["git"] is None or set(metadata["git"]) == {"commit", "dirty"}
        assert metadata["runtime"] == {
            "utterances": 3,
            "audio_seconds": 6.0,
            "transcribe_seconds": 1.0,
            "real_time_factor": 1.0 / 6.0,
            "model_load_seconds": None,
        }
        hypotheses = result.hypotheses_path.read_bytes()
        assert metadata["hypotheses"] == {
            "path": "hypotheses.jsonl",
            "sha256": hashlib.sha256(hypotheses).hexdigest(),
        }

    def test_writes_a_markdown_report(
        self, dataset: LocalDataset, backend: FakeBackend, tmp_path: Path
    ) -> None:
        report = self.run(dataset, backend, tmp_path).report_path.read_text(encoding="utf-8")
        assert report.startswith("# Evaluation report\n")
        assert "- **Run:** fake-run" in report
        assert "- **Model:** fake/model at v1" in report
        assert "## By English density" in report

    def test_creates_the_backend_from_the_config(
        self,
        dataset: LocalDataset,
        backend: FakeBackend,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        created: list[tuple[Mapping[str, Any], int]] = []

        def factory(options: Mapping[str, Any], seed: int) -> FakeBackend:
            created.append((options, seed))
            return backend

        monkeypatch.setitem(BACKENDS, "fake", factory)
        result = self.run(dataset, None, tmp_path)
        assert created == [({"type": "fake"}, 4)]
        assert result.runtime.model_load_seconds == 0.5

    def test_limit_evaluates_the_first_utterances(
        self, dataset: LocalDataset, backend: FakeBackend, tmp_path: Path
    ) -> None:
        result = self.run(dataset, backend, tmp_path, limit=2)
        assert list(result.corpus.utterances) == ["utt_0", "utt_1"]
        assert result.metadata["run"]["limit"] == 2
        assert result.runtime.utterances == 2

    def test_rejects_a_zero_limit(
        self, dataset: LocalDataset, backend: FakeBackend, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="limit must be at least 1"):
            self.run(dataset, backend, tmp_path, limit=0)

    def test_nothing_to_evaluate(
        self, dataset: LocalDataset, backend: FakeBackend, tmp_path: Path
    ) -> None:
        empty = LocalDataset(root=dataset.root, utterances=())
        with pytest.raises(EvaluationError, match="no utterances to evaluate"):
            self.run(empty, backend, tmp_path)
        assert not (tmp_path / "results.json").exists()

    def test_hypotheses_can_be_scored_again(
        self, dataset: LocalDataset, backend: FakeBackend, tmp_path: Path
    ) -> None:
        result = self.run(dataset, backend, tmp_path / "out")
        rescored = tmp_path / "rescored.json"
        manifest = dataset.root / "manifest.jsonl"
        arguments = ["score", str(manifest), str(result.hypotheses_path), "--json", str(rescored)]
        assert main(arguments) == 0
        document = json.loads(rescored.read_text(encoding="utf-8"))
        assert document["overall"] == json.loads(result.results_path.read_text("utf-8"))["overall"]
