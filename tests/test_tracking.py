import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr import __version__
from thai_codeswitch_asr.tracking import RunLog, read_metrics, read_run


def ticking(step: float = 1.5) -> Iterator[float]:
    now = 100.0
    while True:
        yield now
        now += step


def run_log(directory: Path, extra: dict[str, Any] | None = None) -> RunLog:
    clock = ticking()
    return RunLog(
        directory,
        name="lora-tiny",
        params={"lr": 0.001},
        extra=extra,
        clock=lambda: next(clock),
    )


class TestRunLog:
    def test_starts_a_running_record(self, tmp_path: Path) -> None:
        log = run_log(tmp_path / "run", extra={"git": {"commit": "abc"}})
        run = read_run(tmp_path / "run")
        assert run["name"] == "lora-tiny"
        assert run["status"] == log.status == "running"
        assert run["params"] == {"lr": 0.001}
        assert run["git"] == {"commit": "abc"}
        assert run["version"] == __version__
        assert run["finished"] is None
        assert read_metrics(tmp_path / "run") == []

    def test_logs_steps_with_elapsed_time(self, tmp_path: Path) -> None:
        log = run_log(tmp_path)
        log.log(1, train_loss=2.5)
        log.log(2, train_loss=2.0, learning_rate=1e-4)
        assert read_metrics(tmp_path) == [
            {"step": 1, "seconds": 1.5, "train_loss": 2.5},
            {"step": 2, "seconds": 3.0, "train_loss": 2.0, "learning_rate": 1e-4},
        ]

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            (float("nan"), "is not finite"),
            (float("inf"), "is not finite"),
            ("1", "must be a number"),
            (True, "must be a number"),
        ],
    )
    def test_rejects_values_json_cannot_store(
        self, tmp_path: Path, value: object, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            run_log(tmp_path).log(1, loss=value)  # type: ignore[arg-type]

    def test_records_artifacts_relative_to_the_run(self, tmp_path: Path) -> None:
        log = run_log(tmp_path / "run")
        log.artifact("adapter", tmp_path / "run" / "adapter")
        log.artifact("elsewhere", tmp_path / "other")
        artifacts = read_run(tmp_path / "run")["artifacts"]
        assert artifacts == {"adapter": "adapter", "elsewhere": (tmp_path / "other").as_posix()}

    def test_update_adds_facts(self, tmp_path: Path) -> None:
        log = run_log(tmp_path)
        log.update(data={"examples": 10})
        assert read_run(tmp_path)["data"] == {"examples": 10}

    def test_finish_stores_the_summary(self, tmp_path: Path) -> None:
        log = run_log(tmp_path)
        log.finish(best_validation_loss=0.5)
        run = read_run(tmp_path)
        assert run["status"] == "completed"
        assert run["summary"] == {"best_validation_loss": 0.5}
        assert run["seconds"] == 1.5
        assert run["finished"].endswith("+00:00")

    def test_finish_checks_the_status(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="status must be"):
            run_log(tmp_path).finish("stopped")

    def test_context_manager_completes_the_run(self, tmp_path: Path) -> None:
        with run_log(tmp_path) as log:
            log.log(1, loss=1.0)
        assert read_run(tmp_path)["status"] == "completed"

    def test_context_manager_keeps_an_explicit_finish(self, tmp_path: Path) -> None:
        with run_log(tmp_path) as log:
            log.finish("failed", reason="diverged")
        assert read_run(tmp_path)["summary"] == {"reason": "diverged"}
        assert read_run(tmp_path)["status"] == "failed"

    def test_context_manager_records_failures(self, tmp_path: Path) -> None:
        def train() -> None:
            with run_log(tmp_path) as log:
                log.log(1, loss=1.0)
                raise RuntimeError("out of memory")

        with pytest.raises(RuntimeError):
            train()
        run = read_run(tmp_path)
        assert run["status"] == "failed"
        assert run["summary"]["error"] == "RuntimeError: out of memory"
        assert len(read_metrics(tmp_path)) == 1

    def test_run_file_is_replaced_atomically(self, tmp_path: Path) -> None:
        run_log(tmp_path).update(note="x")
        assert sorted(path.name for path in tmp_path.iterdir()) == ["metrics.jsonl", "run.json"]
        assert json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))["note"] == "x"

    def test_restarting_in_a_folder_clears_old_metrics(self, tmp_path: Path) -> None:
        run_log(tmp_path).log(1, loss=1.0)
        run_log(tmp_path)
        assert read_metrics(tmp_path) == []
