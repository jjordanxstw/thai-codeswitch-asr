"""Experiment tracking with plain JSON files: no account, no server (ADR 0010).

A run folder holds two files:

- ``run.json``: what the run is and how it ended: the name, the settings,
  the code commit, the environment, the start and end times, the status
  (``running``, ``completed`` or ``failed``), a summary and the artifacts
  (such as adapter folders) it produced;
- ``metrics.jsonl``: one JSON object per logged step, for example
  ``{"step": 100, "seconds": 812.4, "train_loss": 0.91}``.

``run.json`` is rewritten atomically on every change, so it is never left
half-written, and metrics are appended line by line, so an interrupted run
keeps everything logged before it stopped.
"""

from __future__ import annotations

import json
import math
import os
import platform
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from thai_codeswitch_asr import __version__

__all__ = ["METRICS_FILE", "RUN_FILE", "RunLog", "read_metrics", "read_run"]

RUN_FILE = "run.json"
METRICS_FILE = "metrics.jsonl"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class RunLog:
    """Records one run in a folder. Use it as a context manager.

    Leaving the ``with`` block normally marks the run ``completed``, unless
    :meth:`finish` was called; an exception marks it ``failed`` and records
    the error.
    """

    def __init__(
        self,
        directory: Path,
        *,
        name: str,
        params: Mapping[str, Any],
        extra: Mapping[str, Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._started = clock()
        self._run: dict[str, Any] = {
            "name": name,
            "status": "running",
            "started": _now(),
            "finished": None,
            "tool": "thai-codeswitch-asr",
            "version": __version__,
            "environment": {"python": platform.python_version(), "platform": platform.platform()},
            "params": dict(params),
            **dict(extra or {}),
            "summary": {},
            "artifacts": {},
        }
        (directory / METRICS_FILE).write_text("", encoding="utf-8")
        self._save()

    @property
    def status(self) -> str:
        """``running``, ``completed`` or ``failed``."""
        return str(self._run["status"])

    def _save(self) -> None:
        target = self.directory / RUN_FILE
        temporary = target.with_suffix(".json.tmp")
        text = json.dumps(self._run, ensure_ascii=False, indent=2) + "\n"
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, target)

    def elapsed(self) -> float:
        """Seconds since the run started."""
        return self._clock() - self._started

    def log(self, step: int, **metrics: float) -> None:
        """Append the metrics of one step to ``metrics.jsonl``.

        Raises :class:`ValueError` for a value that is not a finite number,
        which JSON cannot store faithfully.
        """
        for key, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"metric {key!r} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"metric {key!r} is not finite: {value}")
        record = {"step": step, "seconds": round(self.elapsed(), 3), **metrics}
        with (self.directory / METRICS_FILE).open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(record) + "\n")

    def artifact(self, name: str, path: Path) -> None:
        """Record an output of the run, such as a saved adapter, by its path."""
        try:
            location = path.relative_to(self.directory).as_posix()
        except ValueError:
            location = path.as_posix()
        self._run["artifacts"][name] = location
        self._save()

    def update(self, **values: Any) -> None:
        """Add JSON-serializable facts about the run, such as the data mix."""
        self._run.update(values)
        self._save()

    def finish(self, status: str = "completed", /, **summary: Any) -> None:
        """Mark the run as finished and store a summary, such as final metrics."""
        if status not in ("completed", "failed"):
            raise ValueError("status must be 'completed' or 'failed'")
        self._run["status"] = status
        self._run["finished"] = _now()
        self._run["seconds"] = round(self.elapsed(), 3)
        self._run["summary"].update(summary)
        self._save()

    def __enter__(self) -> RunLog:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if error is not None:
            self.finish("failed", error=f"{type(error).__name__}: {error}")
        elif self.status == "running":
            self.finish()


def read_run(directory: Path) -> dict[str, Any]:
    """Return the contents of a run folder's ``run.json``."""
    document: dict[str, Any] = json.loads((directory / RUN_FILE).read_text(encoding="utf-8"))
    return document


def read_metrics(directory: Path) -> list[dict[str, Any]]:
    """Return every logged step of a run folder, in order."""
    text = (directory / METRICS_FILE).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]
