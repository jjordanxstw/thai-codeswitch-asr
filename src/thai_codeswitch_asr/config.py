"""Run configs, and reading options from config tables with clear errors.

Each evaluation run is configured with a TOML file, committed to git (see
``docs/evaluation.md``)::

    name = "whisper-small"
    batch_size = 8
    seed = 0

    [backend]
    type = "whisper"
    model = "openai/whisper-small"
    revision = "973afd24965f72e36ca33b3055d56a652f456b4d"

:func:`load_run_config` reads such a file. :class:`Options` reads one table,
checks the type of every value and rejects keys nobody asked for, so a
misspelled option is an error instead of being silently ignored. The
``[backend]`` table is checked by the backend it names.
"""

from __future__ import annotations

import hashlib
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

__all__ = [
    "ConfigError",
    "Options",
    "RunConfig",
    "check_name",
    "load_run_config",
    "parse_run_config",
]

_RUN_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")


class ConfigError(ValueError):
    """A config file or a backend's options are invalid."""


def check_name(name: str) -> str:
    """Return ``name`` if it is a valid run name, used as a folder name.

    >>> check_name("lora-whisper-small")
    'lora-whisper-small'
    """
    if not _RUN_NAME.fullmatch(name):
        raise ConfigError("config: 'name' must be 1-64 lower-case letters, digits, '.', '_' or '-'")
    return name


class Options:
    """Typed access to the values of one config table.

    ``where`` names the table in error messages, for example
    ``"[backend]"``. Call :meth:`finish` after reading every option to
    reject unknown keys.

    >>> options = Options({"num_beams": 4}, "[backend]")
    >>> options.integer("num_beams", default=1, minimum=1)
    4
    >>> options.string("language", default="th")
    'th'
    >>> options.finish()
    """

    def __init__(self, table: Mapping[str, Any], where: str) -> None:
        self._table = table
        self._where = where
        self._known: set[str] = set()

    def _error(self, key: str, problem: str) -> ConfigError:
        return ConfigError(f"{self._where}: {key!r} {problem}")

    def _get(self, key: str) -> Any:
        self._known.add(key)
        return self._table.get(key)

    def raw(self, key: str) -> Any:
        """Return a value as it is, for an option with its own format."""
        return self._get(key)

    def string(self, key: str, *, default: str | None = None) -> str:
        """Return a non-empty string; required unless ``default`` is given."""
        value = self._get(key)
        if value is None and default is not None:
            return default
        if not isinstance(value, str) or not value.strip():
            raise self._invalid(key, "must be a non-empty string", value)
        return value

    def optional_string(self, key: str) -> str | None:
        """Return a non-empty string, or ``None`` if the key is absent."""
        if self._get(key) is None:
            return None
        return self.string(key)

    def choice(self, key: str, choices: Sequence[str], *, default: str) -> str:
        """Return a string that is one of ``choices``."""
        value = self.string(key, default=default)
        if value not in choices:
            raise self._error(key, f"must be one of {', '.join(choices)}")
        return value

    def integer(
        self,
        key: str,
        *,
        default: int | None = None,
        minimum: int | None = None,
        maximum: int | None = None,
    ) -> int:
        """Return an integer between ``minimum`` and ``maximum``; required unless defaulted."""
        value = self._get(key)
        if value is None and default is not None:
            return default
        return self._check_integer(key, value, minimum, maximum)

    def number(
        self,
        key: str,
        *,
        default: float | None = None,
        minimum: float | None = None,
        maximum: float | None = None,
        greater_than: float | None = None,
    ) -> float:
        """Return a number (integer or float) within the given bounds."""
        value = self._get(key)
        if value is None and default is not None:
            return default
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise self._invalid(key, "must be a number", value)
        if minimum is not None and value < minimum:
            raise self._error(key, f"must be at least {minimum:g}")
        if maximum is not None and value > maximum:
            raise self._error(key, f"must be at most {maximum:g}")
        if greater_than is not None and value <= greater_than:
            raise self._error(key, f"must be greater than {greater_than:g}")
        return float(value)

    def strings(self, key: str, *, default: Sequence[str]) -> list[str]:
        """Return a non-empty list of non-empty strings."""
        value = self._get(key)
        if value is None:
            return list(default)
        if (
            not isinstance(value, list)
            or not value
            or not all(isinstance(item, str) and item.strip() for item in value)
        ):
            raise self._error(key, "must be a list of non-empty strings")
        return value

    def table(self, key: str, *, required: bool = True) -> dict[str, Any]:
        """Return a sub-table, such as ``[backend]``; an absent optional one is empty."""
        value = self._get(key)
        if value is None and not required:
            return {}
        if not isinstance(value, dict):
            raise self._invalid(key, "must be a table", value)
        return value

    def tables(self, key: str) -> list[dict[str, Any]]:
        """Return a required, non-empty array of tables, such as ``[[speakers]]``."""
        value = self._get(key)
        if (
            not isinstance(value, list)
            or not value
            or not all(isinstance(item, dict) for item in value)
        ):
            raise self._error(key, f"must be one or more [[{key}]] tables")
        return value

    def optional_integer(self, key: str, *, minimum: int | None = None) -> int | None:
        """Return an integer of at least ``minimum``, or ``None`` if the key is absent."""
        value = self._get(key)
        return None if value is None else self._check_integer(key, value, minimum, None)

    def _check_integer(self, key: str, value: Any, minimum: int | None, maximum: int | None) -> int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise self._invalid(key, "must be an integer", value)
        if minimum is not None and value < minimum:
            raise self._error(key, f"must be at least {minimum}")
        if maximum is not None and value > maximum:
            raise self._error(key, f"must be at most {maximum}")
        return value

    def _invalid(self, key: str, problem: str, value: Any) -> ConfigError:
        return self._error(key, "is required" if value is None else problem)

    def finish(self) -> None:
        """Raise :class:`ConfigError` if the table has keys that were never read."""
        unknown = sorted(set(self._table) - self._known)
        if unknown:
            names = ", ".join(repr(key) for key in unknown)
            raise ConfigError(f"{self._where}: unknown option {names}")


@dataclass(frozen=True)
class RunConfig:
    """One evaluation run: a name, a backend and how to run it."""

    name: str
    """Short name used in reports and as the default output folder."""
    backend: Mapping[str, Any]
    """The ``[backend]`` table, including its ``type``."""
    batch_size: int = 8
    """Number of clips passed to the backend at once."""
    seed: int = 0
    path: Path | None = field(default=None, compare=False)
    """The file the config was read from, if any."""
    sha256: str | None = field(default=None, compare=False)
    """SHA-256 of that file, recorded with the results."""

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as a JSON-serializable dictionary."""
        return {
            "name": self.name,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "backend": dict(self.backend),
        }


def parse_run_config(table: Mapping[str, Any]) -> RunConfig:
    """Validate the top level of a run config.

    >>> config = parse_run_config({"name": "tiny", "backend": {"type": "whisper"}})
    >>> config.name, config.batch_size, config.seed, config.backend["type"]
    ('tiny', 8, 0, 'whisper')
    """
    options = Options(table, "config")
    name = check_name(options.string("name"))
    batch_size = options.integer("batch_size", default=8, minimum=1)
    seed = options.integer("seed", default=0, minimum=0)
    backend = options.table("backend")
    options.finish()
    return RunConfig(name=name, backend=MappingProxyType(backend), batch_size=batch_size, seed=seed)


def load_run_config(path: Path) -> RunConfig:
    """Read and validate a run config file (UTF-8 TOML).

    Raises :class:`ConfigError` for invalid TOML or settings, and
    :class:`OSError` if the file cannot be read.
    """
    data = path.read_bytes()
    try:
        table = tomllib.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"{path}: not a valid UTF-8 TOML file: {error}") from error
    try:
        config = parse_run_config(table)
    except ConfigError as error:
        raise ConfigError(f"{path}: {error}") from error
    return replace(config, path=path, sha256=hashlib.sha256(data).hexdigest())
