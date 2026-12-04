"""Reading options from config tables, with clear errors.

Evaluation runs are configured with TOML files (see ``docs/evaluation.md``).
:class:`Options` reads one table of such a file, checks the type of every
value and rejects keys nobody asked for, so a misspelled option is an error
instead of being silently ignored.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["ConfigError", "Options"]


class ConfigError(ValueError):
    """A config file or a backend's options are invalid."""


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

    def string(self, key: str, *, default: str | None = None) -> str:
        """Return a non-empty string; required unless ``default`` is given."""
        value = self._get(key)
        if value is None and default is not None:
            return default
        if not isinstance(value, str) or not value.strip():
            raise self._invalid(key, "must be a non-empty string", value)
        return value

    def choice(self, key: str, choices: Sequence[str], *, default: str) -> str:
        """Return a string that is one of ``choices``."""
        value = self.string(key, default=default)
        if value not in choices:
            raise self._error(key, f"must be one of {', '.join(choices)}")
        return value

    def integer(self, key: str, *, default: int | None = None, minimum: int | None = None) -> int:
        """Return an integer of at least ``minimum``; required unless ``default`` is given."""
        value = self._get(key)
        if value is None and default is not None:
            return default
        return self._check_integer(key, value, minimum)

    def optional_integer(self, key: str, *, minimum: int | None = None) -> int | None:
        """Return an integer of at least ``minimum``, or ``None`` if the key is absent."""
        value = self._get(key)
        return None if value is None else self._check_integer(key, value, minimum)

    def _check_integer(self, key: str, value: Any, minimum: int | None) -> int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise self._invalid(key, "must be an integer", value)
        if minimum is not None and value < minimum:
            raise self._error(key, f"must be at least {minimum}")
        return value

    def _invalid(self, key: str, problem: str, value: Any) -> ConfigError:
        return self._error(key, "is required" if value is None else problem)

    def finish(self) -> None:
        """Raise :class:`ConfigError` if the table has keys that were never read."""
        unknown = sorted(set(self._table) - self._known)
        if unknown:
            names = ", ".join(repr(key) for key in unknown)
            raise ConfigError(f"{self._where}: unknown option {names}")
