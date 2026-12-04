"""Load dataset releases from a local folder or from the Hugging Face Hub.

A local release is a folder with ``manifest.jsonl``, an optional
``speakers.jsonl`` and the audio files (see ``docs/dataset-format.md``).
:func:`download_release` fetches such a folder from a Hub dataset
repository, and :func:`load_from_hub` loads a Hub dataset with the
``datasets`` library. Both need the optional ``hub`` extra (the ``asr``
extra also covers :func:`download_release`)::

    uv sync --extra hub        # or: pip install "thai-codeswitch-asr[hub]"

Code always names an exact Hub revision, never a moving branch (ADR 0003).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_codeswitch_asr.manifest import Issue, Split, Utterance, validate_dataset

__all__ = [
    "SAMPLING_RATE",
    "DatasetError",
    "LocalDataset",
    "download_release",
    "load_from_hub",
    "load_local",
    "require_pinned_revision",
]

SAMPLING_RATE = 16_000
"""Sampling rate, in Hz, that audio is decoded at."""

_MOVING_REVISIONS = frozenset({"", "main", "master", "latest"})


def require_pinned_revision(revision: str) -> str:
    """Return ``revision`` if it names a fixed commit or tag.

    Raises :class:`ValueError` for a name that moves over time, such as
    ``main``, because results must be reproducible (ADR 0003).

    >>> require_pinned_revision("v0.1.0")
    'v0.1.0'
    """
    if revision.strip().lower() in _MOVING_REVISIONS:
        raise ValueError(f"revision {revision!r} can change over time; pass a commit hash or a tag")
    return revision


class DatasetError(ValueError):
    """A dataset release failed validation."""

    def __init__(self, issues: tuple[Issue, ...]) -> None:
        self.issues = issues
        lines = [str(issue) for issue in issues[:10]]
        if len(issues) > 10:
            lines.append(f"... and {len(issues) - 10} more")
        super().__init__("invalid dataset:\n" + "\n".join(lines))


@dataclass(frozen=True, slots=True)
class LocalDataset:
    """A validated dataset release in a local folder."""

    root: Path
    utterances: tuple[Utterance, ...]

    def audio_path(self, utterance: Utterance) -> Path:
        """Return the path of an utterance's audio file."""
        return self.root.joinpath(*utterance.audio.split("/"))

    def references(self) -> dict[str, str]:
        """Return the transcripts by utterance ID, ready for scoring."""
        return {utterance.id: utterance.text for utterance in self.utterances}


def load_local(root: Path, *, split: Split | None = None) -> LocalDataset:
    """Validate and load a release from a folder, optionally one split only.

    The folder must contain ``manifest.jsonl``; ``speakers.jsonl`` is
    checked too when present. Raises :class:`DatasetError` listing the
    problems if validation fails.
    """
    speakers = root / "speakers.jsonl"
    result = validate_dataset(root / "manifest.jsonl", speakers if speakers.exists() else None)
    if not result.ok:
        raise DatasetError(result.issues)
    utterances = tuple(
        utterance for utterance in result.utterances if split is None or utterance.split is split
    )
    return LocalDataset(root=root, utterances=utterances)


def download_release(
    repo_id: str, *, revision: str, split: Split | None = None, token: str | None = None
) -> tuple[LocalDataset, str]:
    """Download a release from a Hugging Face dataset repository and load it.

    The manifest and speakers file are downloaded first and validated as
    in :func:`load_local`; then only the audio files of ``split`` (or of
    every split) are downloaded. Files are kept in the Hugging Face cache,
    so a second run downloads nothing. Returns the dataset and the commit
    hash that ``revision`` pointed to.

    Raises :class:`ValueError` for a moving revision such as ``main``,
    :class:`DatasetError` if the release is invalid, and
    :class:`ImportError` if ``huggingface_hub`` is not installed.
    """
    require_pinned_revision(revision)
    try:
        import huggingface_hub
    except ImportError as error:
        raise ImportError(
            "downloading from the Hugging Face Hub needs the 'hub' or 'asr' extra: "
            "uv sync --extra hub, or pip install 'thai-codeswitch-asr[hub]'"
        ) from error
    snapshot = huggingface_hub.snapshot_download(
        repo_id,
        repo_type="dataset",
        revision=revision,
        allow_patterns=["manifest.jsonl", "speakers.jsonl"],
        token=token,
    )
    root = Path(snapshot)
    commit = root.name  # The cache names each snapshot folder after its commit.
    dataset = load_local(root, split=split)
    audio = sorted({utterance.audio for utterance in dataset.utterances})
    if audio:
        huggingface_hub.snapshot_download(
            repo_id, repo_type="dataset", revision=commit, allow_patterns=audio, token=token
        )
    return dataset, commit


def load_from_hub(
    repo_id: str, *, revision: str, split: str = "test", token: str | None = None
) -> Any:
    """Load one split of a dataset from the Hugging Face Hub.

    Returns a ``datasets.Dataset`` whose ``audio`` column decodes to
    :data:`SAMPLING_RATE` Hz. ``revision`` must be a commit hash or a tag,
    so results can be reproduced. Decoding audio also needs the audio
    support of ``datasets`` (``datasets[audio]``).

    Raises :class:`ValueError` for a moving revision such as ``main``, and
    :class:`ImportError` if the ``hub`` extra is not installed.
    """
    require_pinned_revision(revision)
    try:
        import datasets
    except ImportError as error:
        raise ImportError(
            "loading from the Hugging Face Hub needs the 'hub' extra: "
            "uv sync --extra hub, or pip install 'thai-codeswitch-asr[hub]'"
        ) from error
    dataset = datasets.load_dataset(repo_id, revision=revision, split=split, token=token)
    return dataset.cast_column("audio", datasets.Audio(sampling_rate=SAMPLING_RATE))
