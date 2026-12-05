"""Every evaluation config in configs/baselines/ must load and pin an exact model commit."""

import re
from pathlib import Path

import pytest

from thai_codeswitch_asr.backends.whisper import WhisperOptions
from thai_codeswitch_asr.config import load_run_config

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs" / "baselines").glob("*.toml"))


def test_configs_are_shipped() -> None:
    assert len(CONFIGS) >= 7


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_config_is_valid_and_reproducible(path: Path) -> None:
    config = load_run_config(path)
    assert config.name == path.stem
    options = WhisperOptions.from_mapping(config.backend)
    assert re.fullmatch(r"[0-9a-f]{40}", options.revision), "pin a full commit hash"
    assert (options.device, options.dtype) == ("cpu", "float32")
    assert options.language == "th"


def test_run_names_are_unique() -> None:
    names = [load_run_config(path).name for path in CONFIGS]
    assert len(names) == len(set(names))
