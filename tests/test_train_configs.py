"""The ablation configs in configs/train/ must be valid and differ only in their data mix."""

import re
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr.training import TrainConfig, load_train_config

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs" / "train").glob("*.toml"))


def load(path: Path) -> TrainConfig:
    return load_train_config(path)


def without_data(config: TrainConfig) -> dict[str, Any]:
    settings = config.to_dict()
    del settings["name"], settings["data"]
    return settings


def test_ablations_are_shipped() -> None:
    assert len(CONFIGS) >= 5


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_config_is_valid_and_pinned(path: Path) -> None:
    config = load(path)
    assert config.name == path.stem
    assert re.fullmatch(r"[0-9a-f]{40}", config.model.revision)


def test_only_the_data_mix_changes() -> None:
    configs = [load(path) for path in CONFIGS]
    first = without_data(configs[0])
    assert all(without_data(config) == first for config in configs[1:])


def test_the_mixes_are_all_different() -> None:
    mixes = {repr(load(path).mix.to_dict()) for path in CONFIGS}
    assert len(mixes) == len(CONFIGS)


def test_real_only_runs_do_not_need_synthetic_speech() -> None:
    for config in map(load, CONFIGS):
        if config.mix.synthetic_share == 0:
            assert all("synthetic" not in str(source.path) for source in config.sources)
        else:
            assert any("synthetic" in str(source.path) for source in config.sources)
