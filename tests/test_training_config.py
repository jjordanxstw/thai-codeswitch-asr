import copy
import re
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr.config import ConfigError
from thai_codeswitch_asr.metrics import DensityBucket
from thai_codeswitch_asr.training import (
    DataSource,
    LoraSettings,
    ModelSettings,
    load_train_config,
    parse_train_config,
)

COMMIT = "973afd24965f72e36ca33b3055d56a652f456b4d"
MINIMAL: dict[str, Any] = {
    "name": "lora-small",
    "model": {"base": "openai/whisper-small", "revision": COMMIT},
    "data": {"datasets": ["data/release"]},
    "training": {"max_steps": 100},
}


def config_with(**sections: dict[str, Any]) -> dict[str, Any]:
    table = copy.deepcopy(MINIMAL)
    for name, values in sections.items():
        table.setdefault(name, {}).update(values)
    return table


class TestParseTrainConfig:
    def test_defaults(self) -> None:
        config = parse_train_config(MINIMAL)
        assert config.model == ModelSettings("openai/whisper-small", COMMIT)
        assert config.lora == LoraSettings()
        assert config.sources == (DataSource(path="data/release"),)
        assert config.mix.synthetic_share == 0.0
        assert config.optimization.max_steps == 100
        assert config.optimization.batch_size == 8
        assert config.seed == 0

    def test_every_setting(self) -> None:
        config = parse_train_config(
            config_with(
                model={"language": "en", "device": "cuda:0", "dtype": "bfloat16"},
                lora={"r": 8, "alpha": 16, "dropout": 0.1, "target_modules": ["q_proj"]},
                data={
                    "datasets": ["a", {"repo": "user/thai-cs", "revision": "v0.1.0"}],
                    "synthetic_share": 0.25,
                    "density_weights": {"0%": 0.5, ">50%": 2},
                },
                training={
                    "batch_size": 4,
                    "gradient_accumulation": 2,
                    "learning_rate": 3e-4,
                    "weight_decay": 0.01,
                    "warmup_steps": 10,
                    "max_grad_norm": 0.5,
                    "eval_every": 20,
                    "save_every": 50,
                    "max_validation_utterances": 30,
                },
            )
        )
        assert config.model.dtype == "bfloat16"
        assert config.lora.target_modules == ("q_proj",)
        assert config.sources[1] == DataSource(repo_id="user/thai-cs", revision="v0.1.0")
        assert config.mix.density_weights[DensityBucket.HIGH] == 2.0
        assert config.mix.density_weights[DensityBucket.LOW] == 1.0
        assert config.optimization.gradient_accumulation == 2
        assert config.optimization.max_validation_utterances == 30

    def test_to_dict_round_trips_the_settings(self) -> None:
        settings = parse_train_config(MINIMAL).to_dict()
        assert settings["model"]["revision"] == COMMIT
        assert settings["data"]["datasets"] == [{"path": "data/release"}]
        assert settings["data"]["density_weights"][">50%"] == 1.0
        assert settings["lora"]["target_modules"] == ["q_proj", "v_proj"]
        hub = parse_train_config(
            config_with(data={"datasets": [{"repo": "u/d", "revision": "v1"}]})
        ).to_dict()
        assert hub["data"]["datasets"] == [{"repo": "u/d", "revision": "v1"}]

    @pytest.mark.parametrize(
        ("sections", "message"),
        [
            ({"model": {"revision": "main"}}, r"\[model\]: revision 'main' can change"),
            ({"model": {"device": "gpu"}}, "'device' must be cpu"),
            ({"model": {"dtype": "float16"}}, "'dtype' must be one of float32, bfloat16"),
            ({"lora": {"r": 0}}, "'r' must be at least 1"),
            ({"lora": {"dropout": 0.95}}, "'dropout' must be at most 0.9"),
            ({"data": {"datasets": []}}, "'datasets' must list one or more"),
            ({"data": {"datasets": [3]}}, r"datasets\[0\]: must be a folder or a table"),
            ({"data": {"datasets": [{"repo": "u/d", "revision": "main"}]}}, "can change over time"),
            ({"data": {"synthetic_share": 1.5}}, "'synthetic_share' must be at most 1"),
            ({"data": {"density_weights": {"high": 1}}}, "unknown bucket 'high'; use 0%"),
            ({"data": {"density_weights": {"0%": -1}}}, "'0%' must be at least 0"),
            (
                {"data": {"density_weights": dict.fromkeys(["0%", "1-20%", "21-50%", ">50%"], 0)}},
                r"\[data\]: at least one density weight must be positive",
            ),
            ({"training": {"max_steps": 0}}, "'max_steps' must be at least 1"),
            ({"training": {"learning_rate": 0}}, "'learning_rate' must be greater than 0"),
            ({"training": {"warmup_steps": 100}}, "'warmup_steps' must be less than 'max_steps'"),
            ({"training": {"epochs": 3}}, "unknown option 'epochs'"),
        ],
    )
    def test_rejects_invalid_settings(self, sections: dict[str, Any], message: str) -> None:
        with pytest.raises(ConfigError, match=message):
            parse_train_config(config_with(**sections))

    def test_requires_the_main_sections(self) -> None:
        for section in ("model", "data", "training"):
            table = copy.deepcopy(MINIMAL)
            del table[section]
            with pytest.raises(ConfigError, match=f"'{section}' is required"):
                parse_train_config(table)


class TestLoadTrainConfig:
    def test_records_path_and_hash(self, tmp_path: Path) -> None:
        path = tmp_path / "t.toml"
        path.write_bytes(
            b'name = "t"\n[model]\nbase = "m"\nrevision = "v1"\n[data]\ndatasets = ["d"]\n'
            b"[training]\nmax_steps = 1\n"
        )
        config = load_train_config(path)
        assert config.path == path
        assert config.sha256 is not None
        assert re.fullmatch(r"[0-9a-f]{64}", config.sha256)

    def test_invalid_toml(self, tmp_path: Path) -> None:
        path = tmp_path / "t.toml"
        path.write_text("name =", encoding="utf-8")
        with pytest.raises(ConfigError, match="not a valid UTF-8 TOML file"):
            load_train_config(path)

    def test_invalid_settings_name_the_file(self, tmp_path: Path) -> None:
        path = tmp_path / "t.toml"
        path.write_text('name = "t"\n', encoding="utf-8")
        with pytest.raises(ConfigError, match=r"t\.toml: config: 'model' is required"):
            load_train_config(path)
