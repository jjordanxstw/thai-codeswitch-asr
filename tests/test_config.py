import hashlib
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr.config import (
    ConfigError,
    Options,
    RunConfig,
    check_name,
    load_run_config,
    parse_run_config,
)


def options(**table: Any) -> Options:
    return Options(table, "[backend]")


class TestString:
    def test_returns_the_value(self) -> None:
        assert options(model="openai/whisper-small").string("model") == "openai/whisper-small"

    def test_default_when_absent(self) -> None:
        assert options().string("language", default="th") == "th"

    def test_required_without_default(self) -> None:
        with pytest.raises(ConfigError, match=r"^\[backend\]: 'model' is required$"):
            options().string("model")

    @pytest.mark.parametrize("value", ["", "  ", 3, ["a"]])
    def test_rejects_empty_or_other_types(self, value: object) -> None:
        with pytest.raises(ConfigError, match="'model' must be a non-empty string"):
            options(model=value).string("model", default="x")


class TestOptionalString:
    def test_absent_is_none(self) -> None:
        reader = options()
        assert reader.optional_string("adapter") is None
        reader.finish()

    def test_returns_the_value(self) -> None:
        assert options(adapter="out/a").optional_string("adapter") == "out/a"

    def test_rejects_empty_strings(self) -> None:
        with pytest.raises(ConfigError, match="'adapter' must be a non-empty string"):
            options(adapter="").optional_string("adapter")


class TestChoice:
    def test_accepts_a_listed_value(self) -> None:
        assert options(dtype="float16").choice("dtype", ["float32", "float16"], default="float32")

    def test_default_when_absent(self) -> None:
        assert options().choice("dtype", ["float32"], default="float32") == "float32"

    def test_rejects_other_values(self) -> None:
        with pytest.raises(ConfigError, match="'dtype' must be one of float32, float16"):
            options(dtype="int8").choice("dtype", ["float32", "float16"], default="float32")


class TestInteger:
    def test_returns_the_value(self) -> None:
        assert options(num_beams=5).integer("num_beams", default=1, minimum=1) == 5

    def test_default_when_absent(self) -> None:
        assert options().integer("num_beams", default=1) == 1

    def test_required_without_default(self) -> None:
        with pytest.raises(ConfigError, match="'seed' is required"):
            options().integer("seed")

    @pytest.mark.parametrize("value", [True, 1.0, "1"])
    def test_rejects_other_types(self, value: object) -> None:
        with pytest.raises(ConfigError, match="'num_beams' must be an integer"):
            options(num_beams=value).integer("num_beams", default=1)

    def test_enforces_the_minimum(self) -> None:
        with pytest.raises(ConfigError, match="'num_beams' must be at least 1"):
            options(num_beams=0).integer("num_beams", default=1, minimum=1)

    def test_enforces_the_maximum(self) -> None:
        assert options(pitch=99).integer("pitch", default=50, maximum=99) == 99
        with pytest.raises(ConfigError, match="'pitch' must be at most 99"):
            options(pitch=100).integer("pitch", default=50, maximum=99)

    def test_negative_values_without_minimum(self) -> None:
        assert options(offset=-3).integer("offset", default=0) == -3


class TestOptionalInteger:
    def test_absent_is_none(self) -> None:
        assert options().optional_integer("max_new_tokens", minimum=1) is None

    def test_returns_the_value(self) -> None:
        assert options(max_new_tokens=64).optional_integer("max_new_tokens", minimum=1) == 64

    def test_enforces_the_minimum(self) -> None:
        with pytest.raises(ConfigError, match="must be at least 1"):
            options(max_new_tokens=0).optional_integer("max_new_tokens", minimum=1)


class TestTables:
    def test_returns_the_tables(self) -> None:
        assert options(speakers=[{"a": 1}, {}]).tables("speakers") == [{"a": 1}, {}]

    @pytest.mark.parametrize("value", [None, [], [{"a": 1}, "x"], {"a": 1}])
    def test_needs_one_or_more_tables(self, value: object) -> None:
        with pytest.raises(
            ConfigError, match=r"'speakers' must be one or more \[\[speakers\]\] tables"
        ):
            options(speakers=value).tables("speakers")


class TestNumber:
    def test_accepts_integers_and_floats(self) -> None:
        assert options(lr=1).number("lr") == 1.0
        assert options(lr=1e-4).number("lr") == 1e-4

    def test_default_when_absent(self) -> None:
        assert options().number("lr", default=0.5) == 0.5

    @pytest.mark.parametrize("value", [None, True, "1e-4"])
    def test_rejects_other_types(self, value: object) -> None:
        with pytest.raises(ConfigError, match=r"'lr' (is required|must be a number)"):
            options(lr=value).number("lr")

    @pytest.mark.parametrize(
        ("value", "bounds", "message"),
        [
            (-0.1, {"minimum": 0.0}, "must be at least 0"),
            (1.5, {"maximum": 1.0}, "must be at most 1"),
            (0.0, {"greater_than": 0.0}, "must be greater than 0"),
        ],
    )
    def test_enforces_bounds(self, value: float, bounds: dict[str, float], message: str) -> None:
        with pytest.raises(ConfigError, match=message):
            options(lr=value).number("lr", **bounds)


class TestStrings:
    def test_returns_the_list(self) -> None:
        assert options(m=["q_proj", "v_proj"]).strings("m", default=()) == ["q_proj", "v_proj"]

    def test_default_when_absent(self) -> None:
        assert options().strings("m", default=("q_proj",)) == ["q_proj"]

    @pytest.mark.parametrize("value", [[], "q_proj", ["q_proj", ""], [1]])
    def test_rejects_other_values(self, value: object) -> None:
        with pytest.raises(ConfigError, match="'m' must be a list of non-empty strings"):
            options(m=value).strings("m", default=())


class TestRawAndOptionalTables:
    def test_raw_marks_the_key_as_read(self) -> None:
        reader = options(datasets=["a", {"repo": "b"}])
        assert reader.raw("datasets") == ["a", {"repo": "b"}]
        reader.finish()

    def test_optional_table(self) -> None:
        assert options().table("lora", required=False) == {}
        assert options(lora={"r": 4}).table("lora", required=False) == {"r": 4}


class TestCheckName:
    def test_rejects_bad_names(self) -> None:
        with pytest.raises(ConfigError, match="'name' must be 1-64"):
            check_name("Bad Name")


class TestFinish:
    def test_passes_when_every_key_was_read(self) -> None:
        reader = options(model="m", num_beams=2)
        reader.string("model")
        reader.integer("num_beams", default=1)
        reader.finish()

    def test_reading_an_absent_key_is_fine(self) -> None:
        reader = options()
        reader.optional_integer("max_new_tokens")
        reader.finish()

    def test_rejects_unknown_keys(self) -> None:
        reader = options(model="m", beams=2, langauge="th")
        reader.string("model")
        with pytest.raises(ConfigError, match=r"^\[backend\]: unknown option 'beams', 'langauge'$"):
            reader.finish()


class TestTable:
    def test_returns_a_table(self) -> None:
        assert options(backend={"type": "whisper"}).table("backend") == {"type": "whisper"}

    def test_required(self) -> None:
        with pytest.raises(ConfigError, match="'backend' is required"):
            options().table("backend")

    def test_rejects_other_types(self) -> None:
        with pytest.raises(ConfigError, match="'backend' must be a table"):
            options(backend="whisper").table("backend")


VALID = """\
# Baseline run
name = "whisper-small"
batch_size = 4
seed = 1

[backend]
type = "whisper"
model = "openai/whisper-small"
revision = "973afd24965f72e36ca33b3055d56a652f456b4d"
"""


class TestParseRunConfig:
    def test_defaults(self) -> None:
        config = parse_run_config({"name": "tiny", "backend": {"type": "whisper"}})
        assert config == RunConfig(name="tiny", backend={"type": "whisper"})
        assert (config.batch_size, config.seed, config.path, config.sha256) == (8, 0, None, None)

    def test_backend_table_is_read_only(self) -> None:
        config = parse_run_config({"name": "tiny", "backend": {"type": "whisper"}})
        with pytest.raises(TypeError):
            config.backend["type"] = "other"  # type: ignore[index]

    def test_to_dict(self) -> None:
        config = parse_run_config(
            {"name": "tiny", "batch_size": 2, "seed": 3, "backend": {"type": "whisper"}}
        )
        assert config.to_dict() == {
            "name": "tiny",
            "batch_size": 2,
            "seed": 3,
            "backend": {"type": "whisper"},
        }

    @pytest.mark.parametrize("name", ["Whisper", "-x", "a b", "x" * 65, "ไทย"])
    def test_rejects_bad_names(self, name: str) -> None:
        with pytest.raises(ConfigError, match="'name' must be 1-64 lower-case letters"):
            parse_run_config({"name": name, "backend": {}})

    def test_accepts_dots_and_dashes(self) -> None:
        assert parse_run_config({"name": "whisper-large-v3.1_b", "backend": {}}).name

    def test_rejects_zero_batch_size_and_negative_seed(self) -> None:
        with pytest.raises(ConfigError, match="'batch_size' must be at least 1"):
            parse_run_config({"name": "x", "batch_size": 0, "backend": {}})
        with pytest.raises(ConfigError, match="'seed' must be at least 0"):
            parse_run_config({"name": "x", "seed": -1, "backend": {}})

    def test_rejects_unknown_keys(self) -> None:
        with pytest.raises(ConfigError, match=r"^config: unknown option 'batchsize'$"):
            parse_run_config({"name": "x", "batchsize": 2, "backend": {}})


class TestLoadRunConfig:
    def test_reads_a_file_and_records_its_hash(self, tmp_path: Path) -> None:
        path = tmp_path / "whisper-small.toml"
        path.write_bytes(VALID.encode())
        config = load_run_config(path)
        assert config.name == "whisper-small"
        assert (config.batch_size, config.seed) == (4, 1)
        assert config.backend["model"] == "openai/whisper-small"
        assert config.path == path
        assert config.sha256 == hashlib.sha256(VALID.encode()).hexdigest()

    def test_invalid_toml(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.toml"
        path.write_text('name = "x\n', encoding="utf-8")
        with pytest.raises(ConfigError, match=r"broken\.toml: not a valid UTF-8 TOML file"):
            load_run_config(path)

    def test_not_utf8(self, tmp_path: Path) -> None:
        path = tmp_path / "latin1.toml"
        path.write_bytes('name = "caf\N{LATIN SMALL LETTER E WITH ACUTE}"'.encode("latin-1"))
        with pytest.raises(ConfigError, match="not a valid UTF-8 TOML file"):
            load_run_config(path)

    def test_invalid_settings_name_the_file(self, tmp_path: Path) -> None:
        path = tmp_path / "run.toml"
        path.write_text('name = "x"\n', encoding="utf-8")
        with pytest.raises(ConfigError, match=r"run\.toml: config: 'backend' is required"):
            load_run_config(path)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_run_config(tmp_path / "absent.toml")
