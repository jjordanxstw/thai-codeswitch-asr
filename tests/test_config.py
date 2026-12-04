from typing import Any

import pytest

from thai_codeswitch_asr.config import ConfigError, Options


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
