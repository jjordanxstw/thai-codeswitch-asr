"""The GPU configs of benchmarks/public must stay copies of the baseline configs."""

from pathlib import Path

import pytest

from thai_codeswitch_asr.backends.whisper import WhisperOptions
from thai_codeswitch_asr.config import load_run_config

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "benchmarks" / "public" / "configs").glob("*.toml"))
# The extra run that detects the language instead of forcing Thai (None).
EXTRA: dict[str, tuple[str, str | None]] = {"whisper-large-v3-auto": ("whisper-large-v3", None)}


def test_every_baseline_has_a_gpu_copy() -> None:
    baselines = {path.stem for path in (ROOT / "configs" / "baselines").glob("*.toml")}
    copies = {path.stem for path in CONFIGS} - set(EXTRA)
    assert copies == baselines


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_copy_differs_from_its_baseline_only_in_device_dtype_and_batch(path: Path) -> None:
    config = load_run_config(path)
    baseline_name, language = EXTRA.get(path.stem, (path.stem, "th"))
    baseline = load_run_config(ROOT / "configs" / "baselines" / f"{baseline_name}.toml")
    assert config.name == path.stem
    assert config.seed == baseline.seed
    options = WhisperOptions.from_mapping(config.backend)
    expected = WhisperOptions.from_mapping(baseline.backend)
    assert (options.device, options.dtype) == ("cuda", "float16")
    assert options.language == language
    assert (options.model, options.revision, options.num_beams) == (
        expected.model,
        expected.revision,
        expected.num_beams,
    )
