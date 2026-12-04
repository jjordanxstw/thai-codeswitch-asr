import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr.loader import (
    SAMPLING_RATE,
    DatasetError,
    load_from_hub,
    load_local,
    require_pinned_revision,
)
from thai_codeswitch_asr.manifest import Split


def record(index: int, split: str, speaker: str) -> dict[str, Any]:
    return {
        "id": f"utt_{index:04d}",
        "audio": f"audio/{speaker}/utt_{index:04d}.flac",
        "text": "เดี๋ยว deploy ก่อน",
        "speaker_id": speaker,
        "split": split,
        "source": "spontaneous",
    }


def write_release(root: Path, records: list[dict[str, Any]], speakers: list[str] | None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(item, ensure_ascii=False) for item in records]
    (root / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if speakers is not None:
        speaker_lines = [json.dumps({"speaker_id": speaker}) for speaker in speakers]
        (root / "speakers.jsonl").write_text("\n".join(speaker_lines) + "\n", encoding="utf-8")
    return root


class TestLoadLocal:
    def test_loads_every_split(self, tmp_path: Path) -> None:
        records = [record(1, "test", "spk_aaaa"), record(2, "train", "spk_bbbb")]
        dataset = load_local(write_release(tmp_path, records, ["spk_aaaa", "spk_bbbb"]))
        assert [utterance.id for utterance in dataset.utterances] == ["utt_0001", "utt_0002"]

    def test_filters_one_split(self, tmp_path: Path) -> None:
        records = [record(1, "test", "spk_aaaa"), record(2, "train", "spk_bbbb")]
        dataset = load_local(write_release(tmp_path, records, None), split=Split.TEST)
        assert [utterance.id for utterance in dataset.utterances] == ["utt_0001"]

    def test_resolves_audio_paths_and_references(self, tmp_path: Path) -> None:
        dataset = load_local(write_release(tmp_path, [record(1, "test", "spk_aaaa")], None))
        utterance = dataset.utterances[0]
        assert dataset.audio_path(utterance) == tmp_path / "audio" / "spk_aaaa" / "utt_0001.flac"
        assert dataset.references() == {"utt_0001": "เดี๋ยว deploy ก่อน"}

    def test_checks_the_speakers_file_when_present(self, tmp_path: Path) -> None:
        root = write_release(tmp_path, [record(1, "test", "spk_aaaa")], ["spk_bbbb"])
        with pytest.raises(DatasetError, match="speaker 'spk_aaaa' is not listed"):
            load_local(root)

    def test_rejects_an_invalid_release(self, tmp_path: Path) -> None:
        records = [record(1, "test", "spk_aaaa"), record(2, "train", "spk_aaaa")]
        with pytest.raises(DatasetError) as error_info:
            load_local(write_release(tmp_path, records, None))
        assert len(error_info.value.issues) == 1
        assert "several splits" in str(error_info.value)

    def test_long_issue_lists_are_shortened(self, tmp_path: Path) -> None:
        records = [{**record(index, "test", "spk_aaaa"), "split": "x"} for index in range(12)]
        with pytest.raises(DatasetError) as error_info:
            load_local(write_release(tmp_path, records, None))
        assert str(error_info.value).endswith("... and 2 more")

    def test_missing_manifest(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_local(tmp_path)


class FakeDataset:
    def __init__(self) -> None:
        self.cast: tuple[str, Any] | None = None

    def cast_column(self, column: str, feature: Any) -> "FakeDataset":
        self.cast = (column, feature)
        return self


@pytest.fixture
def fake_datasets(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    calls: list[dict[str, Any]] = []
    dataset = FakeDataset()

    def load_dataset(repo_id: str, **kwargs: Any) -> FakeDataset:
        calls.append({"repo_id": repo_id, **kwargs})
        return dataset

    module = types.ModuleType("datasets")
    module.load_dataset = load_dataset  # type: ignore[attr-defined]
    module.Audio = lambda sampling_rate: ("Audio", sampling_rate)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", module)
    return types.SimpleNamespace(calls=calls, dataset=dataset)


class TestLoadFromHub:
    def test_loads_an_exact_revision_and_decodes_at_16_khz(
        self, fake_datasets: types.SimpleNamespace
    ) -> None:
        result = load_from_hub("user/thai-cs", revision="v0.1.0", split="test", token="t")
        assert fake_datasets.calls == [
            {"repo_id": "user/thai-cs", "revision": "v0.1.0", "split": "test", "token": "t"}
        ]
        assert result is fake_datasets.dataset
        assert fake_datasets.dataset.cast == ("audio", ("Audio", SAMPLING_RATE))

    @pytest.mark.parametrize("revision", ["main", "Main ", "master", "latest", ""])
    def test_rejects_moving_revisions(
        self, fake_datasets: types.SimpleNamespace, revision: str
    ) -> None:
        with pytest.raises(ValueError, match="pass a commit hash or a tag"):
            load_from_hub("user/thai-cs", revision=revision)
        assert fake_datasets.calls == []

    def test_explains_how_to_install_the_extra(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "datasets", None)
        with pytest.raises(ImportError, match="needs the 'hub' extra"):
            load_from_hub("user/thai-cs", revision="0123abc")


class TestRequirePinnedRevision:
    @pytest.mark.parametrize(
        "revision", ["v0.1.0", "0123abc", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"]
    )
    def test_accepts_tags_and_commit_hashes(self, revision: str) -> None:
        assert require_pinned_revision(revision) == revision

    @pytest.mark.parametrize("revision", ["main", " MASTER", "latest", " "])
    def test_rejects_moving_names(self, revision: str) -> None:
        with pytest.raises(ValueError, match="can change over time"):
            require_pinned_revision(revision)
