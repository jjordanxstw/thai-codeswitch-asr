import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr.loader import (
    SAMPLING_RATE,
    DatasetError,
    download_release,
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


COMMIT = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture
def fake_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """A fake huggingface_hub that copies matching files from a "remote" folder."""
    remote = tmp_path / "remote"
    cache = tmp_path / "cache" / "datasets--user--thai-cs" / "snapshots" / COMMIT
    calls: list[dict[str, Any]] = []

    def snapshot_download(repo_id: str, **kwargs: Any) -> str:
        calls.append({"repo_id": repo_id, **kwargs})
        for pattern in kwargs["allow_patterns"]:
            source = remote / pattern
            if source.exists():
                target = cache / pattern
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read_bytes())
        cache.mkdir(parents=True, exist_ok=True)
        return str(cache)

    module = types.ModuleType("huggingface_hub")
    module.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return types.SimpleNamespace(remote=remote, cache=cache, calls=calls)


class TestDownloadRelease:
    def test_downloads_the_manifest_then_the_audio_of_one_split(
        self, fake_hub: types.SimpleNamespace
    ) -> None:
        records = [record(1, "test", "spk_aaaa"), record(2, "train", "spk_bbbb")]
        write_release(fake_hub.remote, records, ["spk_aaaa", "spk_bbbb"])
        dataset, commit = download_release(
            "user/thai-cs", revision="v0.1.0", split=Split.TEST, token="t"
        )
        assert commit == COMMIT
        assert dataset.root == fake_hub.cache
        assert [utterance.id for utterance in dataset.utterances] == ["utt_0001"]
        assert fake_hub.calls == [
            {
                "repo_id": "user/thai-cs",
                "repo_type": "dataset",
                "revision": "v0.1.0",
                "allow_patterns": ["manifest.jsonl", "speakers.jsonl"],
                "token": "t",
            },
            {
                "repo_id": "user/thai-cs",
                "repo_type": "dataset",
                "revision": COMMIT,
                "allow_patterns": ["audio/spk_aaaa/utt_0001.flac"],
                "token": "t",
            },
        ]

    def test_every_split_by_default(self, fake_hub: types.SimpleNamespace) -> None:
        records = [record(2, "train", "spk_bbbb"), record(1, "test", "spk_aaaa")]
        write_release(fake_hub.remote, records, None)
        dataset, _ = download_release("user/thai-cs", revision=COMMIT)
        assert len(dataset.utterances) == 2
        assert fake_hub.calls[1]["allow_patterns"] == [
            "audio/spk_aaaa/utt_0001.flac",
            "audio/spk_bbbb/utt_0002.flac",
        ]

    def test_empty_split_downloads_no_audio(self, fake_hub: types.SimpleNamespace) -> None:
        write_release(fake_hub.remote, [record(1, "train", "spk_aaaa")], None)
        dataset, _ = download_release("user/thai-cs", revision=COMMIT, split=Split.TEST)
        assert dataset.utterances == ()
        assert len(fake_hub.calls) == 1

    def test_invalid_release_downloads_no_audio(self, fake_hub: types.SimpleNamespace) -> None:
        records = [record(1, "test", "spk_aaaa"), record(2, "train", "spk_aaaa")]
        write_release(fake_hub.remote, records, None)
        with pytest.raises(DatasetError, match="several splits"):
            download_release("user/thai-cs", revision=COMMIT)
        assert len(fake_hub.calls) == 1

    def test_missing_manifest(self, fake_hub: types.SimpleNamespace) -> None:
        with pytest.raises(FileNotFoundError):
            download_release("user/thai-cs", revision=COMMIT)

    def test_rejects_moving_revisions(self, fake_hub: types.SimpleNamespace) -> None:
        with pytest.raises(ValueError, match="can change over time"):
            download_release("user/thai-cs", revision="main")
        assert fake_hub.calls == []

    def test_explains_how_to_install_the_extra(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "huggingface_hub", None)
        with pytest.raises(ImportError, match="needs the 'hub' or 'asr' extra"):
            download_release("user/thai-cs", revision=COMMIT)
