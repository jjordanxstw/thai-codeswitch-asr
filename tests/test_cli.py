import hashlib
import json
import runpy
import shutil
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from thai_codeswitch_asr import __version__, finetune
from thai_codeswitch_asr.backends import BACKENDS
from thai_codeswitch_asr.cli import main
from thai_codeswitch_asr.tts import TTS_BACKENDS

REFERENCES = [
    {"id": "u1", "text": "เดี๋ยว Deploy ขึ้น Production ก่อน", "speaker": "spk_1"},
    {"id": "u2", "text": "ประชุม ๙ โมง"},
    {"id": "u3", "text": "review PR แล้ว merge"},
]
HYPOTHESES = [
    {"id": "u3", "text": "รีวิว pr แล้ว merge"},
    {"id": "u1", "text": "เดี๋ยวดีพลอยขึ้น production ก่อน"},
    {"id": "u2", "text": "ประชุม 9 โมง"},
]


def write_jsonl(path: Path, records: list[dict[str, str]]) -> Path:
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    return (
        write_jsonl(tmp_path / "refs.jsonl", REFERENCES),
        write_jsonl(tmp_path / "hyps.jsonl", HYPOTHESES),
    )


class TestScore:
    def test_prints_a_summary(
        self, files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["score", *map(str, files)]) == 0
        output = capsys.readouterr().out
        assert "utterances: 3 (missing hypotheses: 0)" in output
        assert "MER: " in output
        assert "English-term recall: 60.00%" in output  # 3 of 5 terms

    def test_writes_json_results(self, files: tuple[Path, Path], tmp_path: Path) -> None:
        references, hypotheses = files
        output = tmp_path / "out" / "results.json"
        assert main(["score", str(references), str(hypotheses), "--json", str(output)]) == 0
        document = json.loads(output.read_text(encoding="utf-8"))
        metadata = document["metadata"]
        assert metadata["version"] == __version__
        assert metadata["references"]["path"] == references.as_posix()
        assert (
            metadata["references"]["sha256"] == hashlib.sha256(references.read_bytes()).hexdigest()
        )
        assert metadata["missing_hypotheses"] == 0
        assert [item["id"] for item in document["utterances"]] == ["u1", "u2", "u3"]
        assert document["utterances"][1]["mer"]["rate"] == 0.0
        assert document["overall"]["utterances"] == 3

    def test_json_keeps_thai_readable(self, files: tuple[Path, Path], tmp_path: Path) -> None:
        output = tmp_path / "results.json"
        main(["score", *map(str, files), "--json", str(output)])
        assert "ประชุม" in output.read_text(encoding="utf-8")

    def test_writes_markdown_report(self, files: tuple[Path, Path], tmp_path: Path) -> None:
        output = tmp_path / "reports" / "report.md"
        assert main(["score", *map(str, files), "--markdown", str(output), "--top", "1"]) == 0
        report = output.read_text(encoding="utf-8")
        assert report.startswith("# Evaluation report\n")
        assert f"thai-codeswitch-asr {__version__}" in report
        assert "## Highest MER (top 1)" in report
        assert b"\r\n" not in output.read_bytes()

    def test_missing_hypothesis_fails_by_default(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        references = write_jsonl(tmp_path / "refs.jsonl", REFERENCES)
        hypotheses = write_jsonl(tmp_path / "hyps.jsonl", HYPOTHESES[:2])
        assert main(["score", str(references), str(hypotheses)]) == 1
        error = capsys.readouterr().err
        assert "references with no hypothesis: 1 (first: 'u2')" in error
        assert "--allow-missing" in error

    def test_allow_missing_scores_missing_as_empty(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        references = write_jsonl(tmp_path / "refs.jsonl", REFERENCES)
        hypotheses = write_jsonl(tmp_path / "hyps.jsonl", HYPOTHESES[:2])
        output = tmp_path / "results.json"
        arguments = ["score", str(references), str(hypotheses), "--allow-missing"]
        assert main([*arguments, "--json", str(output)]) == 0
        assert "missing hypotheses: 1" in capsys.readouterr().out
        document = json.loads(output.read_text(encoding="utf-8"))
        missing = document["utterances"][1]
        assert missing["hypothesis"] == ""
        assert missing["mer"]["deletions"] == missing["mer"]["reference_length"]

    def test_extra_hypothesis_fails(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        references = write_jsonl(tmp_path / "refs.jsonl", REFERENCES[:1])
        hypotheses = write_jsonl(tmp_path / "hyps.jsonl", HYPOTHESES)
        assert main(["score", str(references), str(hypotheses), "--allow-missing"]) == 1
        assert "hypotheses with no reference: 2 (first: 'u3')" in capsys.readouterr().err

    def test_reports_malformed_input(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        references = write_jsonl(tmp_path / "refs.jsonl", REFERENCES)
        hypotheses = tmp_path / "hyps.jsonl"
        hypotheses.write_text('{"id": "u1", "text": "ok"}\nnot json\n', encoding="utf-8")
        assert main(["score", str(references), str(hypotheses)]) == 1
        assert "hyps.jsonl:2: invalid JSON" in capsys.readouterr().err

    def test_reports_missing_file(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        references = write_jsonl(tmp_path / "refs.jsonl", REFERENCES)
        assert main(["score", str(references), str(tmp_path / "absent.jsonl")]) == 1
        assert "thai-codeswitch-asr: error:" in capsys.readouterr().err

    def test_rejects_negative_top(
        self, files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["score", *map(str, files), "--top", "-1"]) == 1
        assert "--top must not be negative" in capsys.readouterr().err

    def test_custom_field_names(self, tmp_path: Path) -> None:
        references = write_jsonl(tmp_path / "refs.jsonl", [{"key": "a", "sentence": "ไป"}])
        hypotheses = write_jsonl(tmp_path / "hyps.jsonl", [{"key": "a", "sentence": "ไป"}])
        arguments = ["score", str(references), str(hypotheses)]
        assert main([*arguments, "--id-field", "key", "--text-field", "sentence"]) == 0


class TestArguments:
    def test_version(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main(["--version"])
        assert exit_info.value.code == 0
        assert capsys.readouterr().out.strip() == f"thai-codeswitch-asr {__version__}"

    def test_command_is_required(self) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main([])
        assert exit_info.value.code == 2

    def test_runs_as_a_module(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["thai_codeswitch_asr", "--version"])
        with pytest.raises(SystemExit) as exit_info:
            runpy.run_module("thai_codeswitch_asr", run_name="__main__")
        assert exit_info.value.code == 0
        assert __version__ in capsys.readouterr().out


def manifest_record(index: int, split: str, speaker: str, **extra: object) -> dict[str, object]:
    return {
        "id": f"utt_{index:04d}",
        "audio": f"audio/{speaker}/utt_{index:04d}.flac",
        "text": "เดี๋ยว deploy ก่อน" if index % 2 else "ไปกินข้าว",
        "speaker_id": speaker,
        "split": split,
        "source": "spontaneous",
        **extra,
    }


class TestValidateDataset:
    def test_valid_dataset_prints_a_summary(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        records = [
            manifest_record(1, "test", "spk_aaaa", duration_seconds=1800),
            manifest_record(2, "test", "spk_aaaa", duration_seconds=1800),
            manifest_record(3, "train", "spk_bbbb"),
        ]
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        speakers = tmp_path / "speakers.jsonl"
        speakers.write_text('{"speaker_id": "spk_aaaa"}\n{"speaker_id": "spk_bbbb"}\n')
        arguments = ["validate-dataset", str(manifest), "--speakers", str(speakers)]
        assert main(arguments) == 0
        output = capsys.readouterr().out.splitlines()
        assert output[0] == f"{manifest.as_posix()}: valid"
        assert output[1] == (
            "train: 1 utterances, 1 speakers, duration unknown; "
            "English density: 0% 0, 1-20% 0, 21-50% 1, >50% 0"
        )
        assert output[2] == (
            "test: 2 utterances, 1 speakers, 1.00 h; "
            "English density: 0% 1, 1-20% 0, 21-50% 1, >50% 0"
        )

    def test_partly_known_durations_are_flagged(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        records = [
            manifest_record(1, "test", "spk_aaaa", duration_seconds=36),
            manifest_record(2, "test", "spk_aaaa"),
        ]
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        assert main(["validate-dataset", str(manifest)]) == 0
        assert "0.01 h (1 without duration)" in capsys.readouterr().out

    def test_invalid_dataset_lists_problems(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        records = [
            manifest_record(1, "test", "spk_aaaa"),
            manifest_record(2, "train", "spk_aaaa", source="synthetic"),
            manifest_record(3, "test", "spk_bbbb", source="synthetic"),
        ]
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        assert main(["validate-dataset", str(manifest)]) == 1
        error = capsys.readouterr().err
        assert "manifest.jsonl:3: synthetic speech is only allowed in the train split" in error
        assert "speaker 'spk_aaaa' is in several splits: test, train" in error
        assert "error: 2 problems found" in error

    def test_missing_manifest(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["validate-dataset", str(tmp_path / "absent.jsonl")]) == 1
        assert "error:" in capsys.readouterr().err


class TestCheckPrompts:
    def write_prompts(self, tmp_path: Path, texts: list[str]) -> Path:
        records = [{"id": f"p_{index}", "text": text} for index, text in enumerate(texts)]
        return write_jsonl(tmp_path / "prompts.jsonl", records)

    def test_clean_prompts(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        path = self.write_prompts(tmp_path, ["ไปกินข้าว", "review PR เลย"])
        assert main(["check-prompts", str(path), "--min-share", "0"]) == 0
        output = capsys.readouterr().out.splitlines()
        assert output == [
            f"{path.as_posix()}: 2 prompts",
            "English density: 0% 1, 1-20% 0, 21-50% 0, >50% 1",
        ]

    def test_problems_fail_the_check(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = self.write_prompts(tmp_path, ["ไปกินข้าว", "โทร 0812345678 นะ"])
        assert main(["check-prompts", str(path)]) == 1
        error = capsys.readouterr().err
        assert "possible personal information (phone number): '0812345678'" in error
        assert "English-density bucket >50% has 0 of 2 prompts" in error

    def test_convention_problems_fail_the_check(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = self.write_prompts(tmp_path, ["ไปกินข้าว", "[pause] review PR"])
        assert main(["check-prompts", str(path), "--min-share", "0"]) == 1
        assert "breaks the conventions (tag or brackets): '[pause]'" in capsys.readouterr().err

    @pytest.mark.parametrize("share", ["-0.1", "1.5"])
    def test_rejects_shares_outside_zero_to_one(
        self, tmp_path: Path, share: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = self.write_prompts(tmp_path, ["ไป"])
        assert main(["check-prompts", str(path), "--min-share", share]) == 1
        assert "--min-share must be between 0 and 1" in capsys.readouterr().err


class FakeFrames(list[list[float]]):
    def mean(self, **kwargs: Any) -> list[float]:
        return [row[0] for row in self]


class FakeBackend:
    def describe(self) -> dict[str, Any]:
        return {"type": "fake", "model": "fake/model", "revision": "v1"}

    def transcribe(self, clips: Sequence[Any]) -> list[str]:
        return [HYPOTHESES_BY_INDEX[int(clip.samples[0])] for clip in clips]


HYPOTHESES_BY_INDEX = ["เดี๋ยวดีพลอยขึ้น production ก่อน", "ประชุม 9 โมง", "ไปกินข้าว"]
RUN_CONFIG = 'name = "fake-run"\nbatch_size = 1\n\n[backend]\ntype = "fake"\n'


@pytest.fixture
def evaluation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """A release with two test utterances, a run config and fake audio libraries."""
    root = tmp_path / "release"
    records = [
        manifest_record(1, "test", "spk_aaaa", text="เดี๋ยว deploy ขึ้น production ก่อน"),
        manifest_record(2, "test", "spk_aaaa", text="ประชุม 9 โมง"),
        manifest_record(3, "train", "spk_bbbb"),
    ]
    for index, item in enumerate(records):
        audio = root / str(item["audio"])
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.write_text(str(index), encoding="utf-8")
    root.joinpath("manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    config = tmp_path / "fake-run.toml"
    config.write_text(RUN_CONFIG, encoding="utf-8")

    def read(path: Path, **kwargs: Any) -> tuple[FakeFrames, int]:
        index = float(path.read_text(encoding="utf-8"))
        return FakeFrames([[index]] * 16_000), 16_000

    soundfile = types.ModuleType("soundfile")
    soundfile.read = read  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "soundfile", soundfile)
    monkeypatch.setitem(sys.modules, "soxr", types.ModuleType("soxr"))
    monkeypatch.setitem(BACKENDS, "fake", lambda options, seed: FakeBackend())
    monkeypatch.chdir(tmp_path)
    return types.SimpleNamespace(root=root, config=config, tmp_path=tmp_path)


class TestEvaluate:
    def test_evaluates_a_local_release(
        self, evaluation: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        arguments = ["evaluate", str(evaluation.config), "--dataset", str(evaluation.root)]
        assert main(arguments) == 0
        captured = capsys.readouterr()
        output = captured.out.splitlines()
        assert output[0] == "fake-run: 2 utterances from the test split"
        assert output[1].startswith("MER: ")
        assert output[3] == "English-term recall: 50.00%"  # production, not deploy
        assert output[4].startswith("real-time factor: ")
        assert output[5] == "wrote hypotheses.jsonl, results.json and report.md to outputs/fake-run"
        assert captured.err.splitlines() == [
            "transcribed 1/2 utterances",
            "transcribed 2/2 utterances",
        ]
        results = evaluation.tmp_path / "outputs" / "fake-run" / "results.json"
        metadata = json.loads(results.read_text(encoding="utf-8"))["metadata"]
        assert metadata["dataset"]["source"] == "local"
        assert metadata["dataset"]["split"] == "test"
        assert metadata["config"]["path"] == evaluation.config.as_posix()

    def test_split_output_dir_and_limit(
        self, evaluation: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        output = evaluation.tmp_path / "custom"
        arguments = ["evaluate", str(evaluation.config), "--dataset", str(evaluation.root)]
        arguments += ["--split", "train", "--output-dir", str(output), "--limit", "1"]
        assert main(arguments) == 0
        assert "1 utterances from the train split" in capsys.readouterr().out
        lines = (output / "hypotheses.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["id"] for line in lines] == ["utt_0003"]

    def test_evaluates_a_hub_release(
        self,
        evaluation: types.SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        calls: list[dict[str, Any]] = []

        def snapshot_download(repo_id: str, **kwargs: Any) -> str:
            calls.append(kwargs)
            snapshot = evaluation.tmp_path / "cache" / ("c" * 40)
            if not snapshot.exists():
                shutil.copytree(evaluation.root, snapshot)
            return str(snapshot)

        hub = types.ModuleType("huggingface_hub")
        hub.snapshot_download = snapshot_download  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
        arguments = ["evaluate", str(evaluation.config), "--hub", "user/thai-cs"]
        assert main([*arguments, "--revision", "v0.1.0"]) == 0
        assert [call["revision"] for call in calls] == ["v0.1.0", "c" * 40]
        results = evaluation.tmp_path / "outputs" / "fake-run" / "results.json"
        dataset = json.loads(results.read_text(encoding="utf-8"))["metadata"]["dataset"]
        assert (dataset["source"], dataset["repo_id"], dataset["revision"], dataset["commit"]) == (
            "hub",
            "user/thai-cs",
            "v0.1.0",
            "c" * 40,
        )

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            (["--hub", "user/thai-cs"], "--revision is required with --hub"),
            (["--hub", "user/thai-cs", "--revision", "main"], "--revision: revision 'main'"),
            (["--dataset", "release", "--revision", "v1"], "--revision only applies to --hub"),
            (["--dataset", "release", "--limit", "0"], "--limit must be at least 1"),
        ],
    )
    def test_rejects_invalid_arguments(
        self,
        evaluation: types.SimpleNamespace,
        capsys: pytest.CaptureFixture[str],
        extra: list[str],
        message: str,
    ) -> None:
        assert main(["evaluate", str(evaluation.config), *extra]) == 1
        assert message in capsys.readouterr().err

    def test_needs_a_dataset_source(self, evaluation: types.SimpleNamespace) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main(["evaluate", str(evaluation.config)])
        assert exit_info.value.code == 2

    def test_reports_an_invalid_config(
        self, evaluation: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        evaluation.config.write_text('name = "Bad Name"\n[backend]\ntype = "fake"\n', "utf-8")
        assert main(["evaluate", str(evaluation.config), "--dataset", "release"]) == 1
        assert "'name' must be 1-64 lower-case letters" in capsys.readouterr().err

    def test_reports_an_unknown_backend(
        self, evaluation: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        evaluation.config.write_text('name = "x"\n[backend]\ntype = "nope"\n', "utf-8")
        assert main(["evaluate", str(evaluation.config), "--dataset", "release"]) == 1
        assert "'type' must be one of" in capsys.readouterr().err

    def test_reports_an_invalid_dataset(
        self, evaluation: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        manifest = evaluation.root / "manifest.jsonl"
        manifest.write_text('{"id": "x"}\n', encoding="utf-8")
        assert main(["evaluate", str(evaluation.config), "--dataset", "release"]) == 1
        assert "invalid dataset" in capsys.readouterr().err

    def test_reports_an_empty_split(
        self, evaluation: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        arguments = ["evaluate", str(evaluation.config), "--dataset", "release"]
        assert main([*arguments, "--split", "validation"]) == 1
        assert "no utterances to evaluate" in capsys.readouterr().err

    def test_reports_unreadable_audio(
        self, evaluation: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (evaluation.root / "audio" / "spk_aaaa" / "utt_0001.flac").unlink()
        assert main(["evaluate", str(evaluation.config), "--dataset", "release"]) == 1
        assert "no such audio file" in capsys.readouterr().err

    def test_explains_a_missing_extra(
        self,
        evaluation: types.SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setitem(sys.modules, "soundfile", None)
        assert main(["evaluate", str(evaluation.config), "--dataset", "release"]) == 1
        assert "needs the 'asr' extra" in capsys.readouterr().err


class TestReport:
    def results_files(self, tmp_path: Path) -> list[Path]:
        references = write_jsonl(tmp_path / "refs.jsonl", REFERENCES)
        paths = []
        for name, hypotheses in [("good", REFERENCES), ("bad", HYPOTHESES)]:
            hyps = write_jsonl(tmp_path / f"{name}-hyps.jsonl", hypotheses)
            path = tmp_path / name / "results.json"
            assert main(["score", str(references), str(hyps), "--json", str(path)]) == 0
            paths.append(path)
        return paths

    def test_prints_the_report(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        paths = self.results_files(tmp_path)
        capsys.readouterr()
        assert main(["report", *map(str, paths)]) == 0
        output = capsys.readouterr().out
        assert output.startswith("# Benchmark report\n\n2 runs.")
        assert "| good | n/a | 3 | 0.00% |" in output
        assert "### bad" in output

    def test_writes_the_report_to_a_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        paths = self.results_files(tmp_path)
        output = tmp_path / "reports" / "baselines.md"
        assert main(["report", *map(str, paths), "-o", str(output), "--top", "1"]) == 0
        assert f"wrote a report on 2 runs to {output.as_posix()}" in capsys.readouterr().out
        report = output.read_text(encoding="utf-8")
        assert "## Most missed English terms (top 1)" in report
        assert b"\r\n" not in output.read_bytes()

    def test_rejects_negative_top(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        paths = self.results_files(tmp_path)
        assert main(["report", str(paths[0]), "--top", "-1"]) == 1
        assert "--top must not be negative" in capsys.readouterr().err

    def test_sets_the_bootstrap_draws_and_seed(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        paths = self.results_files(tmp_path)
        capsys.readouterr()
        assert main(["report", *map(str, paths), "--resamples", "50", "--seed", "3"]) == 0
        output = capsys.readouterr().out
        assert "from 50 draws of utterances with replacement (seed 3)" in output
        assert "## Paired comparison" in output

    def test_resamples_utterances_when_asked(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        paths = self.results_files(tmp_path)
        capsys.readouterr()
        assert main(["report", *map(str, paths), "--resample-by", "utterance"]) == 0
        output = capsys.readouterr().out
        assert "(seed 0). Utterances are drawn one by one" in output

    def test_score_results_have_no_speakers_to_draw(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        paths = self.results_files(tmp_path)
        capsys.readouterr()
        assert main(["report", *map(str, paths)]) == 0
        assert "Some results files give no speaker" in capsys.readouterr().out

    def test_zero_resamples_leave_the_intervals_out(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        paths = self.results_files(tmp_path)
        capsys.readouterr()
        assert main(["report", *map(str, paths), "--resamples", "0"]) == 0
        assert "## Confidence intervals" not in capsys.readouterr().out

    def test_rejects_negative_resamples(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        paths = self.results_files(tmp_path)
        assert main(["report", str(paths[0]), "--resamples", "-1"]) == 1
        assert "--resamples must not be negative" in capsys.readouterr().err

    def test_reports_an_invalid_results_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "x.json"
        path.write_text('{"utterances": 3}', encoding="utf-8")
        assert main(["report", str(path)]) == 1
        assert "not a results file" in capsys.readouterr().err

    def test_needs_a_results_file(self) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main(["report"])
        assert exit_info.value.code == 2


class FakeTts:
    def describe(self) -> dict[str, Any]:
        return {"type": "fake", "voice": "th"}

    def check_speaker(self, options: Any) -> dict[str, Any]:
        return dict(options)

    def synthesize(self, text: str, speaker: Any) -> Any:
        return types.SimpleNamespace(
            samples=[0.0] * 16_000, sampling_rate=16_000, duration_seconds=1.0
        )


SYNTHESIS_CONFIG = (
    'name = "fake-tts"\nspeakers_per_prompt = 2\n\n[backend]\ntype = "fake"\n\n'
    "[[speakers]]\npitch = 40\n\n[[speakers]]\npitch = 60\n"
)


@pytest.fixture
def synthesis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    config = tmp_path / "fake-tts.toml"
    config.write_text(SYNTHESIS_CONFIG, encoding="utf-8")
    prompts = write_jsonl(
        tmp_path / "prompts.jsonl",
        [{"id": "p_1", "text": "เดี๋ยว deploy ก่อน"}, {"id": "p_2", "text": "ไปกินข้าว"}],
    )
    written: list[Path] = []

    def write(path: Path, samples: Any, rate: int, **kwargs: Any) -> None:
        written.append(path)
        path.write_bytes(b"flac")

    soundfile = types.ModuleType("soundfile")
    soundfile.write = write  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "soundfile", soundfile)
    monkeypatch.setitem(TTS_BACKENDS, "fake", lambda options: FakeTts())
    monkeypatch.chdir(tmp_path)
    return types.SimpleNamespace(config=config, prompts=prompts, written=written, tmp_path=tmp_path)


class TestSynthesize:
    def test_writes_a_training_release(
        self, synthesis: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["synthesize", str(synthesis.config), str(synthesis.prompts)]) == 0
        captured = capsys.readouterr()
        assert captured.out.splitlines() == [
            "fake-tts: 4 utterances, 2 speakers, 0.1 min of synthetic speech (train split)",
            "wrote the release to data/synthetic/fake-tts",
        ]
        assert captured.err.splitlines()[-1] == "synthesized 4/4"
        release = synthesis.tmp_path / "data" / "synthetic" / "fake-tts"
        assert main(["validate-dataset", str(release / "manifest.jsonl")]) == 0
        provenance = json.loads((release / "synthesis.json").read_text(encoding="utf-8"))
        assert provenance["prompts"]["prompts"] == 2
        assert len(synthesis.written) == 4

    def test_output_dir_and_limit(
        self, synthesis: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        output = synthesis.tmp_path / "custom"
        arguments = ["synthesize", str(synthesis.config), str(synthesis.prompts)]
        assert main([*arguments, "--output-dir", str(output), "--limit", "1"]) == 0
        assert "2 utterances" in capsys.readouterr().out
        lines = (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["prompt_id"] for line in lines] == ["p_1", "p_1"]

    def test_prompts_with_problems_are_refused(
        self, synthesis: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        write_jsonl(synthesis.prompts, [{"id": "p_1", "text": "โทร 0812345678 นะ"}])
        assert main(["synthesize", str(synthesis.config), str(synthesis.prompts)]) == 1
        error = capsys.readouterr().err
        assert "possible personal information (phone number)" in error
        assert "1 problems in the prompts; fix them first" in error
        assert synthesis.written == []

    def test_rejects_a_zero_limit(
        self, synthesis: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        arguments = ["synthesize", str(synthesis.config), str(synthesis.prompts), "--limit", "0"]
        assert main(arguments) == 1
        assert "--limit must be at least 1" in capsys.readouterr().err

    def test_reports_a_missing_engine(
        self,
        synthesis: types.SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        synthesis.config.write_text(
            'name = "x"\n[backend]\ntype = "espeak-ng"\nprogram = "no-such-espeak"\n'
            '[[speakers]]\nvariant = "m1"\n',
            encoding="utf-8",
        )
        monkeypatch.setattr(shutil, "which", lambda program: None)
        assert main(["synthesize", str(synthesis.config), str(synthesis.prompts)]) == 1
        assert "'no-such-espeak' was not found" in capsys.readouterr().err

    def test_reports_a_folder_that_is_not_empty(
        self, synthesis: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        output = synthesis.tmp_path / "taken"
        output.mkdir()
        (output / "x").write_text("x", encoding="utf-8")
        arguments = ["synthesize", str(synthesis.config), str(synthesis.prompts)]
        assert main([*arguments, "--output-dir", str(output)]) == 1
        assert "is not empty" in capsys.readouterr().err


class FakeTrainingEngine:
    """Stands in for WhisperLoraEngine; returns falling losses."""

    def __init__(self, config: Any) -> None:
        self.steps = 0

    def describe(self) -> dict[str, Any]:
        return {"type": "fake-lora"}

    def train_step(self, batches: Any) -> Any:
        from thai_codeswitch_asr.training import StepResult

        self.steps += 1
        return StepResult(loss=1.0 / self.steps, learning_rate=1e-4, grad_norm=0.1)

    def validation_loss(self, batches: Any) -> float:
        return 0.5

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)


@pytest.fixture
def training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    root = tmp_path / "release"
    records = [
        manifest_record(1, "train", "spk_aaaa"),
        manifest_record(2, "train", "spk_aaaa"),
        manifest_record(3, "validation", "spk_bbbb"),
    ]
    for item in records:
        audio = root / str(item["audio"])
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.write_bytes(b"audio")
    root.joinpath("manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    config = tmp_path / "lora-fake.toml"
    config.write_text(
        'name = "lora-fake"\n[model]\nbase = "openai/whisper-tiny"\nrevision = "v1"\n'
        '[data]\ndatasets = ["release"]\n[training]\nmax_steps = 3\nbatch_size = 1\n',
        encoding="utf-8",
    )

    def read(path: Path, **kwargs: Any) -> tuple[FakeFrames, int]:
        return FakeFrames([[0.0]] * 160), 16_000

    soundfile = types.ModuleType("soundfile")
    soundfile.read = read  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "soundfile", soundfile)
    monkeypatch.setitem(sys.modules, "soxr", types.ModuleType("soxr"))
    monkeypatch.setattr(finetune, "WhisperLoraEngine", FakeTrainingEngine)
    monkeypatch.chdir(tmp_path)
    return types.SimpleNamespace(config=config, tmp_path=tmp_path)


class TestTrain:
    def test_trains_and_writes_the_evaluate_hook(
        self, training: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["train", str(training.config)]) == 0
        captured = capsys.readouterr()
        assert captured.out.splitlines() == [
            "lora-fake: 3 steps, final training loss 0.3333",
            "best validation loss 0.5000 at step 3",
            "adapter: outputs/train/lora-fake/adapter",
            "score it: thai-codeswitch-asr evaluate outputs/train/lora-fake/evaluate.toml "
            "--dataset DIR",
        ]
        assert captured.err.splitlines()[0] == "lora-fake: 2 training and 1 validation utterances"
        assert captured.err.splitlines()[-1] == "step 3/3: training loss 0.3333"
        run = training.tmp_path / "outputs" / "train" / "lora-fake"
        assert json.loads((run / "run.json").read_text(encoding="utf-8"))["status"] == "completed"
        assert (run / "evaluate.toml").is_file()

    def test_output_dir_and_no_validation(
        self, training: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        manifest = training.tmp_path / "release" / "manifest.jsonl"
        lines = manifest.read_text(encoding="utf-8").splitlines()[:2]
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        output = training.tmp_path / "custom"
        assert main(["train", str(training.config), "--output-dir", str(output)]) == 0
        out = capsys.readouterr().out
        assert "best validation loss" not in out
        assert f"adapter: {output.as_posix()}/adapter" in out

    def test_refuses_a_folder_that_is_not_empty(
        self, training: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        output = training.tmp_path / "taken"
        output.mkdir()
        (output / "run.json").write_text("{}", encoding="utf-8")
        assert main(["train", str(training.config), "--output-dir", str(output)]) == 1
        assert "is not empty; choose a new folder" in capsys.readouterr().err

    def test_reports_a_mix_the_data_cannot_provide(
        self, training: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        text = training.config.read_text(encoding="utf-8")
        text = text.replace(
            'datasets = ["release"]', 'datasets = ["release"]\nsynthetic_share = 0.5'
        )
        training.config.write_text(text, encoding="utf-8")
        assert main(["train", str(training.config)]) == 1
        assert "needs synthetic speech" in capsys.readouterr().err

    def test_reports_an_invalid_config(
        self, training: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        training.config.write_text('name = "x"\n', encoding="utf-8")
        assert main(["train", str(training.config)]) == 1
        assert "'model' is required" in capsys.readouterr().err

    def test_reports_training_without_train_split(
        self, training: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        manifest = training.tmp_path / "release" / "manifest.jsonl"
        lines = manifest.read_text(encoding="utf-8").splitlines()[2:]
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        assert main(["train", str(training.config)]) == 1
        assert "no train-split utterances" in capsys.readouterr().err

    def test_progress_is_printed_about_a_hundred_times(
        self, training: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        text = training.config.read_text(encoding="utf-8").replace(
            "max_steps = 3", "max_steps = 200"
        )
        training.config.write_text(text, encoding="utf-8")
        assert main(["train", str(training.config)]) == 0
        steps = [line for line in capsys.readouterr().err.splitlines() if line.startswith("step ")]
        assert len(steps) == 100
        assert steps[0].startswith("step 2/200")


class TestTranscribe:
    @pytest.fixture
    def setup(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
        config = tmp_path / "run.toml"
        config.write_text('name = "fake-run"\nbatch_size = 2\n[backend]\ntype = "fake"\n', "utf-8")
        files = []
        for index in range(3):
            path = tmp_path / f"clip-{index}.flac"
            path.write_text(str(index), encoding="utf-8")
            files.append(path)
        batches: list[int] = []

        class Backend:
            def describe(self) -> dict[str, Any]:
                return {"type": "fake"}

            def transcribe(self, clips: Sequence[Any]) -> list[str]:
                batches.append(len(clips))
                return [HYPOTHESES_BY_INDEX[int(clip.samples[0])] for clip in clips]

        def read(path: Path, **kwargs: Any) -> tuple[FakeFrames, int]:
            return FakeFrames([[float(path.read_text(encoding="utf-8"))]] * 8), 16_000

        soundfile = types.ModuleType("soundfile")
        soundfile.read = read  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "soundfile", soundfile)
        monkeypatch.setitem(sys.modules, "soxr", types.ModuleType("soxr"))
        monkeypatch.setitem(BACKENDS, "fake", lambda options, seed: Backend())
        return types.SimpleNamespace(config=config, files=files, batches=batches)

    def test_prints_one_line_per_file(
        self, setup: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["transcribe", str(setup.config), *map(str, setup.files)]) == 0
        lines = capsys.readouterr().out.splitlines()
        assert lines == [
            f"{path.as_posix()}\t{text}"
            for path, text in zip(setup.files, HYPOTHESES_BY_INDEX, strict=True)
        ]
        assert setup.batches == [2, 1]

    def test_json_lines(
        self, setup: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["transcribe", str(setup.config), str(setup.files[2]), "--json"]) == 0
        record = json.loads(capsys.readouterr().out)
        assert record == {"audio": setup.files[2].as_posix(), "text": "ไปกินข้าว"}

    def test_reports_a_missing_file(
        self, setup: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
    ) -> None:
        missing = setup.config.parent / "absent.wav"
        assert main(["transcribe", str(setup.config), str(missing)]) == 1
        assert "no such audio file" in capsys.readouterr().err
