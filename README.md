# thai-codeswitch-asr

[![CI](https://github.com/jjordanxstw/thai-codeswitch-asr/actions/workflows/ci.yml/badge.svg)](https://github.com/jjordanxstw/thai-codeswitch-asr/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Speech recognition for the way Thai people talk at work: Thai sentences full
of English words. This project builds an evaluation set of Thai-English
code-switched speech, benchmarks existing models on it, fine-tunes a better
one, and publishes the data and the model.

> **Status:** the software is done: metrics, dataset checks, the
> evaluation harness, LoRA fine-tuning, a transcription command and an HTTP
> service, with 1,020 tests. Seven open models are benchmarked on two public
> Thai-English test sets ([results below](#results-so-far)). Still to come,
> because it needs people: recording the project's own evaluation set
> (speakers, and a legal review of the consent form), then fine-tuning on it
> and publishing the data and the model ([roadmap](#roadmap)).

## Why

> เดี๋ยว deploy ขึ้น production ก่อน แล้วค่อย review PR นะ

Sentences like this are normal in Thai workplaces, especially in tech. Most
speech recognition models handle them badly: they spell English words in Thai
script ("ดีพลอย"), translate them, or drop them. That breaks meeting notes,
voice assistants and voice avatars that need to understand how people really
speak.

Goals:

- **A public evaluation set** of consented, code-switched Thai speech.
- **A fair benchmark** of existing models, broken down by how much English
  each utterance contains.
- **A fine-tuned model** that makes fewer mistakes on English terms without
  getting worse on pure Thai.
- **Reproducible results:** every number traces back to a config, a commit, a
  dataset version and a model version.

## Results so far

Seven open Whisper models on two public test sets, scored with this
project's metrics: MER (mixed error rate, lower is better) and English kept
(the share of English words written as English, higher is better).
[TVSpeech](https://huggingface.co/datasets/typhoon-ai/TVSpeech) is real
speech from Thai YouTube channels (300 clips);
[CS-FLEURS](https://huggingface.co/datasets/byan/cs-fleurs) joins Thai and
English text-to-speech in one sentence (345 clips). Neither is the
project's own evaluation set, so treat these as a first look.

| Model | TVSpeech MER (%) | TVSpeech English kept (%) | CS-FLEURS MER (%) | CS-FLEURS English kept (%) |
|---|---:|---:|---:|---:|
| Whisper small | 38.8 | 29.0 | 51.6 | 0.5 |
| Whisper medium | 25.7 | 39.8 | 63.3 | 0.3 |
| Whisper large-v3 turbo | 23.6 | 57.4 | 45.7 | 0.9 |
| Whisper large-v3 | 17.4 | 58.2 | 23.7 | 0.9 |
| Thonburian Whisper medium | 14.2 | 57.6 | 31.6 | 0.7 |
| Thonburian Whisper large-v3 | 14.2 | 57.9 | 28.0 | 0.9 |
| Pathumma Whisper large-v3 | **10.1** | 41.5 | **22.5** | 0.4 |

What they show
([all numbers, 95% intervals and the method](docs/public-baselines.md)):

- **The lowest error rate is not the best code-switching.** Pathumma makes
  the fewest errors on real speech, but writes half of the English words in
  Thai script (`Jack Ma` as `แจ๊กมา`) and keeps only 41.5% of them in
  English, against 58% for the other large models. That is why the project
  reports English kept next to MER.
- **English phrases inside a Thai sentence are lost.** On CS-FLEURS every
  model keeps under 1% of the English words. Letting Whisper detect the
  language does not help: it picks one language per clip, so switching
  inside a sentence needs fine-tuning.
- **Thai fine-tunes beat the original models on real speech** (about 14%
  against 17.4% MER), and Thonburian medium is as accurate as large-v3 at
  about three times the speed.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Score a transcript against a
reference (no model needed):

```bash
git clone https://github.com/jjordanxstw/thai-codeswitch-asr
cd thai-codeswitch-asr
echo '{"id": "u1", "text": "เดี๋ยว deploy ขึ้น production ก่อน แล้วค่อย review PR นะ"}' > refs.jsonl
echo '{"id": "u1", "text": "เดี๋ยวดีพลอยขึ้นโปรดักชันก่อน แล้วค่อย review PR นะ"}' > hyps.jsonl
uv run thai-codeswitch-asr score refs.jsonl hyps.jsonl
```

Transcribe your own recording with Whisper small on the CPU (installs
PyTorch and downloads the model, about 1 GB, on first use):

```bash
uv sync --extra asr
uv run thai-codeswitch-asr transcribe configs/baselines/whisper-small.toml my-recording.wav
```

## Approach

```text
collect and consent  ->  normalize text  ->  benchmark baselines  ->  fine-tune (LoRA)  ->  evaluate  ->  release
   (real speech +         (scripts,            (Whisper variants,      (data mix and          (same          (Hugging Face
    synthetic TTS)         numbers, spacing)    Thai fine-tunes)        ablations)             metrics)       Hub + write-up)
```

## Metrics

Thai is written without spaces between words, so word error rate depends on
which word segmenter you use. Following code-switching ASR research, the main
metric is a **mixed error rate (MER)**: Thai is scored per character and
English per word. Details are in
[ADR 0002](docs/adr/0002-mixed-error-rate-as-primary-metric.md).

| Metric | What it shows |
|---|---|
| MER | Overall accuracy on mixed Thai-English speech (primary) |
| CER | Character error rate, for comparison with Thai-only benchmarks |
| English-term recall | Share of English terms recognised correctly, in Latin script |
| By English density | All of the above for utterances with 0%, 1-20%, 21-50% and over 50% English |

The exact rules for normalization, tokenization and every metric are in
[docs/metrics.md](docs/metrics.md).

## Usage

Score model outputs against reference transcripts. Both files are JSON
Lines, one object per line with an `id` and a `text` (other fields are
ignored):

```json
{"id": "utt_0001", "text": "เดี๋ยว deploy ขึ้น production ก่อน แล้วค่อย review PR นะ"}
```

```bash
uv run thai-codeswitch-asr score refs.jsonl hyps.jsonl --json results.json --markdown report.md
```

The command prints MER, CER and English-term recall, writes every count to
the JSON file (with the SHA-256 of both inputs and the package version) and
writes a Markdown report with a breakdown by English density, the
utterances with the highest MER and the most often missed English terms.
Run `uv run thai-codeswitch-asr score --help` for all options.

To benchmark a model, describe the run in a config file and point it at a
dataset release. This needs the optional `asr` extra (`uv sync --extra asr`):

```bash
uv run thai-codeswitch-asr evaluate configs/baselines/whisper-small.toml --dataset data/release
```

The command transcribes the test split, scores it and writes the
hypotheses, a results JSON file with everything needed to reproduce the run
(config, model and dataset revisions, decoding options, code commit,
runtime) and a Markdown report. Compare runs with `report`, which writes a
results table, rates by English density and an error analysis of English
terms and substitutions:

```bash
uv run thai-codeswitch-asr report outputs/*/results.json -o reports/baselines.md
```

See [docs/evaluation.md](docs/evaluation.md).

To fine-tune, pick a training config; the run writes the adapter and a run
config that scores it (`train` extra, `uv sync --extra train`):

```bash
uv run thai-codeswitch-asr train configs/train/lora-small-real.toml
uv run thai-codeswitch-asr evaluate outputs/train/lora-small-real/evaluate.toml --dataset data/release
```

To transcribe files with any run config, such as a trained adapter, use
`transcribe`; [examples/serve.py](examples/serve.py) wraps the same steps in
a small HTTP service:

```bash
uv run thai-codeswitch-asr transcribe outputs/train/lora-small-real/evaluate.toml speech.wav
```

See [docs/training.md](docs/training.md).

The same is available from Python:

```python
from thai_codeswitch_asr.metrics import score_utterance

score = score_utterance("เดี๋ยว deploy ก่อน", "เดี๋ยวดีพลอยก่อน")
print(score.mer.error_rate, score.terms.recall, score.missed_terms)
```

## Roadmap

- [x] **Phase 0 - Foundations:** uv project, Ruff, mypy, pytest, pre-commit,
      CI, docs
- [x] **Phase 1 - Normalization and metrics:** Thai and Latin script handling,
      number and punctuation rules, MER, CER and English-term recall, with
      unit tests
- [ ] **Phase 2 - Evaluation set:** recording protocol and consent form, the
      first hours of real speech, synthetic augmentation with TTS, dataset
      card, release on the Hugging Face Hub
  - [x] Dataset manifest format and validation
        ([docs/dataset-format.md](docs/dataset-format.md))
  - [x] Prompt format with personal-information and English-density checks
        ([docs/prompts.md](docs/prompts.md))
  - [x] Consent form and dataset card templates
        ([docs/templates/](docs/templates/))
  - [x] Transcription guidelines, with automatic checks for prompts and
        transcripts
        ([docs/transcription-guidelines.md](docs/transcription-guidelines.md))
  - [x] Dataset loader for local folders and the Hugging Face Hub
  - [x] Decide the minimum speaker age (20), the dataset license (CC BY 4.0)
        and the data controller (the maintainer)
        ([ADR 0013](docs/adr/0013-adult-speakers-cc-by-and-the-maintainer-as-data-controller.md))
  - [ ] Set the retention period of raw recordings and have the consent
        form reviewed
  - [ ] Write prompts, then record, transcribe and review the first hours
        of real speech
  - [x] Synthetic training speech with eSpeak NG (`synthesize` command,
        train split only; [docs/synthetic-speech.md](docs/synthetic-speech.md))
  - [ ] First release on the Hugging Face Hub
- [ ] **Phase 3 - Baselines:** benchmark open models (Whisper variants and
      Thai fine-tunes), results table and error analysis
  - [x] Evaluation harness with a Whisper backend, and pinned configs for
        Whisper variants and Thai fine-tunes
        ([docs/evaluation.md](docs/evaluation.md))
  - [x] Results table and error analysis across runs (`report` command)
  - [x] Opt-in smoke tests and CI workflow with a tiny Whisper model on
        generated audio
  - [x] Baselines on two public test sets, TVSpeech and CS-FLEURS, with
        95% bootstrap intervals ([docs/public-baselines.md](docs/public-baselines.md),
        [benchmarks/public/](benchmarks/public/))
  - [ ] Run the baselines on the first evaluation set release and publish
        the results table (needs Phase 2)
- [ ] **Phase 4 - Fine-tuning:** LoRA fine-tuning, ablations on data mix and
      synthetic share, experiment tracking
  - [x] LoRA fine-tuning pipeline for Whisper (`train` command) with real
        and synthetic data mixing by English density
        ([docs/training.md](docs/training.md))
  - [x] Ablation configs for synthetic share and density weights
  - [x] Experiment tracking in JSON run logs, and scoring adapters with
        `evaluate`
  - [ ] Train on the evaluation set's training split, run the ablations
        and compare them with the baselines (needs Phase 2)
- [ ] **Phase 5 - Release:** model and model card on the Hub, a write-up of
      the results, an integration example
  - [x] Integration example: the `transcribe` command and a small HTTP
        service for a base model plus a LoRA adapter
        ([examples/serve.py](examples/serve.py))
  - [x] Model card and results write-up templates, not filled
        ([docs/templates/](docs/templates/))
  - [ ] Release the model on the Hub and publish the write-up (needs
        Phases 2 to 4)

## Repository layout

```text
src/thai_codeswitch_asr/   Library code: normalization, metrics, data, evaluation, reports and the CLI
configs/                   Run configs: baselines, synthesis and fine-tuning ablations
benchmarks/public/         Scripts that prepare the public test sets and run the baselines on them
examples/                  Integration example: an HTTP service for a model and adapter
tests/                     Unit tests
docs/                      Architecture, metrics specification, data policy, decision records
```

See [docs/architecture.md](docs/architecture.md).

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # create .venv and install dev tools
uv run pre-commit install    # run Ruff and file checks on every commit
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

The core library has no runtime dependencies. Optional extras add the heavy
ones:

- `hub`: loading datasets from the Hugging Face Hub
  (`uv sync --extra hub`).
- `tts`: writing synthetic training speech with eSpeak NG, which is
  installed separately (`uv sync --extra tts`). See
  [ADR 0009](docs/adr/0009-synthetic-training-speech-with-espeak-ng.md).
- `train`: LoRA fine-tuning with PEFT, on top of `asr`
  (`uv sync --extra train`). See [docs/training.md](docs/training.md).
- `asr`: running speech recognition models with PyTorch and Transformers
  (`uv sync --extra asr`). uv installs the CPU build of PyTorch; for a GPU,
  install a CUDA build of PyTorch afterwards. See
  [ADR 0007](docs/adr/0007-pluggable-speech-recognition-backends.md).

Core CI installs none of them; the unit tests replace the heavy libraries
with small fakes. Opt-in smoke tests use the real ones on generated audio
(no recordings of people): a tiny Whisper model (`asr`), eSpeak NG (`tts`)
and a few LoRA steps on a CPU (`train`). The "Model smoke tests" workflow
runs them when the code they cover or the dependencies change:

```bash
uv sync --extra train --extra tts     # and install espeak-ng for the tts tests
uv run pytest -m "asr or tts or train"
```

## Data and ethics

Every recording is collected with informed, written consent, and personal
information is removed before release. Synthetic speech is used for training
only, never in the validation or test split. See
[docs/data-collection.md](docs/data-collection.md).

## License

The code is released under the [MIT](LICENSE) license. The dataset and the
model will each carry their own license, stated on their Hugging Face pages.
