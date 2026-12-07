# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Typed package skeleton managed with uv, with Ruff, mypy, pytest and
  pre-commit.
- CI for lint, type checks and tests on Python 3.11 to 3.13, plus Dependabot.
- Opt-in smoke tests with real libraries on generated audio:
  `pytest -m asr` (`openai/whisper-tiny` through `evaluate` and `report`),
  `pytest -m tts` (eSpeak NG through `synthesize`) and `pytest -m train`
  (four LoRA steps on a CPU, then `evaluate` on the adapter), run by the
  "Model smoke tests" workflow when the code they cover or the
  dependencies change.
- README, architecture overview, data collection policy, decision records and
  contributing guide.
- `normalize` module: removes invisible characters, repairs Thai typing
  variants, writes Thai digits as ASCII, lower-cases English, removes
  punctuation and normalizes spacing around Thai, Latin text and `ๆ`
  ([ADR 0004](docs/adr/0004-text-normalization-rules.md)).
- `tokens` module: splits text into Thai characters, English words and
  numbers, the units of the mixed error rate.
- `align` module: Levenshtein alignment with substitution, deletion and
  insertion counts, for scoring and error analysis.
- `metrics` module: mixed error rate (MER), character error rate (CER),
  English-term recall and precision, English density and density buckets,
  and `score_utterance()` to compute them all
  ([ADR 0005](docs/adr/0005-measure-english-density-by-character-share.md)).
- `scoring` module: corpus totals (total edits over total reference
  length), overall and per English-density bucket.
- `thai-codeswitch-asr score` command (also `python -m thai_codeswitch_asr`):
  scores a hypotheses JSONL file against a references JSONL file and writes
  the results as JSON and as a Markdown report.
- `jsonl` and `report` modules behind the command.
- Dataset manifest format (`docs/dataset-format.md`,
  [ADR 0006](docs/adr/0006-dataset-manifest-format.md)), the `manifest`
  module that validates it, and the `thai-codeswitch-asr validate-dataset`
  command.
- Prompt sentence format (`docs/prompts.md`), the `prompts` module and the
  `thai-codeswitch-asr check-prompts` command, which flags possible personal
  information and checks English-density coverage before recording.
- Bilingual Thai and English consent form template, following the data
  collection policy and the PDPA (`docs/templates/consent-form.md`).
- Hugging Face dataset card template (`docs/templates/dataset-card.md`).
- Model card template for released adapters
  (`docs/templates/model-card.md`) and a results write-up template
  (`docs/templates/results-write-up.md`), both marked as not filled.
- Transcription guidelines for code-switched speech: English terms,
  loanwords, numbers, fillers, unclear speech and abbreviations
  (`docs/transcription-guidelines.md`).
- `tts` module and optional `tts` extra: text-to-speech backends, starting
  with eSpeak NG run as an external program
  ([ADR 0009](docs/adr/0009-synthetic-training-speech-with-espeak-ng.md)).
- `synthesis` module and `thai-codeswitch-asr synthesize` command: turn
  checked prompts into a synthetic training release with provenance
  (`docs/synthetic-speech.md`, `configs/synthesis/`).
- `mixing` module: draws training examples from real and synthetic speech
  at a chosen synthetic share, weighted by English-density bucket, with a
  seeded generator.
- `tracking` module: experiment tracking in plain JSON files (`run.json`
  and `metrics.jsonl`), with no account or server
  ([ADR 0010](docs/adr/0010-experiment-tracking-with-json-run-logs.md)).
- Optional `train` extra (PEFT on top of `asr`), and the
  `thai-codeswitch-asr train` command: LoRA fine-tuning of Whisper with an
  explicit training loop (`training` module) and a Whisper LoRA engine
  (`finetune` module) that writes the adapter, JSON run logs and
  `evaluate.toml` ([ADR 0011](docs/adr/0011-lora-fine-tuning-of-whisper.md),
  `docs/training.md`).
- `adapter` option of the Whisper backend: scores a LoRA adapter, recorded
  with its weight hash.
- `thai-codeswitch-asr transcribe` command: transcribes audio files with the
  model of a run config, such as a base model plus a trained adapter.
- `examples/serve.py`: a small HTTP service, using only the standard
  library, that serves a model and adapter (`POST /transcribe`,
  `GET /health`).
- Ablation configs for synthetic share and density weights
  (`configs/train/`).
- `conventions` module: `validate-dataset` and `check-prompts` flag tags,
  symbols read aloud, times with a colon, abbreviations with dots,
  PAIYANNOI and hesitation sounds in transcripts and prompts.
- `loader` module: loads a validated local release, or a dataset from the
  Hugging Face Hub at an exact revision through the optional `hub` extra.
- Optional `asr` extra with PyTorch (CPU build through uv), Transformers,
  soundfile and soxr.
- `backends` package: the speech recognition backend interface and a
  registry of backends by name
  ([ADR 0007](docs/adr/0007-pluggable-speech-recognition-backends.md)).
- Whisper backend (`backends.whisper`): any Whisper checkpoint on the
  Hugging Face Hub at an exact revision, with deterministic decoding and
  long clips decoded on their own.
- `audio` module: decodes FLAC, WAV, MP3, Ogg and Opus files into 16 kHz
  mono clips.
- `config` module: strict, typed reading of config tables, and run configs
  read from TOML files.
- `evaluate` module and `thai-codeswitch-asr evaluate` command: run a
  backend over a local or Hub dataset release and write hypotheses, a
  results JSON file with the provenance of the run, and a Markdown report
  ([ADR 0008](docs/adr/0008-evaluation-runs-and-result-files.md),
  `docs/evaluation.md`).
- `loader.download_release`: downloads a release from a Hugging Face
  dataset repository at a pinned revision, validates it, then downloads the
  audio of one split.
- `thai-codeswitch-asr report` command: compares results files in a
  Markdown report with a results table, rates by English density, the most
  missed English terms and an error analysis per run; `results`,
  `analysis` and `comparison` modules behind it.
- Baseline run configs for Whisper small, medium, large-v3 and
  large-v3-turbo and three Thai fine-tunes, each pinned to a commit
  (`configs/baselines/`).
- `docs/metrics.md`, the exact specification of normalization,
  tokenization, alignment, the metrics and corpus aggregation.
- `report` shows 95% bootstrap confidence intervals of MER and English-term
  recall for every run, and compares each run's MER with the best run's on
  the same draws of utterances; `--resamples` and `--seed` control the
  draws, and the `significance` module computes them
  ([ADR 0012](docs/adr/0012-bootstrap-confidence-intervals.md)).
- Baselines on two public Thai-English test sets, TVSpeech (real speech) and
  CS-FLEURS (synthetic), with the scripts that reproduce them
  (`benchmarks/public/`: data preparation, GPU copies of the baseline
  configs, a run script and a summary script) and the results with 95%
  bootstrap intervals in `docs/public-baselines.md`.

- The Whisper backend takes a `prompt` option: text it conditions every
  clip on, as the preceding transcript. Two extra public benchmark configs
  try a Thai sentence with English terms in Latin script on Whisper
  large-v3 and Pathumma Whisper large-v3.

### Changed

- `report` draws whole speakers in its bootstrap intervals, using the
  speaker ID that `evaluate` now writes for every utterance;
  `--resample-by utterance` draws single utterances as before, and files
  without speakers fall back to it
  ([ADR 0014](docs/adr/0014-resample-whole-speakers-in-the-bootstrap.md)).
- Synthetic speech is allowed in the train split only; before, it was only
  kept out of the test split.
- [ADR 0002](docs/adr/0002-mixed-error-rate-as-primary-metric.md) (mixed
  error rate as the primary metric) is accepted.
- Speakers must be 20 or older, the age of adulthood in Thai law: the
  youngest speaker age range is now `20-24` instead of `18-24`. The
  dataset is published under CC BY 4.0 and the maintainer is the data
  controller ([ADR 0013](docs/adr/0013-adult-speakers-cc-by-and-the-maintainer-as-data-controller.md));
  the data policy, consent form and dataset card say so.

### Fixed

- The HTTP service example reads every request body before replying, so a
  rejected request no longer resets the connection.
