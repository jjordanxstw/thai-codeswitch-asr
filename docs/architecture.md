# Architecture

Parts marked *(planned)* do not exist yet. Open decisions are tracked as
proposed ADRs in [adr/](adr/).

## Principles

- **Library first.** Reusable logic lives in `src/thai_codeswitch_asr/` with
  tests. Notebooks are for exploration only.
- **Reproducible.** Every result records the git commit, config, dataset
  revision, model revision and random seed that produced it.
- **Evaluation before training.** Metrics and the evaluation set are built
  and tested before any fine-tuning, so improvements can be trusted.
- **Real speech for testing.** Synthetic audio may be used for training, but
  never in the test split.

## Pipeline

| Step | Module | Input | Output |
|---|---|---|---|
| Normalize text | `normalize` | Raw transcript | Canonical transcript |
| Score | `tokens`, `align`, `metrics`, `scoring` | Normalized reference and hypothesis | MER, CER, English-term recall and precision, English density |
| Check prompts | `prompts`, `conventions` | Prompt sentences (JSONL) | Personal-information findings, convention problems, density coverage |
| Validate data | `manifest`, `conventions` | Manifest and speakers (JSONL) | Problems by file and line, per-split summary |
| Synthesize speech | `tts`, `synthesis` | Prompts and a synthesis config | Synthetic training release |
| Load data | `loader` | Local release or Hugging Face dataset revision | Validated utterances, or a dataset with 16 kHz audio |
| Decode audio | `audio` | Audio files | 16 kHz mono clips |
| Transcribe | `backends` | Clips and a model config | Transcripts, and a description of the model and decoding |
| Evaluate | `config`, `evaluate`, `cli` | Run config and dataset release | Hypotheses (JSONL), results (JSON) and a Markdown report |
| Report | `jsonl`, `report`, `cli` | References and hypotheses (JSONL) | Results (JSON) and a Markdown report |
| Transcribe files | `cli`, `examples/serve.py` | Run config and audio files | Transcripts, on the command line or over HTTP |
| Compare | `results`, `analysis`, `comparison` | Results files of several runs | Results table and error analysis (Markdown) |
| Mix data | `mixing` | Train-split utterances, synthetic share, density weights | Seeded stream of training examples |
| Fine-tune | `training`, `finetune`, `tracking` | Training config and releases | LoRA adapter, run logs and a run config that scores the adapter |

## Text normalization

Both references and model outputs go through the same normalization before
scoring (`thai_codeswitch_asr.normalize`):

- Unicode NFC, and removal of zero-width and other invisible characters
- Repair of Thai typing variants that look identical on screen
- Numbers written as ASCII digits, including Thai digits
- English terms in Latin script, lower case
- Punctuation and symbols removed
- One space between Thai and Latin text, and around the repetition mark `ๆ`

The rules are covered by unit and property tests, because a normalization bug
silently changes every reported number. The exact rules are in
[metrics.md](metrics.md), and the reasons in
[ADR 0004](adr/0004-text-normalization-rules.md).

## Metrics

Scoring follows [ADR 0002](adr/0002-mixed-error-rate-as-primary-metric.md):

- `tokens` splits normalized text into Thai characters, English words and
  numbers.
- `align` finds a minimum-edit alignment and counts substitutions, deletions
  and insertions, which also feeds error analysis.
- `metrics` computes MER, CER, English-term recall and precision, and the
  English density of each reference
  ([ADR 0005](adr/0005-measure-english-density-by-character-share.md)).
- `scoring` adds up the counts over a corpus, overall and per density
  bucket: total edits divided by total reference length.

Every rule is specified in [metrics.md](metrics.md).

## Data splits

The splits are created once recordings exist. Their rules are already
enforced by `thai_codeswitch_asr.manifest` and the `validate-dataset`
command ([dataset-format.md](dataset-format.md),
[ADR 0006](adr/0006-dataset-manifest-format.md)):

- Speaker-disjoint train, validation and test splits, so the test set measures
  generalisation to new voices.
- The validation and test splits contain only real, consented speech:
  synthetic speech in them is an error
  ([ADR 0009](adr/0009-synthetic-training-speech-with-espeak-ng.md)).
- Each split reports its English-density distribution.

## Experiments

- One TOML config per run, committed to git under `configs/`
  ([ADR 0008](adr/0008-evaluation-runs-and-result-files.md)).
- `evaluate` writes hypotheses, a results JSON file with the provenance of
  the run, and a Markdown report to `outputs/<run name>/`
  ([evaluation.md](evaluation.md)).
- `report` compares runs with bootstrap confidence intervals and a paired
  comparison against the best run
  ([ADR 0012](adr/0012-bootstrap-confidence-intervals.md)).
- Models run behind a small backend interface, so new model families do not
  change the metrics or reports
  ([ADR 0007](adr/0007-pluggable-speech-recognition-backends.md)).
- Training runs are tracked in plain JSON files (`run.json`,
  `metrics.jsonl`) that need no account or server
  ([ADR 0010](adr/0010-experiment-tracking-with-json-run-logs.md)); a
  tracker such as MLflow can be fed from them later.
- LoRA keeps fine-tuning within a single 16-24 GB GPU (for example a cloud
  notebook or a rented GPU); ablations differ only in their data mix
  ([ADR 0011](adr/0011-lora-fine-tuning-of-whisper.md),
  [training.md](training.md)).

## Storage

Audio, datasets and model weights are never committed to git. See
[ADR 0003](adr/0003-keep-data-and-models-on-hugging-face-hub.md).
