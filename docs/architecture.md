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
| Check prompts | `prompts` | Prompt sentences (JSONL) | Personal-information findings, density coverage |
| Validate data | `manifest` | Manifest and speakers (JSONL) | Problems by file and line, per-split summary |
| Load data | `loader` | Local release or Hugging Face dataset revision | Validated utterances, or a dataset with 16 kHz audio |
| Decode audio | `audio` | Audio files | 16 kHz mono clips |
| Transcribe | `backends` | Clips and a model config | Transcripts, and a description of the model and decoding |
| Evaluate | `evaluate` *(planned)* | Model and dataset | Predictions (JSONL) |
| Report | `jsonl`, `report`, `cli` | References and hypotheses (JSONL) | Results (JSON) and a Markdown report |
| Fine-tune | `train` *(planned)* | Config file | LoRA adapter and training logs |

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
- The test split contains only real, consented speech: synthetic speech in
  it is an error.
- Each split reports its English-density distribution.

## Experiments *(planned)*

- One config file per experiment, committed to git.
- Results are written as JSON next to the config and summarised in a Markdown
  report.
- Experiment tracking can be added with Weights & Biases or MLflow; the JSON
  results stay the source of truth.
- LoRA keeps fine-tuning within a single 16-24 GB GPU (for example a cloud
  notebook or a rented GPU).

## Storage

Audio, datasets and model weights are never committed to git. See
[ADR 0003](adr/0003-keep-data-and-models-on-hugging-face-hub.md).
