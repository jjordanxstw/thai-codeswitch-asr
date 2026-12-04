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
| Normalize text | `normalize` *(planned)* | Raw transcript | Canonical transcript |
| Score | `metrics` *(planned)* | Reference and hypothesis | MER, CER, English-term recall |
| Load data | `data` *(planned)* | Hugging Face dataset revision | 16 kHz audio and transcripts, speaker-disjoint splits |
| Evaluate | `evaluate` *(planned)* | Model and dataset | Predictions (JSONL) and a metrics report |
| Fine-tune | `train` *(planned)* | Config file | LoRA adapter and training logs |

## Text normalization *(planned)*

Both references and model outputs go through the same normalization before
scoring:

- Unicode NFC, and removal of zero-width characters
- English terms written in Latin script, lower case
- Numbers written as digits
- Punctuation removed
- Consistent spacing between Thai and Latin text

The rules are covered by unit tests, because a normalization bug silently
changes every reported number.

## Data splits *(planned)*

- Speaker-disjoint train, validation and test splits, so the test set measures
  generalisation to new voices.
- The test split contains only real, consented speech.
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
