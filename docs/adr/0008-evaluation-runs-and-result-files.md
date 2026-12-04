# 8. Evaluation runs and result files

- Status: Accepted
- Date: 2026-12-05

## Context

Phase 3 publishes a table of baseline results, and Phase 4 compares
fine-tuned models against it. Every number in such a table must trace back
to the config, the code, the dataset revision and the model revision that
produced it (see [architecture.md](../architecture.md)). Runs also need to
be cheap to repeat and easy to compare:

- the same metrics as the `score` command, so numbers are comparable;
- datasets from a local folder while preparing a release, and from the
  Hugging Face Hub at an exact revision afterwards (ADR 0003);
- the dataset checks of ADR 0006 applied before any model runs;
- no new runtime dependencies in the core library.

Backends, the code that runs a model, are covered by
[ADR 0007](0007-pluggable-speech-recognition-backends.md).

## Decision

- **One TOML config per run**, committed under `configs/`. It holds the run
  name, the batch size, the seed and a `[backend]` table. Every key is
  validated and unknown keys are errors. The SHA-256 of the file is
  recorded with the results.
- **The `evaluate` command** takes a config, a dataset (a local release
  folder, or a Hub repository with a commit hash or tag) and a split, which
  is `test` by default.
- **Hub releases are downloaded as release folders.** The manifest and
  speakers file are downloaded at the given revision with
  `huggingface_hub`, validated like a local release, and then only the
  audio of the chosen split is downloaded. The commit that the revision
  pointed to is recorded. Local and Hub data then take the same path
  through the code.
- **Three output files** go to `outputs/<name>/`, which git ignores:
  - `hypotheses.jsonl`, in the format `score` reads;
  - `results.json`, in the layout of `score --json`, with metadata: the run,
    the config and its hash, the git commit and whether the checkout had
    uncommitted changes, the Python version and platform, the backend's
    description, the dataset and its revision, and the runtime;
  - `report.md`, the Markdown report of `score`.
- **Scoring reuses `score_corpus` and `corpus_to_dict`**, so results from
  `evaluate` and `score` are interchangeable in later reports.
- **Runtime** is measured as the time spent in the backend, divided by the
  length of the audio (the real-time factor). Audio decoding and model
  loading are timed separately or not at all, so the factor describes the
  model.
- **Quick runs are allowed but labelled.** `--limit N` evaluates the first
  N utterances and is recorded in the results; only full runs on a released
  test split are published.

## Alternatives considered

- **Command-line flags instead of config files.** Quicker for one-off
  runs, but the settings of a published number would live only in a shell
  history. Committed configs can be reviewed and rerun.
- **YAML or JSON configs.** YAML needs a dependency; JSON has no comments.
  TOML is read by the standard library (`tomllib`) and allows comments.
- **Hydra or OmegaConf.** Powerful composition and overrides, but a heavy
  dependency for a handful of options.
- **Loading Hub data with the `datasets` library** (the existing
  `load_from_hub`). It decodes audio with torchcodec, which needs FFmpeg on
  the system, and it skips the manifest checks. It stays available for
  training in Phase 4.
- **An experiment tracker (Weights & Biases, MLflow) as the record.**
  Useful dashboards, but an account and a service become necessary to
  reproduce a number. A tracker can be added later; the JSON files stay the
  source of truth.

## Consequences

- A result file says how to reproduce it, and shows when it cannot be:
  `git.dirty` is true, the model revision was a moving tag, or `limit` was
  set.
- `results.json` holds the normalized transcripts of every utterance, so
  error analysis needs no access to the dataset. For the same reason,
  results for a dataset that is not public yet must not be published.
- Rerunning a config with the same lock file, code commit and dataset
  revision gives the same hypotheses on the same machine; other hardware
  can change floating-point rounding in rare cases.
- Adding an option means changing a backend's validation, its tests and
  [evaluation.md](../evaluation.md) together.
