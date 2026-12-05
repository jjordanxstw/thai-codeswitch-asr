# 10. Experiment tracking with JSON run logs

- Status: Accepted
- Date: 2026-12-05

## Context

Fine-tuning (Phase 4) runs many experiments: the base configuration and
ablations on the synthetic share and the English-density weights. Each run
needs a record of its settings, its training curve, its outputs and how it
ended, so runs can be compared and a published number can be traced back
to the run that produced it. The [architecture](../architecture.md) already
says the JSON results stay the source of truth whatever tracker is used.

Constraints:

- anyone must be able to reproduce and inspect a run without an account or
  a running service;
- a run that is interrupted (a cloud notebook timing out, for example) must
  keep what it logged so far;
- no heavy dependency in the core library.

## Decision

Runs are tracked in plain files in the run's output folder, written by
`thai_codeswitch_asr.tracking.RunLog`:

- **`run.json`**: name, settings, code commit, environment, start and end
  times, status (`running`, `completed` or `failed`, with the error), a
  summary of the results and the artifacts the run produced, such as the
  adapter folder. It is rewritten atomically (write a temporary file, then
  rename it) on every change.
- **`metrics.jsonl`**: one JSON object per logged step, with the step
  number, the elapsed seconds and the metrics (training loss, learning
  rate, validation loss). Lines are appended as they are logged.
- Only finite numbers are accepted as metrics, because JSON cannot store
  NaN or infinity faithfully; a diverging run fails loudly instead.

## Alternatives considered

- **MLflow with a local store.** A good UI and a standard format, but it
  adds a large dependency tree, its UI needs a server process, and its
  local file layout is an implementation detail rather than something to
  read directly.
- **Weights & Biases.** Excellent dashboards, but it needs an account and
  sends data to a hosted service by default.
- **TensorBoard.** Good for curves, but its event files are binary,
  need TensorBoard to read, and hold no run settings or status.
- **Only printing to the console.** Nothing survives a closed terminal.

## Consequences

- A run folder is self-describing and can be read with any JSON tool or a
  few lines of Python (`read_run`, `read_metrics`).
- There is no dashboard. Curves can be plotted from `metrics.jsonl`, and a
  converter to MLflow or another tracker can be written later without
  changing how runs are recorded.
- Run folders live under `outputs/`, which git ignores; published results
  will be committed as reports, not as raw run folders.
