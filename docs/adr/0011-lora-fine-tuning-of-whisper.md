# 11. LoRA fine-tuning of Whisper

- Status: Accepted
- Date: 2026-12-05

## Context

Phase 4 fine-tunes a speech recognition model so that it writes English
terms in Latin script without getting worse on Thai, and measures how much
synthetic speech and code-switch-heavy sampling help. It must:

- fit a single 16-24 GB GPU, or a CPU for tests;
- be configured by committed files and recorded like evaluation runs
  ([ADR 0008](0008-evaluation-runs-and-result-files.md),
  [ADR 0010](0010-experiment-tracking-with-json-run-logs.md));
- produce something `evaluate` can score with the same metrics as the
  baselines;
- keep the test split out of training, and synthetic speech out of
  validation;
- be unit-tested without PyTorch, like the backends
  ([ADR 0007](0007-pluggable-speech-recognition-backends.md)).

## Decision

- **LoRA adapters with PEFT** on the attention projections of a Whisper
  checkpoint at a pinned revision. Only the adapter is trained and saved;
  the base model stays as published.
- **A small explicit training loop** instead of the Transformers
  `Trainer`. `thai_codeswitch_asr.training.run_training` draws batches,
  logs, validates, saves checkpoints and writes the outputs; it talks to a
  `TrainingEngine` (`train_step`, `validation_loss`, `save`, `describe`).
  `thai_codeswitch_asr.finetune.WhisperLoraEngine` owns the model, AdamW,
  gradient clipping and a linear schedule with warmup. Steps are optimizer
  steps; gradient accumulation adds up several batches per step.
- **Labels** are the tokenized transcripts with the same prefix tokens that
  decoding forces (start of transcript, language, transcribe, no
  timestamps); padding is masked out of the loss, and the start token is
  dropped because the model adds it when it shifts the labels.
- **Data mixing** is part of the config: a synthetic share and
  English-density weights, sampled with replacement from a seeded
  generator (`thai_codeswitch_asr.mixing`). Training uses the train split
  of every source, validation the validation split; the test split is
  never loaded.
- **The evaluate hook:** every run writes `evaluate.toml`, a run config
  whose Whisper backend has an `adapter` option. The backend checks that
  the adapter was trained on the configured base model, merges it, and
  records the adapter's path, weight hash and LoRA settings in the
  results.
- **Ablations** are separate configs that differ only in `[data]`; a test
  enforces this, so a difference in results can be attributed to the mix.
- **Precision:** `float32` or `bfloat16`. `float16` is not offered, because
  it needs loss scaling to train reliably.

## Alternatives considered

- **The Transformers `Trainer` (`Seq2SeqTrainer`).** Many features (mixed
  precision, distributed training, callbacks), but it brings `accelerate`
  configuration, hides the order of operations, and is hard to unit-test
  without running a model. Data mixing would still need a custom sampler.
  It can be used later behind the same engine interface if the loop
  becomes limiting.
- **Full fine-tuning.** Usually a little more accurate, but it needs
  several times the memory, produces a full model copy per run, and risks
  forgetting more Thai.
- **Picking the checkpoint with the lowest validation loss automatically.**
  Validation loss does not track MER closely on short runs, and choosing on
  it adds a hidden selection step; checkpoints are saved, and the final
  adapter is what `evaluate.toml` scores.
- **Sampling without replacement, epoch by epoch.** It cannot express a
  synthetic share when the two pools differ in size, which is the main
  ablation.

## Consequences

- A run's output is small (an adapter of a few megabytes plus logs), and
  any run can be scored with `evaluate` and compared with `report`.
- The loop does what is listed above and no more: no mixed precision with
  loss scaling, no distributed training, no early stopping.
- Real training needs a CUDA build of PyTorch installed over the locked CPU
  build; the device and library versions are recorded in `run.json`.
- The fake libraries in the unit tests encode assumptions about PEFT and
  Transformers; the training smoke test catches changes when dependencies
  are updated.
