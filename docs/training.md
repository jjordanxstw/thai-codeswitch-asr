# Fine-tuning

This page describes how to fine-tune Whisper with a LoRA adapter, how real
and synthetic speech are mixed, what a run writes and how to score the
result. The design is recorded in
[ADR 0011](adr/0011-lora-fine-tuning-of-whisper.md), and run tracking in
[ADR 0010](adr/0010-experiment-tracking-with-json-run-logs.md).

No fine-tuned model or result is published yet: training needs the
evaluation set from Phase 2. When an adapter is released, its Hub page uses
the [model card template](templates/model-card.md), and the results go
into the [write-up template](templates/results-write-up.md).

## Setup

```bash
uv sync --extra train
```

The `train` extra adds PEFT to the `asr` extra. uv installs the CPU build of
PyTorch, which is enough for the smoke test but slow for real runs. For an
NVIDIA GPU, install a CUDA build of PyTorch into the environment afterwards
(see [pytorch.org](https://pytorch.org/get-started/locally/)); the shipped
configs use `device = "auto"`, which picks the GPU when there is one. LoRA
keeps Whisper small within a single 16-24 GB GPU.

## Training configs

```toml
name = "lora-small-real"     # used in reports and as the output folder name
seed = 0

[model]
base = "openai/whisper-small"
revision = "973afd24965f72e36ca33b3055d56a652f456b4d"   # commit hash or tag
language = "th"              # language token before every transcript
device = "auto"              # cpu, cuda, cuda:N, mps or auto
dtype = "float32"            # float32 or bfloat16

[lora]
r = 16                       # adapter rank
alpha = 32                   # scaling
dropout = 0.05
target_modules = ["q_proj", "v_proj"]

[data]
datasets = ["data/release", "data/synthetic/espeak-ng-th"]
synthetic_share = 0.25
density_weights = { "0%" = 1.0, "1-20%" = 1.0, "21-50%" = 1.0, ">50%" = 1.0 }

[training]
max_steps = 2000             # optimizer steps
batch_size = 8
gradient_accumulation = 2    # batches per optimizer step
learning_rate = 1e-4
weight_decay = 0.0
warmup_steps = 100           # linear warmup, then linear decay to 0
max_grad_norm = 1.0
eval_every = 200             # 0: validate only after the last step
save_every = 500             # 0: save only the final adapter
max_validation_utterances = 500
```

`[lora]` may be left out to use the defaults shown. Unknown keys are errors.
`float16` is not offered, because it needs loss scaling.

`datasets` lists release folders, or Hub releases as tables:
`{ repo = "OWNER/DATASET", revision = "v0.1.0" }`, downloaded and validated
like `evaluate --hub`. Utterance IDs must be unique across the sources.

## Data

- **Training** draws from the train split of every source. The test split
  is never loaded.
- **Validation** uses the validation split of every source, which the
  manifest rules keep free of synthetic speech, up to
  `max_validation_utterances`. The validation loss is logged; it does not
  pick a checkpoint.
- **Mixing:** each draw picks synthetic speech with probability
  `synthetic_share` and real speech otherwise, then an English-density
  bucket in proportion to `density_weights` (among the buckets that have
  utterances), then an utterance in that bucket. Draws are with
  replacement and seeded, so a config gives the same batches every time.
  A share above 0 needs synthetic speech in the train split (see
  [synthetic-speech.md](synthetic-speech.md)).

## Ablations

[configs/train/](../configs/train/) holds the ablation grid. Every config
uses the same model, adapter and optimization settings; only `[data]`
changes, which a unit test checks:

| Config | Synthetic share | Density weights |
|---|---|---|
| `lora-small-real` | 0 | even |
| `lora-small-synth25` | 0.25 | even |
| `lora-small-synth50` | 0.5 | even |
| `lora-small-real-cs` | 0 | code-switched utterances drawn more often |
| `lora-small-synth25-cs` | 0.25 | code-switched utterances drawn more often |

The code-switching weights are `0%` 0.5, `1-20%` 1, `21-50%` 2 and
`>50%` 2.

## Running

```bash
uv run thai-codeswitch-asr train configs/train/lora-small-real.toml
```

The output folder (default `outputs/train/<name>/`, ignored by git) must be
new or empty. It receives:

| File | Content |
|---|---|
| `run.json` | Settings, code commit, environment, data sources and their manifest hashes, the mix and its probabilities, the engine (base model, parameter counts, library versions), status and summary |
| `metrics.jsonl` | Per step: training loss, learning rate, gradient norm; validation loss when computed |
| `checkpoints/step-NNNNNN/` | Adapter checkpoints every `save_every` steps |
| `adapter/` | The final adapter and the processor: `adapter_config.json`, `adapter_model.safetensors`, tokenizer files |
| `evaluate.toml` | A run config that scores the adapter |

A run that fails is marked `failed` in `run.json` with the error; a
training loss that is not a finite number stops the run.

## Scoring an adapter

```bash
uv run thai-codeswitch-asr evaluate outputs/train/lora-small-real/evaluate.toml --dataset data/release
```

`evaluate.toml` names the base model at its revision and the adapter
folder, through the `adapter` option of the Whisper backend
([evaluation.md](evaluation.md)). The adapter is merged into the model
before decoding, and the results record its path, the SHA-256 of its
weights and its LoRA settings, so `report` can compare adapters with the
baselines.

## Using an adapter

`transcribe` runs the model of any run config on audio files, so the
`evaluate.toml` of a run transcribes with the base model plus the adapter:

```bash
uv run thai-codeswitch-asr transcribe outputs/train/lora-small-real/evaluate.toml speech.wav
uv run thai-codeswitch-asr transcribe outputs/train/lora-small-real/evaluate.toml *.flac --json
```

It prints the path, a tab and the transcript for each file, or JSON lines
with `--json`.

[examples/serve.py](../examples/serve.py) is a small HTTP service built on
the same pieces, as an integration example. It handles one request at a
time and listens on localhost:

```bash
uv run python examples/serve.py outputs/train/lora-small-real/evaluate.toml --port 8000
curl --data-binary @speech.wav -H "Content-Type: audio/wav" http://127.0.0.1:8000/transcribe
curl http://127.0.0.1:8000/health
```

`POST /transcribe` takes an audio file as the body (up to 25 MB) and
returns `{"text": ..., "seconds": ...}`; `GET /health` returns the model's
description, including the adapter's weight hash.

## Smoke test

`tests/test_train_smoke.py` trains `openai/whisper-tiny` for four steps on
generated tones on a CPU, with real and synthetic utterances mixed half
and half, then scores the adapter through its `evaluate.toml`:

```bash
uv sync --extra train
uv run pytest -m train
```

It checks that training runs end to end with the real libraries, not that
the model improves.
