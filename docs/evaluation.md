# Evaluation

This page describes how to benchmark a speech recognition model on a
dataset release, what the output files contain and how to keep results
reproducible. The design is recorded in
[ADR 0007](adr/0007-pluggable-speech-recognition-backends.md) (backends) and
[ADR 0008](adr/0008-evaluation-runs-and-result-files.md) (runs and result
files). The metrics are specified in [metrics.md](metrics.md).

## Setup

Running a model needs the optional `asr` extra:

```bash
uv sync --extra asr
```

uv installs the CPU build of PyTorch, which is the reference setup: every
baseline runs on a CPU in `float32`. To use an NVIDIA GPU, install a CUDA
build of PyTorch into the environment afterwards (see
[pytorch.org](https://pytorch.org/get-started/locally/)) and set
`device = "cuda"` in a copy of the config. Results record the device, the
precision and the library versions, so GPU and CPU results can be told
apart.

Models are downloaded from the Hugging Face Hub on first use and kept in the
Hugging Face cache. Private dataset repositories need a token in the
`HF_TOKEN` environment variable.

## Run configs

Each run is described by a TOML file, committed to git:

```toml
name = "whisper-small"   # used in reports and as the output folder name
batch_size = 8           # clips passed to the model at once (default 8)
seed = 0                 # random seed (default 0)

[backend]
type = "whisper"
model = "openai/whisper-small"
revision = "973afd24965f72e36ca33b3055d56a652f456b4d"
language = "th"
num_beams = 1
device = "cpu"
dtype = "float32"
```

`name` uses lower-case letters, digits, `.`, `_` and `-`. Unknown keys are
errors, so a misspelled option cannot be silently ignored.

The `whisper` backend accepts:

| Option | Default | Meaning |
|---|---|---|
| `model` | required | Hub model ID of any Whisper checkpoint, including fine-tunes |
| `revision` | required | Commit hash or tag of the model repository; `main` is rejected |
| `language` | `"th"` | Language token to force, or `"auto"` to let the model detect it |
| `num_beams` | `1` | Beam width; 1 is greedy decoding |
| `max_new_tokens` | model limit | Most tokens to generate for one clip |
| `device` | `"cpu"` | `cpu`, `cuda`, `cuda:N`, `mps`, or `auto` (the first available) |
| `dtype` | `"float32"` | `float32`, `float16` or `bfloat16` |
| `adapter` | none | Folder of a LoRA adapter trained on `model` (needs the `train` extra); see [training.md](training.md) |
| `prompt` | none | Text the model reads as the preceding transcript of every clip, without writing it out; a Thai sentence with English terms in Latin script shows the model that style |

### Baselines

[configs/baselines/](../configs/baselines/) holds one config per baseline,
each pinned to a full commit hash:

| Config | Model | License |
|---|---|---|
| `whisper-small` | [openai/whisper-small](https://huggingface.co/openai/whisper-small) | Apache-2.0 |
| `whisper-medium` | [openai/whisper-medium](https://huggingface.co/openai/whisper-medium) | Apache-2.0 |
| `whisper-large-v3` | [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) | Apache-2.0 |
| `whisper-large-v3-turbo` | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | MIT |
| `whisper-th-medium-combined` | [biodatlab/whisper-th-medium-combined](https://huggingface.co/biodatlab/whisper-th-medium-combined) | Apache-2.0 |
| `whisper-th-large-v3-combined` | [biodatlab/whisper-th-large-v3-combined](https://huggingface.co/biodatlab/whisper-th-large-v3-combined) | Apache-2.0 |
| `pathumma-whisper-th-large-v3` | [nectec/Pathumma-whisper-th-large-v3](https://huggingface.co/nectec/Pathumma-whisper-th-large-v3) | Apache-2.0 |

All of them decode greedily with the Thai language token. No results are
published yet: they need the evaluation set from Phase 2.

## Running an evaluation

```bash
# A local release folder (manifest.jsonl, speakers.jsonl, audio/)
uv run thai-codeswitch-asr evaluate configs/baselines/whisper-small.toml --dataset data/release

# A release in a Hugging Face dataset repository, at a tag or commit
uv run thai-codeswitch-asr evaluate configs/baselines/whisper-small.toml \
    --hub OWNER/DATASET --revision v0.1.0
```

| Option | Meaning |
|---|---|
| `--dataset DIR` | Local release folder; validated as in `validate-dataset` |
| `--hub REPO_ID` and `--revision REV` | Hub dataset repository and its commit hash or tag |
| `--split` | `train`, `validation` or `test` (default `test`) |
| `--output-dir DIR` | Where to write the outputs (default `outputs/<name>/`, ignored by git) |
| `--limit N` | Evaluate only the first N utterances, for a quick check |

From the Hub, the manifest and speakers file are downloaded first and
validated; then only the audio of the chosen split is downloaded. The
command prints progress, then MER, CER, English-term recall and the
real-time factor.

## How the Whisper backend decodes

- Audio is decoded to 16 kHz mono: channels are averaged and other
  sampling rates are converted with the SoX resampler.
- Decoding never samples, so it is deterministic: greedy search, or beam
  search with `num_beams` above 1.
- Clips up to 30 seconds are decoded in batches. Longer clips are decoded
  one at a time with Whisper's long-form algorithm (timestamp tokens),
  because mixing them into a batch would change how the short clips are
  decoded.
- The output is only stripped of surrounding whitespace. Normalization
  happens at scoring time, for references and hypotheses alike.

## Output files

An evaluation writes three files to the output folder.

**`hypotheses.jsonl`** has one `{"id": ..., "text": ...}` object per
utterance, in dataset order. It is a valid hypotheses file for
`thai-codeswitch-asr score`, so a run can be scored again, for example after
a change to the normalization rules.

**`results.json`** has the same layout as the `score --json` output, plus
the provenance of the run:

| Key | Content |
|---|---|
| `overall`, `by_density_bucket` | Every count and rate, overall and per English-density bucket |
| `utterances` | Per utterance: normalized reference and hypothesis, counts, missed terms, density, and the speaker (`speaker_id`, used by the bootstrap of `report`) |
| `metadata.run` | Run name, creation time (UTC), seed, batch size, `limit` |
| `metadata.config` | Config path, its SHA-256, and the settings as read |
| `metadata.git` | Commit of the code, and `dirty` if files differed from it (`null` outside a git checkout) |
| `metadata.environment` | Python version and platform |
| `metadata.backend` | Backend type, model, requested and resolved revision, decoding options, device, precision, CPU threads, library versions |
| `metadata.dataset` | Local path or Hub repository, revision and commit; split; manifest SHA-256; number of utterances |
| `metadata.runtime` | Audio length, time spent in the model, real-time factor, model loading time |
| `metadata.hypotheses` | Name and SHA-256 of the hypotheses file |

The real-time factor is the time spent in the model divided by the length
of the audio; audio decoding and model loading are not counted. It depends
on the hardware, so it is only comparable between runs on the same machine.

**`report.md`** is the Markdown report of `score`, headed by a summary of
the run.

`results.json` contains the normalized reference transcripts. Do not
publish results for a dataset that is not public yet.

## Comparing runs

```bash
uv run thai-codeswitch-asr report outputs/*/results.json -o reports/baselines.md
```

`report` reads results files from `evaluate` (or `score --json`) and writes
a Markdown report; without `-o` it prints it. `--top N` sets the length of
the ranked lists (default 10), `--resamples N` the number of bootstrap
draws for the confidence intervals (default 1000; 0 leaves them out) and
`--seed` their seed (default 0). Each file is scored again from the
normalized texts it stores, and a file whose stored totals do not match its
utterances is rejected as edited or truncated.

The report has these sections:

| Section | Content |
|---|---|
| Results | One row per run: model, utterances, MER, CER, English-term recall and precision, real-time factor |
| Confidence intervals | One row per run: MER and English-term recall with their 95% bootstrap intervals |
| Paired comparison | For runs on the same utterances: each run's MER minus the best run's, with its 95% interval and the share of draws in which the best run is lower |
| MER by English density, English-term recall by English density | One column per run, one row per density bucket |
| Most missed English terms | The terms missed most often over all runs, with the misses of each run |
| Error analysis | Per run, the four tables described below |
| Runs | Per run: results file, model and revisions, decoding, device, dataset, config and code commit |

If the runs were not scored on the same utterances and references, the
report says so and shows utterance counts next to every rate. Runs with
`--limit` are flagged.

### Confidence intervals

A test set is one sample of the speech a model could meet, so its rates
are estimates. The intervals show how much they could change with another
sample of speakers like these
([ADR 0012](adr/0012-bootstrap-confidence-intervals.md),
[ADR 0014](adr/0014-resample-whole-speakers-in-the-bootstrap.md)):

- each of the draws picks as many speakers as the test set has, with
  replacement, takes all of their utterances, and scores them as a corpus:
  total edits over total reference length, as everywhere else. The
  interval holds the central 95% of the draws' rates. Drawing whole
  speakers matters because a model that struggles with one voice struggles
  with all of its utterances;
- the paired comparison scores two runs on the same draws. The difference
  of their MER is in percentage points: `+3.10` means three point one
  points more errors than the best run. When its interval does not include
  zero, the gap is unlikely to come from the choice of speakers alone;
- speakers come from the `speaker_id` that `evaluate` writes for every
  utterance. Results files without it (from `score`, or from an older
  `evaluate`), and runs with a single speaker, fall back to drawing
  utterances one by one, and the report says so: those intervals are a lower bound on the uncertainty.
  `--resample-by utterance` draws utterances on purpose, for comparison.

### Error analysis

The error analysis uses the same token alignment as MER
([metrics.md](metrics.md), sections 2 and 3):

- **Errors by script:** substitutions and deletions count under the script
  of the reference token (Thai, English, number or other), insertions under
  the script of the inserted token. The rows add up to the MER counts. An
  English word spelled in Thai script shows up as one English substitution
  plus several Thai insertions.
- **Error regions** are maximal stretches of the alignment without a match.
  A region pairs a stretch of the reference with what the hypothesis has in
  its place, for example `deploy` and `ดีพลอย`.
- **How English terms were missed:** every English reference word inside an
  error region is counted as *written in Thai script* (the hypothesis side
  has only Thai characters), *replaced by another word* (it has a
  Latin-script word, a number or another script) or *left out* (it is
  empty). Because this follows the alignment, it can differ slightly from
  English-term recall, which ignores word order.
- **English-term confusions:** the error regions that contain English
  reference words, with how often each pair occurs.
- **Substitutions within each script:** reference and hypothesis tokens of
  the same script, such as one tone mark for another (shown on a dotted
  circle) or `merge` for `marge`.

## Reproducing a result

A result can be reproduced when:

- the config file is committed, and `metadata.config.sha256` matches it;
- the model revision is a full commit hash (the shipped baselines are), or
  `metadata.backend.resolved_revision` records the commit a tag pointed to;
- the dataset is a Hub release at a tag or commit
  (`metadata.dataset.commit`), or a local folder with the same
  `manifest_sha256`;
- `metadata.git.dirty` is `false`, and the environment is installed from
  `uv.lock` with `uv sync --locked --extra asr`.

On the same machine, a CPU `float32` run then gives identical hypotheses.
Other processors or GPUs can change floating-point rounding, which in rare
cases changes a decoded token.

## Smoke test

`tests/test_asr_smoke.py` runs the real stack end to end: it generates
synthetic clips (tones, silence and noise; mono and stereo; 16 and 8 kHz;
WAV and FLAC; one clip over 30 seconds), then runs `openai/whisper-tiny`
at a pinned commit through `evaluate` and `report`. The transcripts of
synthetic audio are meaningless, so it checks the shape of the outputs and
that a clip's transcript does not depend on its batch, never accuracy.

```bash
uv sync --extra asr
uv run pytest -m asr
```

It is not part of the default `pytest` run. The "Model smoke tests"
workflow runs it, with the synthesis and training smoke tests, on pushes
and pull requests that change the code they cover or the dependencies, and
on request; it caches the downloaded model.

## From Python

```python
from pathlib import Path

from thai_codeswitch_asr.config import load_run_config
from thai_codeswitch_asr.evaluate import describe_dataset, evaluate
from thai_codeswitch_asr.loader import load_local
from thai_codeswitch_asr.manifest import Split

config = load_run_config(Path("configs/baselines/whisper-small.toml"))
dataset = load_local(Path("data/release"), split=Split.TEST)
result = evaluate(
    config,
    dataset,
    output_dir=Path("outputs/whisper-small"),
    dataset_info=describe_dataset(dataset, split=Split.TEST),
)
print(result.corpus.overall.mer.error_rate, result.runtime.real_time_factor)
```

Any object with `describe()` and `transcribe(clips)` methods can be passed
as `backend=`; see `thai_codeswitch_asr.backends.AsrBackend`.
