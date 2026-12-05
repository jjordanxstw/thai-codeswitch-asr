---
# TEMPLATE, NOT FILLED: no model has been released.
# Model card template for a LoRA adapter on the Hugging Face Hub. Copy this
# file to README.md in the model repository, fill in every [PLACEHOLDER],
# and delete these comment lines. Every number comes from a results file
# written by `thai-codeswitch-asr evaluate` on the released test split;
# never estimate or round differently from the results file.
license: "[LICENSE, e.g. apache-2.0; must allow the base model's license]"
language:
  - th
  - en
library_name: peft
base_model: "[BASE MODEL, e.g. openai/whisper-small]"
pipeline_tag: automatic-speech-recognition
tags:
  - whisper
  - lora
  - code-switching
  - thai
datasets:
  - "[DATASET REPOSITORY]"
model-index:
  - name: "[MODEL NAME]"
    results:
      - task:
          type: automatic-speech-recognition
        dataset:
          name: "[DATASET NAME]"
          type: "[DATASET REPOSITORY]"
          split: test
          revision: "[DATASET COMMIT OR TAG]"
        metrics:
          - type: mer
            name: Mixed error rate
            value: "[MER, from results.json overall.mer.rate]"
          - type: cer
            name: Character error rate
            value: "[CER, from results.json overall.cer.rate]"
---

# [MODEL NAME]

A LoRA adapter for `[BASE MODEL]` that transcribes Thai speech with English
words mixed in, writing English terms in Latin script.

- **Version:** `[VERSION]` (Hub revision `[COMMIT OR TAG]`)
- **Base model:** `[BASE MODEL]` at revision `[BASE MODEL COMMIT]`
- **Code, training config and metrics:** https://github.com/jjordanxstw/thai-codeswitch-asr (commit `[CODE COMMIT]`)
- **Contact:** `[EMAIL]`

## Use

Download the adapter, then write a run config that names the base model and
the adapter folder (the `evaluate.toml` of the training run has this form):

```toml
name = "[MODEL NAME]"

[backend]
type = "whisper"
model = "[BASE MODEL]"
revision = "[BASE MODEL COMMIT]"
language = "th"
adapter = "[ADAPTER FOLDER]"
```

```bash
pip install "thai-codeswitch-asr[train]"
python -c "import huggingface_hub; print(huggingface_hub.snapshot_download('[MODEL REPOSITORY]', revision='[COMMIT OR TAG]'))"
thai-codeswitch-asr transcribe run.toml speech.wav
```

Audio is decoded to 16 kHz mono. Clips longer than 30 seconds are decoded
with Whisper's long-form algorithm.

## Results

Scored with `thai-codeswitch-asr evaluate` on the test split of
`[DATASET REPOSITORY]` at `[DATASET COMMIT OR TAG]`: `[N]` utterances,
`[H]` hours, `[N]` speakers who are not in the training data. Rates are
corpus totals (total edits over total reference length), as defined in the
project's [metrics specification](https://github.com/jjordanxstw/thai-codeswitch-asr/blob/main/docs/metrics.md).

| Model | MER | CER | English-term recall | English-term precision |
|---|---|---|---|---|
| `[BASE MODEL]` (no adapter) | `[%]` | `[%]` | `[%]` | `[%]` |
| This adapter | `[%]` | `[%]` | `[%]` | `[%]` |

By English density of the reference:

| English density | Utterances | Base MER | Adapter MER |
|---|---|---|---|
| 0% | `[N]` | `[%]` | `[%]` |
| 1-20% | `[N]` | `[%]` | `[%]` |
| 21-50% | `[N]` | `[%]` | `[%]` |
| >50% | `[N]` | `[%]` | `[%]` |

`[CONFIDENCE INTERVALS OR NOTE ON TEST SET SIZE]`

## Training

- **Training config:** `[configs/train/NAME.toml]` (SHA-256 `[HASH]`), run
  with `thai-codeswitch-asr train`.
- **Data:** the train split of `[DATASET REPOSITORY]` at `[REVISION]`:
  `[N]` hours of real speech from `[N]` speakers, plus `[N]` hours of
  synthetic speech from eSpeak NG `[VERSION]` (`[SYNTHETIC SHARE]` of the
  draws). Validation and test splits contain real speech only.
- **Adapter:** LoRA rank `[R]`, alpha `[ALPHA]`, dropout `[DROPOUT]`, on
  `[TARGET MODULES]`.
- **Optimization:** `[STEPS]` steps, batch `[BATCH]` x `[ACCUMULATION]`,
  learning rate `[LR]` with `[WARMUP]` warmup steps, on `[HARDWARE]`
  (`[DURATION]`).
- **Run log:** `run.json` and `metrics.jsonl` of the run are attached to
  this repository / `[WHERE]`.

## Intended use and limitations

- Built for Thai speech with English work vocabulary, as people speak in
  offices, especially in software. `[KNOWN SKEWS OF THE TRAINING SPEAKERS]`.
- Numbers are written as digits and English terms in Latin script, following
  the project's transcription guidelines; downstream text processing should
  expect that.
- Not evaluated on: `[e.g. telephone audio, children, dialects, long-form audio]`.
- Like its base model, it can hallucinate text on silence or noise.
- Synthetic training speech is robotic; `[OBSERVED EFFECTS, from the ablations]`.

## Ethical considerations

The training and evaluation speech was recorded with informed, written
consent, and personal information was removed before release (see the
dataset card). Do not use the model to transcribe people without their
knowledge.

## License

`[LICENSE]`. The base model `[BASE MODEL]` is licensed under
`[BASE MODEL LICENSE]`; the training data under `[DATASET LICENSE]`.

## Citation

```bibtex
[CITATION]
```
