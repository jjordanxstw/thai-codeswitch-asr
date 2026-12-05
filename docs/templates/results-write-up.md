# [TITLE, e.g. Thai-English code-switched speech recognition: baselines and LoRA fine-tuning]

> **Template, not filled. There are no results yet.** The evaluation set
> (Phase 2) has not been recorded, so every number in this document is a
> placeholder. Fill it only from results files written by
> `thai-codeswitch-asr evaluate` on a released test split, link every
> number to its results file, and delete this note when the write-up is
> complete.

- **Date:** `[DATE]`
- **Code:** https://github.com/jjordanxstw/thai-codeswitch-asr at `[COMMIT]`
- **Dataset:** `[DATASET REPOSITORY]` at `[TAG]` (commit `[COMMIT]`)
- **Results files and reports:** `[LINK]`

## Summary

`[THREE TO FIVE SENTENCES: the problem, the evaluation set, the best
baseline, what fine-tuning changed, the main limitation.]`

| | MER | English-term recall |
|---|---|---|
| Best baseline (`[MODEL]`) | `[%]` | `[%]` |
| Best fine-tuned adapter (`[CONFIG]`) | `[%]` | `[%]` |

## The problem

Thai speakers at work mix English terms into Thai sentences
(`เดี๋ยว deploy ขึ้น production ก่อน`). `[WHY IT MATTERS, WHAT MODELS DO
WRONG: transliteration, translation, deletion; one or two examples from the
error analysis.]`

## Evaluation set

| Split | Utterances | Speakers | Hours | 0% | 1-20% | 21-50% | >50% |
|---|---|---|---|---|---|---|---|
| test | `[N]` | `[N]` | `[H]` | `[N]` | `[N]` | `[N]` | `[N]` |

- Collection, consent and transcription: see the dataset card and the
  [transcription guidelines](../transcription-guidelines.md).
- Speakers in the test split are not in the training or validation
  splits. Validation and test contain real speech only.
- `[SKEWS: regions, ages, topics, devices.]`

## Metrics

Mixed error rate (MER) is the primary metric: Thai is scored per character
and English per word, after the shared normalization
([metrics.md](../metrics.md)). Also reported: character error rate (CER),
English-term recall and precision, all as corpus totals, overall and by
English density of the reference.

`[HOW UNCERTAINTY IS REPORTED, e.g. bootstrap intervals over utterances,
or a note on test set size.]`

## Baselines

All baselines use greedy decoding with the Thai language token on a CPU in
`float32` ([evaluation.md](../evaluation.md), `configs/baselines/`).

| Model | MER | CER | Term recall | Term precision | RTF |
|---|---|---|---|---|---|
| `[MODEL]` | `[%]` | `[%]` | `[%]` | `[%]` | `[X]` |

MER by English density:

| English density | Utterances | `[MODEL]` | `[MODEL]` |
|---|---|---|---|
| 0% | `[N]` | `[%]` | `[%]` |
| 1-20% | `[N]` | `[%]` | `[%]` |
| 21-50% | `[N]` | `[%]` | `[%]` |
| >50% | `[N]` | `[%]` | `[%]` |

`[OBSERVATIONS, supported by the tables.]`

## Fine-tuning

LoRA on `[BASE MODEL]` (rank `[R]`, `[STEPS]` steps), trained on the train
split, with ablations on the synthetic share and the English-density
weights ([training.md](../training.md), `configs/train/`).

| Config | Synthetic share | Density weights | MER | Term recall | 0% MER |
|---|---|---|---|---|---|
| `lora-small-real` | 0 | even | `[%]` | `[%]` | `[%]` |
| `lora-small-synth25` | 0.25 | even | `[%]` | `[%]` | `[%]` |
| `lora-small-synth50` | 0.5 | even | `[%]` | `[%]` | `[%]` |
| `lora-small-real-cs` | 0 | code-switch heavy | `[%]` | `[%]` | `[%]` |
| `lora-small-synth25-cs` | 0.25 | code-switch heavy | `[%]` | `[%]` | `[%]` |

The `0% MER` column checks that Thai-only speech does not get worse.

`[OBSERVATIONS: does synthetic speech help, and up to which share? Does
code-switch-heavy sampling trade Thai accuracy for English terms?]`

## Error analysis

From `thai-codeswitch-asr report` (errors by script, English-term
confusions, substitutions within each script):

| Reference | Hypothesis | Baseline count | Adapter count |
|---|---|---|---|
| `[deploy]` | `[ดีพลอย]` | `[N]` | `[N]` |

`[WHAT KINDS OF ERRORS REMAIN.]`

## Limitations

- `[TEST SET SIZE AND SPEAKER COVERAGE.]`
- Read speech is more fluent than spontaneous conversation.
- Synthetic speech comes from a rule-based engine (eSpeak NG) and sounds
  robotic ([ADR 0009](../adr/0009-synthetic-training-speech-with-espeak-ng.md)).
- `[OTHER LIMITATIONS.]`

## Reproducing

```bash
uv sync --locked --extra train
uv run thai-codeswitch-asr evaluate configs/baselines/[CONFIG].toml --hub [DATASET REPOSITORY] --revision [TAG]
uv run thai-codeswitch-asr train configs/train/[CONFIG].toml
uv run thai-codeswitch-asr evaluate outputs/train/[CONFIG]/evaluate.toml --hub [DATASET REPOSITORY] --revision [TAG]
uv run thai-codeswitch-asr report outputs/*/results.json -o reports/[NAME].md
```

Every results file records the config and its hash, the code commit, the
model and dataset revisions and the library versions.

## Data and ethics

`[CONSENT, PERSONAL-INFORMATION REVIEW, LICENSES OF THE DATASET, THE BASE
MODELS AND THE RELEASED ADAPTER.]`

## References

`[CITATIONS: Whisper, LoRA, PEFT, code-switching ASR work using MER, Thai
ASR baselines.]`
