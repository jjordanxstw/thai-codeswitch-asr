# Baselines on public test sets

The project's own evaluation set waits on recordings
([data-collection.md](data-collection.md)). Until it exists, this page
measures the pinned baselines on two public Thai-English test sets, with
the project's `evaluate` and `report` commands and its metrics
([metrics.md](metrics.md)). It is not the project's benchmark: neither set
was collected or transcribed under its guidelines, so treat the numbers as
a first look, not as the results table of Phase 3.

| Set | What it is | Clips | Audio |
|---|---|---|---|
| [TVSpeech](https://huggingface.co/datasets/typhoon-ai/TVSpeech) (CC BY 4.0) | Real speech from Thai YouTube channels | 300: all 191 of the 570 test clips whose transcript has English, plus 109 Thai-only ones drawn at random | 2.0 hours |
| [CS-FLEURS](https://huggingface.co/datasets/byan/cs-fleurs) MMS test set (CC BY-NC 4.0) | Synthetic: Thai and English text-to-speech joined into one sentence | 345 of the 349 Thai-English clips | 57 minutes |

CS-FLEURS has far more English than people usually mix in, often whole
phrases, so it is a stress test of code-switching rather than a measure of
everyday speech. The scripts that prepare both sets and run
everything are in [benchmarks/public/](../benchmarks/public/).

## Results

MER is the mixed error rate (Thai per character, English per word; lower
is better). "English kept" is English-term recall: the share of English
words in the reference that the model wrote as English words in Latin
script (higher is better). Brackets hold 95% bootstrap intervals over
utterances ([evaluation.md](evaluation.md#confidence-intervals)). RTF is
the real-time factor on a laptop RTX 3060 in float16: 0.013 transcribes an
hour of audio in 47 seconds.

| Model | TVSpeech MER (%) | TVSpeech English kept (%) | CS-FLEURS MER (%) | CS-FLEURS English kept (%) | RTF, TVSpeech |
|---|---|---|---|---|---|
| Whisper small (244M) | 38.8 (34.9-42.8) | 29.0 (22.6-36.2) | 51.6 (43.2-61.6) | 0.5 (0.0-1.1) | 0.014 |
| Whisper medium (769M) | 25.7 (23.8-28.0) | 39.8 (32.0-46.8) | 63.3 (52.5-76.7) | 0.3 (0.0-0.6) | 0.030 |
| Whisper large-v3 turbo (809M) | 23.6 (21.6-25.7) | 57.4 (51.3-63.5) | 45.7 (37.9-55.4) | 0.9 (0.0-1.9) | 0.013 |
| Whisper large-v3 (1.55B) | 17.4 (16.2-18.9) | 58.2 (52.2-64.8) | **23.7** (21.9-25.7) | 0.9 (0.2-1.7) | 0.088 |
| Thonburian Whisper medium (769M) | 14.2 (13.2-15.2) | 57.6 (50.6-64.1) | 31.6 (24.9-40.4) | 0.7 (0.2-1.2) | 0.027 |
| Thonburian Whisper large-v3 (1.55B) | 14.2 (13.2-15.2) | 57.9 (51.5-64.2) | 28.0 (22.4-34.7) | 0.9 (0.3-1.6) | 0.093 |
| Pathumma Whisper large-v3 (1.55B) | **10.1** (9.3-10.9) | 41.5 (33.8-48.7) | not measured yet | not measured yet | 0.104 |

Pathumma Whisper large-v3 on CS-FLEURS, and the run of Whisper large-v3
with language detection described below, were stopped before they finished
when the machine ran low on memory; `run.sh` resumes them.

## What the numbers say

- **The lowest error rate is not the best code-switching.** On real speech,
  Pathumma Whisper large-v3 makes the fewest errors by a clear margin: 4.1
  points (3.2 to 4.9) fewer than either Thonburian model, and ahead in every
  bootstrap draw. But it writes half of the English words in Thai script
  (`Jack Ma` as `แจ๊กมา`, `King Dyke` as `คิงไดท์`), against about a quarter
  for the other large models, and keeps 41.5% of them in English against
  58%. Its Thai is that much better. This is why the project reports
  English-term recall next to MER, and why the fine-tuning target is both.
- **Thai fine-tunes beat the original models on real speech.** Both
  Thonburian models make about 14% errors against 17.4% for Whisper
  large-v3, while keeping as much English. Thonburian medium and large-v3
  cannot be told apart on this set (difference 0.0 points, interval -0.5 to
  +0.6), and medium runs about three times faster.
- **With the Thai language token, English phrases are lost.** On CS-FLEURS
  every model keeps under 1% of the English words in English. The error
  analysis of `report` shows how: the OpenAI models write about half of
  them in Thai script and leave out 40-48% entirely; the Thai fine-tunes
  write three quarters in Thai script. The baseline configs force the Thai
  language token, which is the right choice for Thai-dominant speech and
  the wrong one for an English phrase inside it.
- **Errors climb with the share of English.** On CS-FLEURS, MER rises from
  11-25% on Thai-only sentences to 60-250% when more than half of the words
  are English; above 100%, a model writes more errors than the reference
  has units, typically by repeating a phrase in a loop (Whisper medium).
  Whisper large-v3 degrades least, which makes it the best model on this
  set despite keeping no more English than the others.
- **Names and acronyms are missed most.** On TVSpeech, the most missed
  English terms are names and acronyms: ThaiPublica, King Dyke, Jack Ma,
  SDGs.
- **Speed:** Whisper large-v3 turbo and Whisper small transcribe about 75
  times faster than real time on the laptop GPU, the 1.55B models about 10
  times. The 1.55B models ran at batch 4 instead of 16 to fit the 6 GB GPU,
  which makes them slower than they would be on a larger one.

## MER by English density

The share of English words in the reference, with the number of
utterances in each bucket. TVSpeech has no utterance above 50%.

TVSpeech:

| Model | 0% (109) | 1-20% (179) | 21-50% (12) |
|---|---|---|---|
| Whisper small (244M) | 40.5 | 37.2 | 58.1 |
| Whisper medium (769M) | 26.7 | 25.1 | 29.6 |
| Whisper large-v3 turbo (809M) | 24.6 | 23.2 | 20.8 |
| Whisper large-v3 (1.55B) | 18.5 | 16.6 | 22.3 |
| Thonburian Whisper medium (769M) | 14.6 | 13.9 | 17.9 |
| Thonburian Whisper large-v3 (1.55B) | 14.9 | 13.8 | 15.7 |
| Pathumma Whisper large-v3 (1.55B) | 8.4 | 10.6 | 19.6 |

CS-FLEURS:

| Model | 0% (121) | 1-20% (63) | 21-50% (85) | >50% (76) |
|---|---|---|---|---|
| Whisper small (244M) | 25.5 | 43.4 | 76.0 | 127.4 |
| Whisper medium (769M) | 20.2 | 57.5 | 71.0 | 249.9 |
| Whisper large-v3 turbo (809M) | 16.7 | 40.2 | 51.9 | 172.8 |
| Whisper large-v3 (1.55B) | 13.5 | 20.0 | 31.0 | 59.6 |
| Thonburian Whisper medium (769M) | 11.0 | 18.5 | 37.9 | 140.0 |
| Thonburian Whisper large-v3 (1.55B) | 14.5 | 18.2 | 32.8 | 100.1 |

The buckets with few utterances (12 on TVSpeech) have wide uncertainty.

## Paired comparisons

Each model's MER minus the best model's on the same bootstrap draws, in
percentage points, from the `report` of each set.

| Model | TVSpeech, minus Pathumma Whisper large-v3 | CS-FLEURS, minus Whisper large-v3 |
|---|---|---|
| Whisper small | +28.8 (+24.9 to +32.9) | +28.0 (+19.9 to +37.3) |
| Whisper medium | +15.7 (+13.8 to +17.9) | +39.7 (+29.1 to +52.5) |
| Whisper large-v3 turbo | +13.5 (+11.7 to +15.7) | +22.0 (+14.5 to +31.3) |
| Whisper large-v3 | +7.3 (+6.2 to +8.8) | best |
| Thonburian Whisper medium | +4.2 (+3.3 to +5.0) | +7.9 (+1.8 to +16.0) |
| Thonburian Whisper large-v3 | +4.1 (+3.2 to +4.9) | +4.3 (-1.0 to +10.8) |
| Pathumma Whisper large-v3 | best | not measured yet |

Only Thonburian Whisper large-v3 on CS-FLEURS is within the noise of the
best model. The intervals treat utterances as independent; utterances
from the same video or synthetic voice are not, so the real uncertainty is
somewhat larger.

## Not measured yet

- **Language detection instead of the Thai token.** Whisper large-v3 with
  `language = "auto"` (`benchmarks/public/configs/whisper-large-v3-auto.toml`)
  shows how much of the lost English the forced token costs, and at what
  price on Thai.
- **Pathumma Whisper large-v3 on CS-FLEURS.**

## How these were measured

- Every number comes from `thai-codeswitch-asr evaluate` on GPU copies of
  the pinned baseline configs (`configs/baselines/`): the same model
  commits, greedy decoding with the Thai language token, on CUDA in
  float16, batch 16 (4 for the 1.55B models, to fit 6 GB). A test keeps the
  copies in step with the baselines.
- Transcripts were brought in line with the project's conventions where
  the scorer would treat them differently anyway: noise tags and hesitation
  sounds dropped, brackets and PAIYANNOI removed, dots taken out of Thai
  abbreviations. 4 CS-FLEURS clips were left out for a time or symbol that
  cannot be scored as said.
- CS-FLEURS is synthetic, which the dataset format allows only in the train
  split (ADR 0006); it was evaluated with `--split train`, never trained
  on.
- Machine: Intel Core i5-12500H laptop, NVIDIA RTX 3060 Laptop GPU (6 GB),
  Windows 11, PyTorch 2.15 with CUDA 13.2, transformers 5.26.
  2026-12-06 and 2026-12-07.
