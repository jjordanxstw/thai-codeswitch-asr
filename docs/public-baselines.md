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
script (higher is better). Brackets hold 95% bootstrap intervals
([evaluation.md](evaluation.md#confidence-intervals)). On TVSpeech they
draw whole videos, one speaker each (18 in all,
[ADR 0014](adr/0014-resample-whole-speakers-in-the-bootstrap.md)); on
CS-FLEURS, which has a single synthetic voice, they draw single utterances
and are a lower bound on the uncertainty. RTF is
the real-time factor on a laptop RTX 3060 in float16: 0.013 transcribes an
hour of audio in 47 seconds.

| Model | TVSpeech MER (%) | TVSpeech English kept (%) | CS-FLEURS MER (%) | CS-FLEURS English kept (%) | RTF, TVSpeech |
|---|---|---|---|---|---|
| Whisper small (244M) | 38.8 (35.2-43.7) | 29.0 (19.6-44.5) | 51.6 (43.2-61.6) | 0.5 (0.0-1.1) | 0.014 |
| Whisper medium (769M) | 25.7 (23.2-28.8) | 39.8 (27.9-55.9) | 63.3 (52.5-76.7) | 0.3 (0.0-0.6) | 0.030 |
| Whisper large-v3 turbo (809M) | 23.6 (20.5-26.5) | 57.4 (44.8-70.6) | 45.7 (37.9-55.4) | 0.9 (0.0-1.9) | 0.013 |
| Whisper large-v3 (1.55B) | 17.4 (14.7-19.4) | 58.2 (47.0-68.8) | 23.7 (21.9-25.7) | 0.9 (0.2-1.7) | 0.088 |
| Thonburian Whisper medium (769M) | 14.2 (11.1-17.4) | 57.6 (45.1-69.1) | 31.6 (24.9-40.4) | 0.7 (0.2-1.2) | 0.027 |
| Thonburian Whisper large-v3 (1.55B) | 14.2 (11.1-17.3) | 57.9 (49.3-71.5) | 28.0 (22.4-34.7) | 0.9 (0.3-1.6) | 0.093 |
| Pathumma Whisper large-v3 (1.55B) | **10.1** (8.9-11.6) | 41.5 (31.3-56.3) | **22.5** (19.2-27.8) | 0.4 (0.1-0.8) | 0.104 |

## What the numbers say

- **The lowest error rate is not the best code-switching.** On real speech,
  Pathumma Whisper large-v3 makes the fewest errors by a clear margin: 4.1
  points (1.4 to 7.1) fewer than either Thonburian model, and ahead in every
  bootstrap draw of videos. But it writes half of the English words in Thai script
  (`Jack Ma` as `แจ๊กมา`, `King Dyke` as `คิงไดท์`), against about a quarter
  for the other large models, and keeps 41.5% of them in English against
  58%. Its Thai is that much better. This is why the project reports
  English-term recall next to MER, and why the fine-tuning target is both.
- **Thai fine-tunes beat the original models on real speech.** Both
  Thonburian models make about 14% errors against 17.4% for Whisper
  large-v3, while keeping as much English. Thonburian medium and large-v3
  cannot be told apart on this set (difference 0.0 points, interval -0.6 to
  +0.8), and medium runs about three times faster.
- **English phrases inside Thai sentences are lost.** On CS-FLEURS every
  model keeps under 1% of the English words in English. The error
  analysis of `report` shows how: the OpenAI models write about half of
  them in Thai script and leave out 40-48% entirely; the Thai fine-tunes
  write 58-76% in Thai script.
- **Detecting the language instead of forcing Thai does not fix it**
  ([below](#the-thai-language-token)). Whisper picks one language per clip:
  on real speech it picks Thai for every clip, and on CS-FLEURS switching
  some clips to English only moves the English kept from 0.9% to 2.5%.
  Code-switching inside a sentence needs a model that switches inside a
  sentence, which is what the project's fine-tuning is for.
- **A prompt keeps more English terms in real speech**
  ([below](#a-prompt-with-english-terms)). Given a Thai sentence that writes
  English terms in Latin script, Whisper large-v3 keeps 72.6% of the English
  words on TVSpeech instead of 58.2%, but five clips fall into a repetition
  loop, and on CS-FLEURS it drops more words than it gains.
- **Errors climb with the share of English.** On CS-FLEURS, MER rises from
  11-25% on Thai-only sentences to 60-250% when more than half of the words
  are English; above 100%, a model writes more errors than the reference
  has units, typically by repeating a phrase in a loop (Whisper medium).
  Whisper large-v3 and Pathumma Whisper large-v3 degrade least (60% and
  76% there) and are the best two on this set, statistically tied, despite
  keeping no more English than the others.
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
| Pathumma Whisper large-v3 (1.55B) | 10.1 | 15.6 | 30.0 | 76.0 |

The buckets with few utterances (12 on TVSpeech) have wide uncertainty.

## Paired comparisons

Each model's MER minus the best model's on the same bootstrap draws, in
percentage points, from the `report` of each set. Pathumma Whisper
large-v3 has the lowest MER on both.

| Model | TVSpeech | CS-FLEURS |
|---|---|---|
| Whisper small | +28.8 (+25.4 to +33.5) | +29.1 (+21.5 to +37.3) |
| Whisper medium | +15.7 (+13.4 to +18.3) | +40.8 (+30.8 to +53.3) |
| Whisper large-v3 turbo | +13.5 (+11.0 to +15.9) | +23.2 (+15.4 to +31.6) |
| Whisper large-v3 | +7.3 (+5.2 to +8.8) | +1.2 (-3.7 to +4.4) |
| Thonburian Whisper medium | +4.2 (+1.6 to +7.1) | +9.1 (+2.8 to +17.5) |
| Thonburian Whisper large-v3 | +4.1 (+1.4 to +7.1) | +5.5 (-0.6 to +12.0) |

On real speech, Pathumma Whisper large-v3 is ahead of every other model in
every draw of videos. On CS-FLEURS, Whisper large-v3 and Thonburian Whisper
large-v3 are within the noise of it.

Drawing whole videos matters. The 300 TVSpeech clips come from only 18
videos, up to 59 clips each, and a model that struggles with one voice
struggles with all of its clips. Drawn clip by clip, as in the first
version of this page, the intervals were two to three times narrower: for
example 13.2-15.2% instead of 11.1-17.3% for Thonburian Whisper large-v3,
and +3.2 to +4.9 instead of +1.4 to +7.1 points for its gap to Pathumma.
The conclusions did not change.

## The Thai language token

The baseline configs force Whisper's Thai language token. The extra run
`benchmarks/public/configs/whisper-large-v3-auto.toml` lets Whisper
large-v3 detect the language of each clip instead:

| Decoding | TVSpeech MER (%) | TVSpeech English kept (%) | CS-FLEURS MER (%) | CS-FLEURS English kept (%) |
|---|---|---|---|---|
| Thai token | 17.4 (14.7-19.4) | 58.2 (47.0-68.8) | 23.7 (21.9-25.7) | 0.9 (0.2-1.7) |
| Language detected | 17.4 (14.7-19.4) | 58.2 (47.0-68.8) | 24.1 (22.1-26.4) | 2.5 (1.5-3.7) |

- On TVSpeech, Whisper detects Thai for all 300 clips, so the transcripts
  are identical, word for word. The English it misses on real speech is
  not caused by the token.
- On CS-FLEURS, it decodes 36 of the 345 clips in another language: 34 in
  Latin script, usually English, and 2 in Chinese. Those clips then lose
  their Thai instead. English written in Thai script falls from 46% to 29%
  of the English words, but English replaced by other words rises from 6%
  to 23%, so the English kept only goes from 0.9% to 2.5% and MER does not
  change significantly.

One language per clip is the wrong unit for code-switched speech: the
models need to switch inside a sentence, not choose a language for it.

## A prompt with English terms

Whisper can be given a prompt: text it reads as the preceding transcript of
every clip, without writing it out. The extra config
`benchmarks/public/configs/whisper-large-v3-prompt.toml` gives Whisper
large-v3 one generic Thai sentence with English terms in Latin script,
written for this test and taken from neither test set:
"วันนี้เรามาคุยเรื่อง technology กับ business กันครับ ทั้ง AI, startup แล้วก็
digital marketing".

| Decoding | TVSpeech MER (%) | TVSpeech English kept (%) | CS-FLEURS MER (%) | CS-FLEURS English kept (%) |
|---|---|---|---|---|
| No prompt | 17.4 (14.7-19.4) | 58.2 (47.0-68.8) | 23.7 (21.9-25.7) | 0.9 (0.2-1.7) |
| Prompt | 20.0 (17.1-23.4) | 72.6 (63.2-78.9) | 42.1 (34.7-51.4) | 4.1 (2.7-5.5) |

- On TVSpeech, the prompt keeps 14.4 more points of the English words in
  English (+7.0 to +20.3, paired draws of videos). MER rises by 2.6 points
  (+0.4 to +6.2), nearly all of it from 5 clips where decoding falls into a
  loop and repeats one syllable hundreds of times (1 clip without the
  prompt). Leaving those 6 clips out, MER stays the same (16.9% and 17.1%)
  and English kept rises from 58.1% to 74.0%.
- On CS-FLEURS, the prompt hurts: MER rises by 18.5 points (+11.2 to
  +27.5), mostly from left-out words (6,349 deletions against 3,186), while
  only 4 clips loop. English kept rises from 0.9% to 4.1%.

A prompt is a cheap way to keep English terms in Latin script in real
speech, if decoding is kept out of loops (for example with a limit on
repeated n-grams), but it does not fix English phrases inside Thai
sentences. The same run of Pathumma Whisper large-v3
(`pathumma-whisper-th-large-v3-prompt.toml`) has not been measured yet.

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
- The results files of these runs were written before `evaluate` stored
  each utterance's speaker. For the intervals, the speaker IDs were added
  from the prepared manifests by utterance ID; a new run of
  `benchmarks/public/run.sh` writes them itself.
- The prompt runs were made on 2026-12-08 with the same setup.
- Machine: Intel Core i5-12500H laptop, NVIDIA RTX 3060 Laptop GPU (6 GB),
  Windows 11, PyTorch 2.15 with CUDA 13.2, transformers 5.26.
  2026-12-06 and 2026-12-07; the last three runs (Pathumma on CS-FLEURS
  and language detection on both sets) after the others, with the same
  setup.
