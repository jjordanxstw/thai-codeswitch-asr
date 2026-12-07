---
# Dataset card template for the Hugging Face Hub. Copy this file to README.md
# in the dataset repository, fill in every [PLACEHOLDER], and delete these
# comment lines. Numbers come from `thai-codeswitch-asr validate-dataset`;
# never estimate them.
pretty_name: "[DATASET NAME]"
license: "cc-by-4.0"
language:
  - th
  - en
multilinguality: multilingual
task_categories:
  - automatic-speech-recognition
tags:
  - code-switching
  - thai
size_categories:
  - "[e.g. n<1K]"
configs:
  - config_name: default
    data_files:
      - split: test
        path: "[e.g. manifest-test.jsonl]"
---

# [DATASET NAME]

Thai speech with English words mixed in, as people speak at work, with
transcripts. Built to evaluate speech recognition on code-switched speech.

- **Version:** `[VERSION]` (Hub revision `[COMMIT OR TAG]`)
- **Code and metrics:** https://github.com/jjordanxstw/thai-codeswitch-asr
- **Contact:** `[EMAIL]`

## Dataset structure

Each record follows the manifest format in
[docs/dataset-format.md](https://github.com/jjordanxstw/thai-codeswitch-asr/blob/main/docs/dataset-format.md):

| Field | Description |
|---|---|
| `id` | Utterance ID |
| `audio` | Audio file, `[FORMAT]`, `[SAMPLE RATE]` Hz, mono |
| `text` | Transcript: Thai script, English terms in Latin script, numbers as digits |
| `speaker_id` | Random speaker ID |
| `split` | `train`, `validation` or `test` |
| `source` | `read`, `spontaneous` or `synthetic` |
| `prompt_id` | Prompt that was read, for read speech |
| `duration_seconds` | Length of the audio |

Speaker details (age range, self-described gender, region, device and
environment, all optional) are in `speakers.jsonl`.

## Splits

Splits are speaker-disjoint. The test split contains only real speech.

| Split | Utterances | Speakers | Hours | 0% | 1-20% | 21-50% | >50% |
|---|---|---|---|---|---|---|---|
| test | `[N]` | `[N]` | `[H]` | `[N]` | `[N]` | `[N]` | `[N]` |

The last four columns count utterances per English-density bucket, as
defined in the project's
[metrics specification](https://github.com/jjordanxstw/thai-codeswitch-asr/blob/main/docs/metrics.md).

## Collection

- **Speakers:** `[N]` adult volunteers aged 20 or older, recorded
  between `[DATES]`. Age ranges, genders and regions: `[SUMMARY]`.
- **Read speech:** prompt sentences written for the project and screened for
  personal information with `thai-codeswitch-asr check-prompts`.
- **Spontaneous speech:** `[DESCRIPTION, or "none in this version"]`.
- **Recording setup:** `[DEVICES AND ENVIRONMENTS]`.
- **Transcription:** following the project's
  [transcription guidelines](https://github.com/jjordanxstw/thai-codeswitch-asr/blob/main/docs/transcription-guidelines.md).
  `[WHO TRANSCRIBED, REVIEW PROCESS]`.
- **Synthetic speech:** `[TTS ENGINE, VERSION AND LICENSE, or "none"]`,
  from `synthesis.json`. Train split only.

## Consent and personal information

Every speaker gave informed, written consent to open publication, under
Thailand's Personal Data Protection Act. Speakers are identified only by
random IDs. Spontaneous recordings were reviewed, and personal information
was removed from the audio and transcripts. To have your recordings
removed, contact `[EMAIL]` with your speaker ID.

## Limitations

- `[SIZE]`: small test sets give wide confidence intervals; report them.
- Speakers and topics are not representative of all Thai speakers:
  `[KNOWN SKEWS, e.g. mostly Bangkok, mostly software jobs]`.
- Read speech is more fluent than spontaneous conversation.
- `[OTHER LIMITATIONS]`

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Synthetic clips,
if any, also follow the license of the TTS model that produced them.

## Changes

| Version | Date | Change |
|---|---|---|
| `[VERSION]` | `[DATE]` | First release |

Removals at a speaker's request are listed here, by speaker ID and version.

## Citation

```bibtex
[CITATION]
```
