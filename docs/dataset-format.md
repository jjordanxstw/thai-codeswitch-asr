# Dataset format

Each dataset release has two JSON Lines files (UTF-8, one JSON object per
line) next to its audio folder:

```text
manifest.jsonl     one record per utterance
speakers.jsonl     one record per speaker
audio/             audio files, referenced from the manifest
```

The audio and both files live in a Hugging Face dataset repository, never in
git ([ADR 0003](adr/0003-keep-data-and-models-on-hugging-face-hub.md)). The
format is described in [ADR 0006](adr/0006-dataset-manifest-format.md) and
checked by:

```bash
uv run thai-codeswitch-asr validate-dataset manifest.jsonl --speakers speakers.jsonl
```

The manifest also works directly as the references file of
`thai-codeswitch-asr score`, because it has `id` and `text` fields.

## Manifest

```json
{"id": "utt_0001", "audio": "audio/spk_7f3a/utt_0001.flac", "text": "เดี๋ยว deploy ขึ้น production ก่อน", "speaker_id": "spk_7f3a", "split": "test", "source": "read", "prompt_id": "p_0001", "duration_seconds": 3.8}
```

| Field | Required | Rule |
|---|---|---|
| `id` | yes | 1-64 characters: lower-case letters, digits, `_` and `-`; unique |
| `audio` | yes | Relative path inside the dataset, with `/`; no `..`; ends in `.flac`, `.wav`, `.mp3`, `.ogg` or `.opus` |
| `text` | yes | The transcript, following the [transcription guidelines](transcription-guidelines.md); not empty after normalization, and free of the written forms they rule out (tags, symbols read aloud, times with a colon, abbreviations with dots, PAIYANNOI, hesitation sounds) |
| `speaker_id` | yes | `spk_` followed by 4-32 random hexadecimal digits; never derived from a name |
| `split` | yes | `train`, `validation` or `test` |
| `source` | yes | `read`, `spontaneous` or `synthetic` |
| `prompt_id` | for `read` | ID of the prompt that was read |
| `duration_seconds` | no | Positive number |

Any other field is an error, so a misspelled field name is caught.

## Speakers

```json
{"speaker_id": "spk_7f3a", "age_range": "25-34", "gender": "female", "region": "Bangkok", "device": "phone", "environment": "quiet room"}
```

| Field | Required | Rule |
|---|---|---|
| `speaker_id` | yes | Same format as in the manifest; unique |
| `age_range` | no | `20-24`, `25-34`, `35-44`, `45-54`, `55-64` or `65+` (speakers are 20 or older) |
| `gender` | no | Self-described text; leave out if not given |
| `region` | no | Region or accent, for example `Bangkok` or `Northern` |
| `device` | no | Recording device, for example `phone` |
| `environment` | no | Recording environment, for example `quiet room` |

Names, contact details and consent records are never stored in these
files. Consent forms are kept privately, linked to the random speaker ID.

## Rules across records

- Utterance IDs are unique, and so are speaker IDs.
- Each speaker appears in exactly one split, so the test set measures new
  voices.
- Synthetic speech is only in the train split, never in validation or test
  ([ADR 0009](adr/0009-synthetic-training-speech-with-espeak-ng.md)).
- When a speakers file is given, every speaker in the manifest is listed in
  it.

`validate-dataset` reports every problem with its file and line, and exits
with code 1 if there are any. For a valid dataset it prints, per split, the
number of utterances and speakers, the total duration and the number of
utterances in each English-density bucket.
