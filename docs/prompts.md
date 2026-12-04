# Prompt sentences

Read speech is recorded from prompt sentences written for this project. This
page describes the prompt file and the checks it must pass before any
recording session.

## Format

A prompts file is JSON Lines (UTF-8), one prompt per line:

```json
{"id": "p_0001", "text": "เดี๋ยว deploy ขึ้น production ก่อน แล้วค่อย review PR นะ", "domain": "software"}
{"id": "p_0002", "text": "พรุ่งนี้ประชุม 9 โมง อย่าลืมเปิด Zoom", "domain": "meetings", "notes": "อ่าน Zoom ว่า ซูม"}
```

| Field | Required | Rule |
|---|---|---|
| `id` | yes | 1-64 characters: lower-case letters, digits, `_` and `-`; unique |
| `text` | yes | The sentence to read; not empty after normalization |
| `domain` | no | Topic, for example `software`, `finance` or `meetings` |
| `notes` | no | Reading hints for the speaker; not part of the transcript |

Other fields are errors. Read utterances in the manifest refer to their
prompt through `prompt_id` (see [dataset-format.md](dataset-format.md)).

## Writing guidelines

Prompts follow the same conventions as transcripts
([transcription-guidelines.md](transcription-guidelines.md)), so a
read-speech transcript only changes where the speaker departs from the
prompt.

- Write natural workplace Thai, the way people really speak, with English
  terms in Latin script (`deploy`, not `ดีพลอย`).
- Write numbers as digits, as the transcripts will, and write units and
  symbols that are read aloud as words (`50 เปอร์เซ็นต์`, not `50%`).
- Cover every English-density bucket, including some Thai-only control
  sentences (see [metrics.md](metrics.md), section 5).
- Never include names, phone numbers, e-mail or web addresses, ID numbers,
  account numbers or addresses, real or invented
  ([data-collection.md](data-collection.md)).
- Keep each prompt short enough to read in one breath, ideally under 15
  seconds.

## Checks

```bash
uv run thai-codeswitch-asr check-prompts prompts.jsonl --min-share 0.1
```

The command reports every problem with its line number and exits with
code 1 if there are any:

- **Format:** the fields above, and unique IDs.
- **Duplicates:** two prompts whose normalized text is the same.
- **Personal information:** text that looks like a phone number (Thai
  formats, also in Thai digits), an e-mail or web address, a Thai national
  ID number or a payment card number (both verified by checksum), any other
  number of 9 or more digits, a social media handle (`@name`), a title
  before a name (`นาย`, `นาง`, `นางสาว`, `ด.ช.`, `ด.ญ.`, `Mr.`, `Dr.`) or a
  house number (`บ้านเลขที่ 12/3`).
- **Transcription conventions:** tags or brackets, symbols that are read
  aloud (`%`, `฿`, `+`), times with a colon, abbreviations with dots,
  PAIYANNOI and hesitation sounds, as listed in
  [transcription-guidelines.md](transcription-guidelines.md#checks). The
  `notes` field is not checked.
- **Coverage:** each English-density bucket must hold at least the given
  share of the prompts (10% by default).

The personal-information patterns are deliberately broad, and they are a
screening aid, not a guarantee. Prompts are written for this project, so a
false alarm is fixed by rephrasing the prompt. A person still reviews every
prompt before recording, and every spontaneous recording before release.
