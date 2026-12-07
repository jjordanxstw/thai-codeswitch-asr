# Data collection policy

This policy applies to every recording in the evaluation and training sets.
It must be followed before any audio is recorded.

## Consent

- Every speaker gives informed, written consent before recording.
- The consent form explains the purpose of the project, that the dataset will
  be **published openly**, the license it will be released under, and how to
  withdraw.
- Only speakers aged 20 or older are recorded: the age of adulthood in
  Thai law, so no guardian's consent is needed
  ([ADR 0013](adr/0013-adult-speakers-cc-by-and-the-maintainer-as-data-controller.md)).
- The project maintainer, as an individual, is the data controller under
  the PDPA. Their contact details are on every consent form.
- Voice recordings of identifiable people are personal data under Thailand's
  Personal Data Protection Act (PDPA). The consent form and storage practices
  follow its requirements.
- A bilingual Thai and English consent form template is in
  [templates/consent-form.md](templates/consent-form.md).

## What is recorded

- **Read speech:** scripted prompts that mix Thai with English terms, written
  so they contain no personal information.
- **Spontaneous speech (optional):** short answers on given work topics, for
  example "describe your last project".

## Transcription

Transcripts follow the
[transcription guidelines](transcription-guidelines.md). An utterance that
cannot be transcribed with confidence is left out of the release rather
than guessed.

## Personal information

- Prompts never ask for names, phone numbers, addresses or ID numbers.
  `thai-codeswitch-asr check-prompts` screens them before every session
  ([prompts.md](prompts.md)).
- Spontaneous speech is reviewed before release. Any personal information is
  cut out of the audio and the transcript.
- Speakers are identified only by random IDs.

## Metadata

Collected per speaker, all optional except the ID:

| Field | Example |
|---|---|
| Speaker ID | `spk_7f3a` (random) |
| Age range | `25-34` |
| Gender | Self-described, or not given |
| Region or accent | `Bangkok`, `Northern` |
| Recording device and environment | `phone, quiet room` |

## Synthetic speech

- Synthetic clips are generated only with TTS engines whose licenses allow
  redistributing the audio without non-commercial terms. The current engine
  is eSpeak NG
  ([ADR 0009](adr/0009-synthetic-training-speech-with-espeak-ng.md),
  [synthetic-speech.md](synthetic-speech.md)).
- Synthetic clips are labelled as synthetic in the metadata.
- Synthetic clips are used for training only, never for validation or
  testing; the dataset validation enforces this.

## Storage and release

- Raw audio is never committed to git.
- Recordings stay in a private Hugging Face dataset repository until they
  have passed the personal-information review.
- Public releases are versioned, and each has a dataset card describing
  sources, speakers, splits and known limitations
  ([template](templates/dataset-card.md)).

## Withdrawal

A speaker can ask for their recordings to be removed at any time. They are
removed from the next dataset version, and the dataset card notes the change.

## License

Audio and transcripts are published under CC BY 4.0, which allows any use,
commercial use included, with attribution
([ADR 0013](adr/0013-adult-speakers-cc-by-and-the-maintainer-as-data-controller.md)).
The consent form says so before the speaker agrees.
