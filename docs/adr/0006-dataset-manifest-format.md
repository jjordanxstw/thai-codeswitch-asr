# 6. Dataset manifest format

- Status: Accepted; the synthetic speech rule is tightened by
  [ADR 0009](0009-synthetic-training-speech-with-espeak-ng.md)
- Date: 2026-12-04

## Context

The evaluation and training sets need a file format before the first
recording, so recording sessions, the personal-information review and the
release all produce and check the same thing. The format has to:

- work with the Hugging Face Hub, where the data will live (ADR 0003);
- keep personal data out of the released files;
- make the rules from [data-collection.md](../data-collection.md) checkable
  by a program: speaker-disjoint splits, no synthetic speech in the test
  split, adults only;
- be readable and diff-friendly, and need no extra dependencies.

## Decision

- A release has a `manifest.jsonl` with one record per utterance and a
  `speakers.jsonl` with one record per speaker, next to an `audio/` folder.
  The fields are listed in [dataset-format.md](../dataset-format.md).
- Speakers are identified only by random IDs (`spk_` plus hexadecimal
  digits). Names, contact details and consent records stay out of the
  dataset.
- `source` records whether an utterance is read, spontaneous or synthetic,
  and read speech links to its prompt.
- The schema is strict: unknown fields are errors, so typos are caught.
- `thai_codeswitch_asr.manifest` validates every record and the rules that
  span records, and the `validate-dataset` command runs it.

## Alternatives considered

- **A CSV manifest.** Simple, but Thai text with commas and quotes needs
  careful escaping, and types (numbers, missing values) are ambiguous.
- **Hugging Face `audiofolder` metadata only.** Convenient for loading, but
  it does not describe speakers or enforce the split rules.
- **Speaker metadata inside each utterance record.** One file instead of
  two, but repeating it on every line invites inconsistencies and makes the
  personal-information review harder.
- **A schema library such as Pydantic or JSON Schema.** Good error messages,
  but it adds a runtime dependency for a few dozen lines of checks.

## Consequences

- The manifest doubles as a references file for `thai-codeswitch-asr score`.
- Hub datasets can be loaded with `datasets.load_dataset("json", ...)` and
  an audio column cast, without custom loading scripts.
- Adding a field means changing the schema, the validator and its tests
  together.
