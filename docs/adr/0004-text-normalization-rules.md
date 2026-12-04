# 4. Text normalization rules

- Status: Accepted
- Date: 2026-12-04

## Context

Every metric in this project compares two strings, so any difference in how
the same words are written is counted as a recognition error unless it is
normalized away first. Thai adds problems that general-purpose ASR
normalizers do not handle:

- Web text often contains invisible zero-width spaces used as word breaks.
- The same visible text can be typed in several ways: two SARA E (`เเ`) for
  SARA AE (`แ`), NIKHAHIT plus SARA AA (`ํา`) for SARA AM (`ำ`), or a tone
  mark before a vowel mark instead of after it.
- Numbers may be written with Thai digits (`๒๕๖๙`) or ASCII digits (`2569`).
- The repetition mark MAIYAMOK (`ๆ`) is written with or without spaces
  (`ดีๆ`, `ดี ๆ`), and it stands for a repeated word.
- Spaces separate phrases, not words, and annotators and models place them
  differently.

Normalization must treat references and hypotheses the same way, give the
same result when applied twice, and work without a Thai word segmenter or any
runtime dependency.

## Decision

Both references and hypotheses go through one function,
`thai_codeswitch_asr.normalize.normalize()`, which applies these rules in
order (the exact specification is in [metrics.md](../metrics.md)):

1. Remove invisible format characters (Unicode category Cf).
2. Fold full-width ASCII forms to ASCII.
3. Lower-case.
4. Compose to Unicode NFC. NFC is used, not NFKC, because NFKC splits SARA
   AM into two characters.
5. Write all decimal digits, Thai digits included, as ASCII digits.
6. Replace punctuation and symbols with spaces. A comma that groups
   thousands is removed, a point between digits is kept, an apostrophe
   inside a word is removed, and PAIYANNOI (`ฯ`) counts as punctuation.
7. Repair common Thai typing variants into the standard encoding.
8. Put one space between Thai and Latin text or digits, and one space on
   each side of MAIYAMOK; collapse all other whitespace.

Two decisions need explaining:

- **MAIYAMOK is kept as its own character, not expanded.** Expanding `ดีๆ`
  into `ดีดี` needs a word segmenter to find which word is repeated
  (`เด็กๆ` repeats `เด็ก`, not `ก`), and a wrong expansion would be scored as
  a recognition error. Keeping the mark is exact and needs no extra tools.
- **Spaces are kept in the normalized text but are never scored.** The
  normalized text stays readable and usable as a training target, while the
  metrics ignore space placement (see [metrics.md](../metrics.md)).

Numbers are not converted to words or the other way round: `100` and
`ร้อย` stay different. The
[transcription guidelines](../transcription-guidelines.md) ask for digits.

## Alternatives considered

- **Remove MAIYAMOK.** This would hide real errors, such as a model leaving
  out the repetition.
- **NFKC instead of NFC.** It also folds full-width forms and ligatures, but
  it changes Thai spelling by decomposing SARA AM.
- **Delete punctuation instead of replacing it with a space.** This would
  join words: `ok,thanks` would become `okthanks`.
- **Verbalize numbers and symbols** (`100` to `หนึ่งร้อย`, `%` to
  `เปอร์เซ็นต์`). Thai number reading depends on context (years, phone
  numbers, prices), so this is left for a later, optional rule.
- **An existing normalizer**, such as Whisper's English normalizer or
  PyThaiNLP's `normalize`. Neither handles both scripts together, and
  either would add a runtime dependency whose behaviour can change between
  versions.

## Consequences

- Text that differs only in encoding, case, digits, punctuation or spacing
  gets identical scores.
- A repetition written out (`ดีดี`) and one written with MAIYAMOK (`ดีๆ`)
  still count as different. This is a known limitation.
- Terms that differ only in symbols, such as `C++` and `C#`, both become
  `c`.
- Number format mismatches (`100` against `ร้อย`) count as errors, so
  transcripts must follow the digit convention.
- Changing a rule changes every reported score, so rule changes are recorded
  in the changelog and results record the package version.
