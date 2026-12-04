# Metrics specification

This document defines exactly how transcripts are compared. The code in
[`src/thai_codeswitch_asr/`](../src/thai_codeswitch_asr/) implements it, and
the unit tests check every rule listed here. The reasons behind the rules are
in [ADR 0002](adr/0002-mixed-error-rate-as-primary-metric.md) and
[ADR 0004](adr/0004-text-normalization-rules.md).

## 1. Normalization

References and hypotheses both go through
`thai_codeswitch_asr.normalize.normalize()`. It applies these steps in
order; each step is also available as its own function.

| # | Step | Function | Example |
|---|---|---|---|
| 1 | Remove invisible format characters | `remove_format_characters` | `ไป`+ZWSP+`ทำงาน` → `ไปทำงาน` |
| 2 | Fold full-width ASCII forms | `fold_fullwidth` | `ＡＰＩ` → `API` |
| 3 | Lower-case | `lowercase` | `Deploy` → `deploy` |
| 4 | Compose to Unicode NFC | `to_nfc` | `e`+U+0301 → `é` |
| 5 | Write digits as ASCII | `to_ascii_digits` | `๒๕๖๙` → `2569` |
| 6 | Replace punctuation and symbols with spaces | `remove_punctuation` | `ok,thanks` → `ok thanks` |
| 7 | Repair Thai typing variants | `fix_thai_typing_errors` | `เเก้` → `แก้` |
| 8 | Normalize spacing | `normalize_spacing` | `ใช้api` → `ใช้ api` |

### 1.1 Format characters

Every character in Unicode category Cf is deleted. This includes the
zero-width space (U+200B), zero-width non-joiner and joiner (U+200C,
U+200D), word joiner (U+2060), byte order mark (U+FEFF), soft hyphen
(U+00AD) and bidirectional marks. This runs before NFC, because an invisible
character between two combining marks stops NFC from putting them in order.

### 1.2 Full-width forms, case and NFC

- Full-width ASCII forms (U+FF01 to U+FF5E) become the matching ASCII
  characters.
- Text is lower-cased with Python's `str.lower()`. Thai has no case.
- Text is composed to NFC. NFKC is not used, because it rewrites SARA AM
  (`ำ`) as NIKHAHIT plus SARA AA.

### 1.3 Digits

Every Unicode decimal digit (category Nd) becomes the ASCII digit with the
same value, so `๐`-`๙` become `0`-`9`. Superscripts and fractions are not
decimal digits; step 6 removes them.

### 1.4 Punctuation and symbols

Every character that is not a letter (category L), a combining mark (M), a
decimal digit (Nd) or whitespace becomes a space. Exceptions:

| Rule | Example |
|---|---|
| A comma between digits, followed by exactly three digits, is removed | `1,500,000` → `1500000` |
| A point between two digits is kept | `3.5`, `v2.0.1` |
| An apostrophe (`'` or `’`) between two word characters is removed | `don't` → `dont` |
| PAIYANNOI (`ฯ`) is treated as punctuation | `กรุงเทพฯ` → `กรุงเทพ` |

MAIYAMOK (`ๆ`) is a letter and is kept. Symbols are not read out:
`50%` becomes `50`, and `฿100` becomes `100`.

### 1.5 Thai typing variants

These sequences look the same on screen as the standard spelling, but are
different strings. They are rewritten into the standard encoding:

| Typed | Becomes |
|---|---|
| SARA E twice (`เเ`) | SARA AE (`แ`) |
| NIKHAHIT + SARA AA, optionally with a tone mark between them | tone mark + SARA AM (`ำ`) |
| SARA AM + tone mark | tone mark + SARA AM |
| Tone mark or THANTHAKHAT + above or below vowel | vowel + tone mark or THANTHAKHAT |
| The same combining mark twice in a row | the mark once |

The rewrites, followed by NFC, repeat until nothing changes, so the result
does not depend on the order in which the errors occur.

### 1.6 Spacing and MAIYAMOK

- Thai written directly next to Latin letters or digits is separated from
  them by one space: `deployขึ้นproduction` → `deploy ขึ้น production`.
- MAIYAMOK gets one space on each side, as the Royal Institute recommends:
  `เด็กๆชอบ` → `เด็ก ๆ ชอบ`. It is not expanded into the repeated word,
  because that needs a word segmenter (see ADR 0004).
- All whitespace runs become one space, and the text is trimmed.
- Spaces between Thai words are kept. They do not affect any metric,
  because spaces are not scored.

### 1.7 Guarantees

The unit tests check, including with randomly generated text, that the
normalized text:

- is unchanged by a second normalization (the function is idempotent);
- is in NFC and lower case;
- contains no format characters, no non-ASCII digits, no leading or trailing
  whitespace, and no whitespace other than single spaces.

### 1.8 Known limitations

- A repetition written out (`ดีดี`) and one written with MAIYAMOK (`ดีๆ`)
  are different.
- Numbers are not verbalized: `100` and `ร้อย` are different.
- Terms that differ only in symbols, such as `C++` and `C#`, both become
  `c`.

## 2. Tokenization

`thai_codeswitch_asr.tokens.tokenize()` splits normalized text into the
units that the mixed error rate counts:

| Kind | Unit | Examples |
|---|---|---|
| `thai` | One Thai code point: consonant, vowel, tone mark or sign | `น้ำ` → `น`, `้`, `ำ` |
| `latin` | A word containing at least one Latin letter | `deploy`, `covid19`, `v2.0.1` |
| `number` | A word of digits, with decimal points between digits | `2026`, `3.5` |
| `other` | A word in another script, or a leftover symbol | `привет` |

- A word is a maximal run of letters, digits and combining marks that are
  not Thai. A point between two digits stays inside the word.
- Whitespace separates tokens and is never a token itself.
- Thai is counted per code point, not per grapheme cluster, so a wrong or
  missing tone mark is one error. This matches how character error rate is
  usually computed for Thai.
- Latin-script words are treated as English. Normalization has already
  lower-cased them.

Example: `ใช้ api 2 ตัว` gives `ใ`, `ช`, `้`, `api`, `2`, `ต`, `ั`, `ว`
(eight tokens: six Thai, one Latin, one number).

## 3. Alignment

`thai_codeswitch_asr.align.align()` aligns the reference and hypothesis
sequences with the Levenshtein algorithm. Every substitution, deletion and
insertion costs 1, and a match costs 0. The result lists each aligned pair:

| Operation | Meaning |
|---|---|
| match | The hypothesis has the reference item |
| substitution | The hypothesis has a different item in its place |
| deletion | The reference item is missing from the hypothesis |
| insertion | The hypothesis has an extra item |

When several alignments have the same minimum cost, the backtrace from the
end of both sequences prefers a match or substitution, then a deletion, then
an insertion, so results are deterministic. The totals do not depend on this
choice; only which items are reported as errors can change.

`EditCounts` holds the four counts. From them:

- reference length N = matches + substitutions + deletions;
- errors = substitutions + deletions + insertions;
- error rate = errors / N. It is undefined (`None`) when N is 0, and it can
  exceed 1 when there are many insertions.

## 4. Per-utterance metrics

All metrics are computed on normalized text, by `thai_codeswitch_asr.metrics`.
`score_utterance()` computes all of them at once.

### 4.1 Mixed error rate (MER)

The primary metric. Both texts are tokenized as in section 2, aligned as in
section 3, and

```text
MER = (substitutions + deletions + insertions) / reference tokens
```

Thai counts per character and English per word, so a wrong English word is
one error, while an English word spelled in Thai script costs much more:
`deploy ก่อน` against `ดีพลอย ก่อน` is 1 substitution and 5 insertions over
5 reference tokens, an MER of 1.2.

### 4.2 Character error rate (CER)

For comparison with Thai-only benchmarks. The units are every character
except whitespace, for Thai and English alike:

```text
CER = (substitutions + deletions + insertions) / reference characters
```

Whitespace is ignored because Thai spacing varies between annotators and
models. As a result, `set up` and `setup` have a CER of 0 (MER still counts
them as different words).

### 4.3 English-term recall and precision

English terms are the `latin` tokens of the normalized text. Matching
ignores order, and each occurrence can be matched once: for every distinct
term, the number of matches is the smaller of its counts in the reference
and the hypothesis.

```text
recall    = matched terms / English terms in the reference
precision = matched terms / English terms in the hypothesis
```

A term only matches when written in Latin script: `ดีพลอย` does not match
`deploy`, and neither does a translation. Recall is undefined when the
reference has no English terms, and precision when the hypothesis has none.
Missed terms are the reference terms left unmatched, in reference order;
the report lists them for error analysis.

### 4.4 Empty references

If the normalized reference has no tokens, MER, CER and recall are
undefined (`None` in Python, `null` in JSON). Insertions in such an
utterance still count towards the corpus totals (section 6).

## 5. English density

English density measures how much of the **reference** is English, using
the share of letters
([ADR 0005](adr/0005-measure-english-density-by-character-share.md)):

```text
density = Latin letters / (Latin letters + Thai characters)
```

Thai characters are counted as in section 2. Digits, spaces and other
scripts are not counted. A reference with neither has density 0. Example:
`deploy ก่อน` has 6 Latin letters and 4 Thai characters, a density of 0.6.

Each utterance falls into one bucket:

| Bucket | Density |
|---|---|
| `0%` | exactly 0 |
| `1-20%` | above 0, up to and including 0.2 |
| `21-50%` | above 0.2, up to and including 0.5 |
| `>50%` | above 0.5 |

## 6. Corpus aggregation

`thai_codeswitch_asr.scoring.score_corpus()` scores a list of
`(utterance ID, reference, hypothesis)` triples. Corpus metrics add up the
counts of every utterance first, then divide:

```text
corpus MER    = sum of MER errors over all utterances / sum of reference tokens
corpus CER    = sum of CER errors / sum of reference characters
corpus recall = sum of matched terms / sum of English reference terms
```

They are **not** the mean of the per-utterance rates, which would let a
one-word utterance weigh as much as a long one. For example, one error in a
one-token utterance and no errors in a ten-token utterance give a corpus MER
of 1/11, not 0.5.

The same totals are computed for each English-density bucket (section 5),
grouping utterances by the density of their reference. Every bucket is
reported, even when it is empty, and the bucket totals add up to the overall
totals. Utterances with an empty reference are counted separately as
`empty_references`; their insertions count towards the totals.
