# 5. Measure English density by character share

- Status: Accepted
- Date: 2026-12-04

## Context

Results are broken down by how much English each utterance contains, in the
buckets 0%, 1-20%, 21-50% and over 50% (see the README and
[ADR 0002](0002-mixed-error-rate-as-primary-metric.md)). That needs a
definition of "how much English" that:

- reflects how much of the utterance is spoken in English;
- does not need a Thai word segmenter, for the same reasons as MER;
- is computed from the reference transcript alone, so every model is
  grouped the same way.

Counting MER tokens does not work: Thai counts one token per character and
English one per word, so `deploy ขึ้น production ก่อน` would count as 2
English tokens out of 10, although most of it is spoken in English. Counting
words would need a Thai segmenter.

## Decision

English density is the share of letters that are English:

```text
density = Latin letters / (Latin letters + Thai characters)
```

measured on the normalized reference. Thai characters are code points
(consonants, vowels and marks), the same units MER uses. Digits, spaces and
other scripts are not counted. A reference with neither Latin letters nor
Thai has density 0.

Buckets use these exact ranges: `0%` is exactly 0, `1-20%` is above 0 up to
and including 0.2, `21-50%` is above 0.2 up to and including 0.5, and `>50%`
is above 0.5.

## Alternatives considered

- **Share of MER tokens.** Consistent with the MER denominator, but it
  under-counts English several times over, so the upper buckets
  would stay almost empty.
- **Share of words, with a Thai segmenter.** Closer to how people describe
  code-switching, but the result depends on the segmenter and adds a heavy
  dependency.
- **Share of speaking time from forced alignment.** The most direct measure,
  but it needs audio and an aligner, and is not available for text-only
  prompts.

## Consequences

- Thai and English both average about three characters per syllable, so the
  character share is a fair, segmenter-free estimate of the share of
  speaking time.
- The same definition works for recorded references and for prompt
  sentences before they are recorded, which helps balance the evaluation
  set across buckets.
- Long English words weigh more than short ones. This is intended, because
  they also take longer to say.
