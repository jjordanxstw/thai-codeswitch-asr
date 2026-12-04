# 2. Mixed error rate as the primary metric

- Status: Accepted
- Date: 2026-12-04

## Context

Thai is written without spaces between words, so word error rate (WER)
depends on which word segmenter splits the text, and different segmenters
give different numbers for the same output. English words inside Thai
sentences add a second problem: a model may write them in Latin script
("deploy"), spell them in Thai script ("ดีพลอย") or translate them.

We need a metric that is stable across segmenters and still punishes wrong
English terms.

## Decision

- **Primary metric: mixed error rate (MER).** Text is tokenized into Thai
  characters and English words, and MER is the edit distance over that token
  sequence divided by the reference length. This follows common practice in
  code-switching ASR research, for example Mandarin-English.
- **Secondary metrics:**
  - character error rate (CER), for comparison with Thai-only benchmarks;
  - English-term recall: the share of English reference words that appear
    correctly, in Latin script, in the output;
  - WER with one fixed Thai segmenter, reported only for comparison with other
    Thai benchmarks.
- All metrics are computed after the shared text normalization.
- Every metric is also reported per English-density bucket.

## Alternatives considered

- **WER only.** Familiar, but the result depends on the segmenter, and errors
  inside long Thai words are under-counted.
- **CER only.** Stable, but an English word written in Thai script still
  matches many characters' worth of sound, so wrong English terms are
  under-penalised.

## Consequences

- Normalization rules must be specified and unit-tested before any results
  are reported.
- Results are comparable across models no matter how they segment Thai.
- English-term recall needs a reliable way to find English words in the
  reference, which canonical Latin-script transcripts make simple.

## Implementation notes

Accepted with Phase 1, which implements MER, CER and English-term recall as
specified in [metrics.md](../metrics.md):

- CER ignores whitespace, because Thai spacing varies between annotators
  and models ([ADR 0004](0004-text-normalization-rules.md)).
- English-term recall matches terms regardless of order, and each
  occurrence counts once. English-term precision is reported next to it,
  so a model cannot raise recall by writing Thai words in Latin script.
- English density is defined in
  [ADR 0005](0005-measure-english-density-by-character-share.md).
- WER with a fixed Thai segmenter is not implemented yet. It will be added
  in an optional dependency group when results are compared with other
  Thai benchmarks.
