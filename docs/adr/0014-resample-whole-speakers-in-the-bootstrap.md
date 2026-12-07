# 14. Resample whole speakers in the bootstrap

- Status: Accepted
- Date: 2026-12-08
- Amends: [ADR 0012](0012-bootstrap-confidence-intervals.md)

## Context

[ADR 0012](0012-bootstrap-confidence-intervals.md) draws utterances one by
one and documents the intervals as a lower bound, because results files did
not store speakers. The public baselines showed how low that bound can be:
the 300 TVSpeech clips come from 18 videos, one speaker each, and up to 59
clips come from the same video. A model that struggles with one voice
struggles with all of its clips, so a draw of single utterances mixes the
voices far more evenly than another sample of 18 videos would.

Redrawing the TVSpeech baselines by video made the MER intervals two to
three times wider (Thonburian Whisper large-v3: 13.3-15.2% by utterance,
10.9-17.5% by video), while the ranking of the best model stayed the same.
The project's own test set will also have few speakers with many
utterances each.

## Decision

- `evaluate` writes the speaker ID of every utterance into `results.json`
  (`"speaker_id"` next to `"id"`).
- The `significance` functions take an optional `groups` argument, one
  speaker per utterance. A draw then picks as many speakers as there are,
  with replacement, and takes all of each speaker's utterances (a cluster
  bootstrap). The paired comparison draws the same speakers for both runs.
- `report` draws speakers by default when every results file gives them,
  and says so above the table, with the number of speakers.
  `--resample-by utterance` draws utterances instead. When a file has no
  speakers, for example one written by `score`, the report draws utterances
  and says why.

## Alternatives considered

- **Keep utterance draws and widen the intervals by a design effect.** Needs
  an estimate of the correlation within speakers, which is itself noisy
  with 18 speakers.
- **A mixed-effects model with a random effect per speaker.** Models the
  dependence properly, but it needs a statistics library and gives intervals
  for model parameters, not for the corpus rates the reports use.
- **Groups by recording session instead of speaker.** The manifest has no
  session field; in the project's own data a speaker records in one or two
  sessions, so speakers are close to sessions.

## Consequences

- Intervals reflect the number of speakers, not only the number of
  utterances: a test set with few speakers shows wide intervals, which is
  the honest answer.
- Results files written before this change have no speakers; their reports
  fall back to utterance draws and say so.
- With very few speakers (fewer than about 10), percentile intervals are
  rough; the report shows the speaker count so readers can judge. A run
  with a single speaker, such as a synthetic set with one voice, has
  nothing to draw from and falls back to utterance draws.
