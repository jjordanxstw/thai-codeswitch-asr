# 12. Bootstrap confidence intervals in reports

- Status: Accepted
- Date: 2026-12-07
- Amended by: [ADR 0014](0014-resample-whole-speakers-in-the-bootstrap.md)
  (whole speakers are drawn when results files give them)

## Context

`report` compares runs by their corpus MER and English-term recall. A test
set of a few hundred utterances is one sample of the speech a model could
meet, and a different sample would give somewhat different rates. Without a
measure of that spread, a reader cannot tell a real gap between two models
from luck in the choice of utterances, and the project's own test set will
be small (a few hours of speech).

The method must:

- work on the corpus rates the project already reports (total edits over
  total reference length, [ADR 0002](0002-mixed-error-rate-as-primary-metric.md)),
  which are ratios, not means of per-utterance values;
- compare two models on the same utterances, which is how baselines and
  fine-tuned models are compared;
- need no new dependency (the core package has none) and give the same
  report every time for the same files.

## Decision

`report` adds two sections, computed by the new `significance` module:

- **Confidence intervals:** for every run, a 95% percentile bootstrap
  interval of MER and of English-term recall. Each of 1000 draws picks as
  many utterances as the test set has, with replacement, and scores them as
  a corpus. Draws without a rate (no English term, for recall) are left
  out.
- **Paired comparison:** for runs on the same utterances, every run against
  the run with the lowest MER: the difference in MER in percentage points,
  its 95% interval and the share of draws in which the best run is lower.
  Both runs are scored on the same draws (Bisani and Ney, 2004), so the
  part of the spread that comes from some utterances being hard for every
  model cancels out.

Draws come from Python's `random.Random` with a seed (default 0), so the
same files give the same report. `--resamples N` sets the number of draws
(0 leaves both sections out) and `--seed` the seed.

## Alternatives considered

- **Mean and standard error of per-utterance rates.** Simple, but it weighs
  a one-word utterance as much as a long one, unlike the corpus rate
  ([metrics.md](../metrics.md)), and per-utterance MER can exceed 1.
- **Significance tests such as the matched-pairs sentence-segment word error
  test (MAPSSWE) or a sign test.** They give a p-value but no interval for
  the size of the gap, which is what a reader of a results table needs.
- **Blocks of utterances per speaker.** More honest, because utterances of
  one speaker are not independent, but results files do not store speaker
  IDs yet. The intervals are documented as a lower bound on the
  uncertainty; speaker blocks can be added when results files carry them.
- **NumPy or SciPy.** Faster, but a dependency for a few thousand sums; a
  report with eight runs of 1000 utterances takes a few seconds in pure
  Python.

## Consequences

- Reports show whether a gap between two models is larger than the noise
  of the test set, and the README can quote intervals with results.
- Intervals are too narrow when utterances share speakers or recordings;
  the documentation says so.
- Reports take longer: about a second per run of 1000 utterances.
