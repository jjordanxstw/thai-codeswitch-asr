# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Typed package skeleton managed with uv, with Ruff, mypy, pytest and
  pre-commit.
- CI for lint, type checks and tests on Python 3.11 to 3.13, plus Dependabot.
- README, architecture overview, data collection policy, decision records and
  contributing guide.
- `normalize` module: removes invisible characters, repairs Thai typing
  variants, writes Thai digits as ASCII, lower-cases English, removes
  punctuation and normalizes spacing around Thai, Latin text and `ๆ`
  ([ADR 0004](docs/adr/0004-text-normalization-rules.md)).
- `tokens` module: splits text into Thai characters, English words and
  numbers, the units of the mixed error rate.
- `align` module: Levenshtein alignment with substitution, deletion and
  insertion counts, for scoring and error analysis.
- `docs/metrics.md`, the exact specification of normalization,
  tokenization and alignment.
