# 3. Keep data and models on the Hugging Face Hub

- Status: Accepted
- Date: 2026-12-04

## Context

Audio datasets and model weights are large, change between versions and must
be shareable. Git is a poor fit for large binary files, and putting
recordings in a code repository makes it hard to control access before the
personal-information review.

## Decision

- Datasets and models live in Hugging Face Hub repositories: private while
  under review, public once released.
- Code refers to an exact dataset or model **revision** (a commit hash or tag),
  never just "latest".
- `.gitignore` excludes audio files, model weights and local data folders.

## Alternatives considered

- **Git LFS.** Keeps everything in one place, but storage and bandwidth limits
  are tight, and access control is all-or-nothing with the code.
- **DVC with cloud storage.** Strong versioning, but more infrastructure to run
  and less discoverable for other researchers than the Hub.

## Consequences

- Results can be reproduced by anyone with the code and Hub access.
- Releasing the dataset is a visibility change on the Hub, not a migration.
- Contributors need a Hugging Face account to work with private data.
