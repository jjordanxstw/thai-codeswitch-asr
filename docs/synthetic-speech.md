# Synthetic speech

Synthetic speech is text-to-speech (TTS) output used as extra **training**
data. It is never used for validation or testing: the manifest validation
rejects synthetic utterances outside the train split. The choice of engine
and its license are recorded in
[ADR 0009](adr/0009-synthetic-training-speech-with-espeak-ng.md).

## Setup

```bash
uv sync --extra tts               # soundfile, to write FLAC
sudo apt install espeak-ng        # or: brew install espeak-ng
```

On Windows, install eSpeak NG from its
[releases page](https://github.com/espeak-ng/espeak-ng/releases) and make
sure `espeak-ng` is on the `PATH`, or set `program` in the config.

## Synthesis configs

```toml
name = "espeak-ng-th"
speakers_per_prompt = 2   # how many speakers read each prompt (default 1)

[backend]
type = "espeak-ng"
voice = "th"              # eSpeak NG voice (default "th")
program = "espeak-ng"     # program name or path (default "espeak-ng")

[[speakers]]
variant = "m1"            # voice variant, such as m1-m7 or f1-f5 (default m1)
rate = 160                # words per minute, 80-450 (default 175)
pitch = 45                # 0-99 (default 50)
```

Each `[[speakers]]` table is one synthetic speaker. Speakers take turns, so
each reads about the same number of prompts. A speaker's ID is derived from
the engine, the voice and its settings, so the same settings give the same
ID in every release. [configs/synthesis/](../configs/synthesis/) holds a
config with four speakers.

## Synthesizing a release

```bash
uv run thai-codeswitch-asr synthesize configs/synthesis/espeak-ng-th.toml prompts.jsonl \
    --output-dir data/synthetic/espeak-ng-th
```

The command:

1. checks the prompts like `check-prompts` (format, duplicates, personal
   information, transcription conventions) and stops if there are problems;
2. reads every prompt with `speakers_per_prompt` speakers;
3. writes a release folder: `manifest.jsonl` (every utterance with
   `"source": "synthetic"`, `"split": "train"` and its `prompt_id`),
   `speakers.jsonl` (each voice and its settings, environment `synthetic`),
   `audio/<speaker>/<utterance>.flac` at the engine's sampling rate, and
   `synthesis.json` with the engine version, the config and its hash, the
   prompts file and its hash, and the code commit;
4. validates the release.

The output folder must be new or empty. `--limit N` reads only the first N
prompts. The transcript of each utterance is its prompt text, because the
engine reads exactly what it is given.

## Using synthetic speech

A synthetic release is a normal release folder, so `validate-dataset`
summarizes it, and fine-tuning mixes it with real speech at a chosen share
([training.md](training.md)). Synthetic clips may be published with the
dataset's training split once the dataset license is decided; the dataset
card must then name the engine and its version.

## Smoke test

`tests/test_tts_smoke.py` synthesizes three prompts with the shipped config
and the real eSpeak NG, then checks that the release validates and that its
FLAC audio has the recorded durations. It is skipped when eSpeak NG is not
installed:

```bash
uv sync --extra tts
uv run pytest -m tts
```
