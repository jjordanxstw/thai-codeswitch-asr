# 9. Synthetic training speech with eSpeak NG

- Status: Accepted
- Date: 2026-12-05

## Context

The roadmap adds synthetic speech to the training data, and the
[data collection policy](../data-collection.md) sets the rules: only
text-to-speech (TTS) engines whose licenses allow it, synthetic clips
labelled as such, and never used for testing. Synthetic clips may be
released in the training split of the dataset, so the license must allow
redistributing the audio, including commercially: a non-commercial term
would conflict with the planned open dataset license (still an open
decision).

The engine also has to speak Thai sentences that contain English words, run
on a CPU, and give the same audio for the same input.

Licenses were checked on 2026-12-05:

| Engine | License of what matters | Verdict |
|---|---|---|
| Meta MMS-TTS Thai (`facebook/mms-tts-tha`) | Model: CC BY-NC 4.0 | Non-commercial: rejected |
| Piper, voice `th_TH-tsync2-medium` | Voice trained on TSync2 data under CC BY-NC-SA 3.0 (its model card) | Non-commercial: rejected |
| KhanomTan TTS v1.1 (YourTTS) | Model card says Apache-2.0, but lists no Thai speaker, names TSync corpora as training data, and v1.0 was CC BY-NC-SA 3.0 | Unclear provenance: rejected for published data |
| Coqui XTTS v2 | Coqui Public Model License | Non-commercial: rejected |
| Cloud services (Google, Azure, Edge read-aloud) | Terms of service; accounts needed | Redistribution unclear, not reproducible: rejected |
| Kokoro | Apache-2.0 | No Thai voice |
| eSpeak NG 1.52 | Program: GPL-3.0-or-later | Accepted, see below |

eSpeak NG is a formant synthesizer: it computes audio from pronunciation
rules instead of replaying recorded voices, so its output contains no one's
recordings. Its Thai voice switches to English pronunciation for
Latin-script words (`เดี๋ยว deploy ขึ้น production` is read with an English
`deploy`). The GNU GPL FAQ states that the output of a program is not, in
general, covered by the copyright on the program's code; the exception, a
program that copies parts of itself into its output, does not apply to
synthesized samples.

## Decision

- **eSpeak NG is the first TTS backend.** It runs as an external program
  installed with the system package manager; this project neither links
  nor distributes it. The engine version is recorded with every release.
- **TTS engines are pluggable.** `thai_codeswitch_asr.tts.TtsBackend`
  (`describe`, `check_speaker`, `synthesize`) and a registry by `type`,
  like the speech recognition backends of ADR 0007. A new engine is added
  only if its license allows redistributing the audio without
  non-commercial terms, recorded in a new ADR.
- **Synthetic speakers are voice settings:** voice variant, speaking rate
  and pitch, listed as `[[speakers]]` in a synthesis config. Their speaker
  IDs are derived from the settings, so the same voice keeps its ID; they
  belong to no person.
- **The `synthesize` command** checks the prompts with `check-prompts`
  first, writes a release folder (manifest, speakers, FLAC audio and a
  `synthesis.json` provenance file) and validates it.
- **Synthetic speech is allowed in the train split only.** This tightens
  [ADR 0006](0006-dataset-manifest-format.md), which only kept it out of
  the test split: the validation split is used to choose models, so it
  must be real speech too. `validate-dataset` and the dataset loader
  enforce it.
- FLAC is written with `soundfile`, in the optional `tts` extra.

## Alternatives considered

- **A neural Thai voice under a non-commercial license**, used only
  privately. Much more natural speech, but clips could never be released
  and the ablations could not be reproduced by others.
- **Training a Thai TTS model on our own consented recordings.** Clean
  licensing, but it needs far more recorded speech than the evaluation set
  will have, and the consent form would have to cover voice cloning.
- **Splitting sentences by script and using a separate English engine.**
  eSpeak NG already switches language inside a sentence, and splitting
  adds unnatural pauses at every switch.

## Consequences

- The speech is clearly robotic, so models can learn shortcuts from it.
  Phase 4 measures this directly: synthetic share is an ablation, and
  evaluation uses real speech only.
- eSpeak NG's Thai pronunciation rules are imperfect; synthetic clips are
  for teaching English terms in Latin script, not for Thai pronunciation.
- Whether synthetic clips are published with the dataset follows the
  dataset license decision, which is still open. The reasoning above is
  an engineering judgement, not legal advice.
