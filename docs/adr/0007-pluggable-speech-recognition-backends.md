# 7. Pluggable speech recognition backends

- Status: Accepted
- Date: 2026-12-04

## Context

Phase 3 benchmarks existing models on the evaluation set: Whisper variants
and Thai fine-tunes first, and later other model families (for example
CTC models such as wav2vec 2.0) and the LoRA adapters trained in Phase 4.
The code that runs a model has to:

- record exactly what produced every transcript: the model, its revision,
  the decoding options and the library versions (see the principles in
  [architecture.md](../architecture.md));
- give the same transcript for a clip no matter which other clips it is
  processed with, so batch size cannot change a result;
- run on a CPU, so anyone can reproduce a result without a GPU, while
  still allowing a GPU;
- keep the core library free of runtime dependencies, and core CI fast and
  free of PyTorch.

## Decision

- **A small backend interface.** `thai_codeswitch_asr.backends.AsrBackend`
  has two methods: `transcribe(clips)` returns one transcript per decoded
  16 kHz mono clip, and `describe()` returns a JSON-serializable
  description (model, requested and resolved revision, decoding options,
  device, library versions). Backends see only audio, never the reference
  or the utterance ID.
- **Backends are chosen by name.** The `type` key of a run config's
  `[backend]` table selects a factory in a registry. Each backend validates
  its own options strictly and imports its heavy dependencies only when it
  is created.
- **First backend: Whisper through Hugging Face Transformers**
  (`AutoModelForSpeechSeq2Seq`), so any Whisper checkpoint on the Hub works,
  including Thai fine-tunes.
  - Decoding is deterministic: greedy or beam search, never sampling.
  - Clips up to 30 seconds are decoded in batches. Longer clips are decoded
    one at a time with Whisper's long-form algorithm, because decoding them
    in a batch switches the whole batch to timestamp decoding and changes
    the transcripts of the short clips.
  - The model revision must be a commit hash or a tag (ADR 0003). A tag is
    resolved to its commit hash, which is recorded.
- **Audio decoding is separate from the backends.**
  `thai_codeswitch_asr.audio` decodes files with libsndfile (`soundfile`),
  averages channels and resamples with the SoX resampler (`soxr`). The
  wheels include libsndfile, so no system FFmpeg is needed.
- **An optional `asr` extra.** `pyproject.toml` gives tested version ranges
  and `uv.lock` pins exact versions. uv installs PyTorch from the CPU wheel
  index on every platform, so the locked environment is the same CPU
  environment everywhere. Results record the device, the precision and the
  library versions.
- **Two levels of tests.** Unit tests replace PyTorch, Transformers,
  soundfile and soxr with small fakes, so core CI covers all backend logic
  without them. An opt-in smoke test runs a real tiny Whisper model on
  synthetic audio in its own CI job.

## Alternatives considered

- **The Transformers ASR `pipeline`.** Less code, but it hides batching and
  its own chunked long-form decoding, which makes it harder to state and
  record exactly how each clip was decoded.
- **The `openai-whisper` package.** The reference implementation, but it
  only loads OpenAI checkpoints, while Thai fine-tunes are published in the
  Transformers format.
- **faster-whisper (CTranslate2).** Much faster on a CPU, but it needs
  converted models and gives slightly different results. It can be added
  later as another backend.
- **Decoding audio with `datasets` (torchcodec).** It needs FFmpeg
  libraries installed on the system.
- **PyTorch from PyPI.** On Linux it pulls several gigabytes of CUDA
  libraries into every install, including CI. Extras for specific
  accelerators (uv's conflicting extras) can be added in Phase 4, when GPU
  training needs them.
- **Skipping backend tests when PyTorch is missing.** Coverage would then
  depend on which extras happen to be installed.

## Consequences

- A new model family is one backend module and one registry entry; the
  metrics and reports do not change.
- Running on a GPU means installing a CUDA build of PyTorch over the locked
  CPU build. Results from a GPU in half precision can differ slightly from
  CPU results; the recorded device and precision make this visible.
- The fakes encode assumptions about the Transformers API. The smoke test
  catches changes when dependencies are updated.
- `uv.lock` is larger, because it pins PyTorch, Transformers and their
  dependencies.
