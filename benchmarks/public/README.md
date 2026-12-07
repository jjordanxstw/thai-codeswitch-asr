# Baselines on public test sets

The project's own test set waits on recordings
([data-collection.md](../../docs/data-collection.md)). Until it exists, these
scripts measure the pinned baselines on two public Thai-English test sets
with the project's own `evaluate` and `report` commands. The results are in
[docs/public-baselines.md](../../docs/public-baselines.md). They are not the
project's benchmark: neither set was collected under its guidelines.

| Set | What it is | License | Clips used |
|---|---|---|---|
| [TVSpeech](https://huggingface.co/datasets/typhoon-ai/TVSpeech) | Real speech from Thai YouTube channels | CC BY 4.0 | 300 of 570: all 191 whose transcript has English, plus 109 Thai-only clips drawn at random (seed 0) |
| [CS-FLEURS](https://huggingface.co/datasets/byan/cs-fleurs), MMS test set | Synthetic Thai-English speech from MMS text-to-speech | CC BY-NC 4.0 | 345 of the 349 Thai-English clips |

## Reproducing

Needs an NVIDIA GPU with 6 GB or more and about 2 GB of disk for the data,
plus the models (about 15 GB in the Hugging Face cache).

```bash
uv sync --extra asr --extra hub
# The project pins the CPU build of PyTorch; replace it with a CUDA build
# that matches your driver, for example:
uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/cu132

uv run --no-sync python benchmarks/public/prepare.py --out data/public
bash benchmarks/public/run.sh data/public outputs/public
```

`prepare.py` downloads both sets into `data/public/raw` and converts them to
dataset releases (`docs/dataset-format.md`). Transcripts are brought in line
with the transcription guidelines where the scorer would treat them
differently anyway (noise tags and hesitation sounds dropped, dots taken
out of Thai abbreviations), and clips whose transcript still breaks a
convention are left out and listed. CS-FLEURS is synthetic speech, which
the format allows only in the train split, so it is evaluated with
`--split train`.

`run.sh` evaluates every config in `configs/`: GPU copies of
`configs/baselines/` (float16, batch 16, or 4 for the large models), and
one extra run of Whisper large-v3 that detects the language instead of
forcing the Thai token. It then writes `outputs/public/<set>-report.md`
with `report`, including 95% bootstrap intervals and a paired comparison
against the best run. On TVSpeech the intervals draw whole videos (one
speaker each); CS-FLEURS has a single synthetic voice, so its intervals
draw single utterances. A test checks that the copies match the
baselines.

On a laptop RTX 3060 (6 GB), the 16 runs take about 2 hours.
