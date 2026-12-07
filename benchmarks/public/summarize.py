"""Print the tables of docs/public-baselines.md from the results of run.sh.

    uv run python benchmarks/public/summarize.py outputs/public

Reads ``<folder>/<set>/<run>/results.json`` for both test sets and prints,
as Markdown: MER and English-term recall of every run on both sets with
their 95% bootstrap intervals, MER by English density, and the effect of
the Thai language token on Whisper large-v3. The intervals draw whole
speakers when a run has two or more, as ``report`` does (ADR 0014).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from thai_codeswitch_asr.metrics import DensityBucket
from thai_codeswitch_asr.report import format_rate, markdown_table
from thai_codeswitch_asr.results import Run, load_run
from thai_codeswitch_asr.significance import Interval, interval, mer_ratio, term_recall_ratio

SETS = {"tvspeech300": "TVSpeech", "csfleurs": "CS-FLEURS"}
MODELS = {
    "whisper-small": "Whisper small (244M)",
    "whisper-medium": "Whisper medium (769M)",
    "whisper-large-v3-turbo": "Whisper large-v3 turbo (809M)",
    "whisper-large-v3": "Whisper large-v3 (1.55B)",
    "whisper-th-medium-combined": "Thonburian Whisper medium (769M)",
    "whisper-th-large-v3-combined": "Thonburian Whisper large-v3 (1.55B)",
    "pathumma-whisper-th-large-v3": "Pathumma Whisper large-v3 (1.55B)",
}
EXTRA = "whisper-large-v3-auto"


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}"


def with_interval(rate: float | None, found: Interval | None) -> str:
    if rate is None or found is None:
        return "n/a"
    return f"{percent(rate)} ({percent(found.low)}-{percent(found.high)})"


def speaker_groups(run: Run) -> list[str] | None:
    """The speaker of every utterance, or None to draw single utterances."""
    if run.speakers is None:
        return None
    groups = [run.speakers[key] for key in run.corpus.utterances]
    return groups if len(set(groups)) > 1 else None


def mer_cell(run: Run) -> str:
    scores = list(run.corpus.utterances.values())
    found = interval(scores, mer_ratio, groups=speaker_groups(run))
    return with_interval(run.corpus.overall.mer.error_rate, found)


def recall_cell(run: Run) -> str:
    scores = list(run.corpus.utterances.values())
    found = interval(scores, term_recall_ratio, groups=speaker_groups(run))
    return with_interval(run.corpus.overall.terms.recall, found)


def real_time_factor(run: Run) -> str:
    runtime = run.metadata.get("runtime", {})
    factor = runtime.get("real_time_factor") if isinstance(runtime, dict) else None
    return f"{factor:.3f}" if isinstance(factor, int | float) else "n/a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="output folder of run.sh")
    args = parser.parse_args()
    runs = {
        (dataset, model): load_run(path)
        for dataset in SETS
        for model in [*MODELS, EXTRA]
        if (path := args.folder / dataset / model / "results.json").exists()
    }

    rows = []
    for model, label in MODELS.items():
        cells = [label]
        for dataset in SETS:
            run = runs.get((dataset, model))
            cells += [mer_cell(run), recall_cell(run)] if run else ["not run", "not run"]
        tv = runs.get(("tvspeech300", model))
        cells.append(real_time_factor(tv) if tv else "n/a")
        rows.append(cells)
    header = ["Model"]
    for name in SETS.values():
        header += [f"{name} MER (%)", f"{name} English kept (%)"]
    header.append("RTF, TVSpeech")
    print("## Results\n")
    print("\n".join(markdown_table(header, rows)))

    print("\n## MER by English density (%)\n")
    for dataset, name in SETS.items():
        present = [model for model in MODELS if (dataset, model) in runs]
        if not present:
            continue
        first = runs[(dataset, present[0])]
        header = [
            "Model",
            *(
                f"{bucket.value} ({first.corpus.by_bucket[bucket].utterances})"
                for bucket in DensityBucket
                if first.corpus.by_bucket[bucket].utterances
            ),
        ]
        rows = []
        for model in present:
            buckets = runs[(dataset, model)].corpus.by_bucket
            rows.append(
                [MODELS[model]]
                + [
                    percent(buckets[bucket].mer.error_rate)
                    for bucket in DensityBucket
                    if first.corpus.by_bucket[bucket].utterances
                ]
            )
        print(f"{name}, utterances per bucket in brackets:\n")
        print("\n".join(markdown_table(header, rows)))
        print()

    print("## The Thai language token, Whisper large-v3\n")
    rows = []
    for model, label in (("whisper-large-v3", "Thai token"), (EXTRA, "Language detected")):
        cells = [label]
        for dataset in SETS:
            run = runs.get((dataset, model))
            cells += [mer_cell(run), recall_cell(run)] if run else ["not run", "not run"]
        rows.append(cells)
    header = ["Decoding"]
    for name in SETS.values():
        header += [f"{name} MER (%)", f"{name} English kept (%)"]
    print("\n".join(markdown_table(header, rows)))
    print(f"\nRates in %, with 95% bootstrap intervals; {format_rate(None)} = no rate.")


if __name__ == "__main__":
    main()
