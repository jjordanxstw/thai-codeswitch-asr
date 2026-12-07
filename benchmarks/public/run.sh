#!/usr/bin/env bash
# Evaluates every config in benchmarks/public/configs on both public test sets,
# then writes one comparison report per test set. Needs a CUDA GPU and the
# releases written by prepare.py. Runs whose results.json exists are skipped,
# so the script can be started again after an interruption.
#
#   bash benchmarks/public/run.sh [data folder, default data/public] [output folder, default outputs/public]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
data="${1:-data/public}"
out="${2:-outputs/public}"
# --no-sync keeps the CUDA build of PyTorch that README.md installs.
cli=(uv run --no-sync thai-codeswitch-asr)

for config in "$here"/configs/*.toml; do
  name="$(basename "$config" .toml)"
  # TVSpeech is real speech (test split); CS-FLEURS is synthetic, which the
  # dataset format allows only in the train split.
  for dataset in tvspeech300:test csfleurs:train; do
    set_name="${dataset%%:*}"
    split="${dataset##*:}"
    target="$out/$set_name/$name"
    if [ -f "$target/results.json" ]; then
      echo "skip $set_name $name"
      continue
    fi
    echo "run $set_name $name"
    "${cli[@]}" evaluate "$config" --dataset "$data/$set_name" --split "$split" --output-dir "$target"
  done
done

for set_name in tvspeech300 csfleurs; do
  "${cli[@]}" report "$out/$set_name"/*/results.json -o "$out/$set_name-report.md"
done
