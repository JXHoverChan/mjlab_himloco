#!/usr/bin/env bash
# Full fixed-condition evaluation and paired comparison; no policy training.
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
evaluation_python=/home/hcp/miniconda/envs/mjlab/bin/python
export PYTHONUNBUFFERED=1
export PYTHONPATH="$project_root${PYTHONPATH:+:$PYTHONPATH}"

checkpoint="$project_root/logs/rsl_rl/go2_him/2026-10-11_02-38-49_Go2-HIM-Rough-3.1/model_20000.pt"
reference="$project_root/artifacts/experiment/him_tracking_benchmark/2026-10-10_15-03-41_251241"
run_stamp="$(TZ=Asia/Shanghai date +%Y-%m-%d_%H-%M-%S_%6N)"
output="$project_root/artifacts/experiment/him_tracking_benchmark/${run_stamp}_Go2-HIM-Rough-3.1"
comparison="${output}_vs_2.2"

printf 'Policy: %s\nReference: %s\nOutput: %s\n' "$checkpoint" "$reference" "$output"
"$evaluation_python" -m scripts.benchmark_him_tracking run \
  --checkpoint "$checkpoint" \
  --label 'Go2-HIM-Rough-3.1 model_20000' \
  --tests 4096 --repeats 5 --batch-size 512 --seed 20261010 \
  --device cuda:0 --output-dir "$output"

"$evaluation_python" -m scripts.benchmark_him_tracking compare \
  "$reference" "$output" --output-dir "$comparison"
printf '\nEvaluation report: %s/report.md\nComparison report: %s/report.md\n' "$output" "$comparison"
