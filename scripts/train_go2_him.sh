#!/usr/bin/env bash
# In a separate desktop terminal: bash scripts/train_go2_him.sh
# Training keeps logs/rsl_rl/go2_him; --dry-run prints paths and commands.
# --checkpoint PATH only evaluates; --resume-pipeline DIR continues failed postprocessing.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$ROOT"
export PYTHONUNBUFFERED=1 WANDB_MODE=online
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec /home/hcp/miniconda/envs/mjlab/bin/python -u -m scripts.run_him_pipeline "$@"
