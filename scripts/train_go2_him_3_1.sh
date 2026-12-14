#!/usr/bin/env bash
# Run this in VS Code's integrated terminal or a separate desktop terminal.
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
training_python=/home/hcp/miniconda/envs/mjlab/bin/python
if [[ ! -x "$training_python" ]]; then
  printf 'Training interpreter not found: %s\n' "$training_python" >&2
  exit 1
fi

export PYTHONUNBUFFERED=1
export WANDB_MODE=online
export PYTHONPATH="$project_root${PYTHONPATH:+:$PYTHONPATH}"

launch_id="$(date +%Y-%m-%d_%H-%M-%S)_Go2-HIM-Rough-3.1"
launch_log_dir="$project_root/artifacts/experiment/training_launch/$launch_id"
mkdir -p -- "$launch_log_dir"
training_command=(
  "$training_python" -m scripts.train Unitree-Go2-HIM
  --reward-profile paper_aligned
  --env.scene.num-envs 3666
  --agent.max-iterations 20001
  --agent.run-name Go2-HIM-Rough-3.1
  --agent.experiment-name go2_him
  --agent.logger wandb
  --agent.wandb-project mjlab
  --agent.resume False
  --enable-nan-guard True
  --env.sim.nan-guard.buffer-size 200
  --env.sim.nan-guard.output-dir "$project_root/artifacts/nan_debug/Go2-HIM-Rough-3.1"
)
printf 'Training from scratch: 3666 environments, 20001 iterations, online W&B.\n'
printf 'Command:'
printf ' %q' "${training_command[@]}"
printf '\nLaunch logs: %s\n' "$launch_log_dir"

# Only retry CUDA allocation errors before the first completed iteration.
# Do not reduce environment count or retry NaNs/other training failures.
max_startup_attempts=4
for ((attempt=1; attempt<=max_startup_attempts; attempt++)); do
  printf '\nStarting attempt %d/%d\n' "$attempt" "$max_startup_attempts"
  attempt_log="$launch_log_dir/attempt_$attempt.log"
  set +e
  "${training_command[@]}" 2>&1 | tee "$attempt_log"
  training_status=${PIPESTATUS[0]}
  set -e
  if ((training_status == 0)); then
    printf '\nTraining completed successfully.\n'
    exit 0
  fi
  if ((training_status != 130 && training_status != 143 && attempt < max_startup_attempts)) \
    && rg -qi 'CUDA out of memory|CUDA.*out[ _]of[ _]memory|cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY' "$attempt_log" \
    && ! rg -q 'Learning iteration|learning iteration' "$attempt_log"; then
    printf '\nStartup CUDA OOM; retrying unchanged parameters.\n'
    continue
  fi
  printf '\nTraining stopped (exit %d). See %s\n' "$training_status" "$attempt_log" >&2
  exit "$training_status"
done
