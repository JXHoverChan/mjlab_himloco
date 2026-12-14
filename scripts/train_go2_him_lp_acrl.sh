#!/usr/bin/env bash
# Independent LP-ACRL task, same train -> mjlab -> sim2sim -> Isaac pipeline.
# --dry-run prints the plan; --no-epte-sp uses episodic return for progress.
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/train_go2_him.sh" \
    --task Unitree-Go2-HIM-LP-ACRL "$@"
