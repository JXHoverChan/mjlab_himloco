#!/usr/bin/env bash
# Historical command name; there is one current task/config/pipeline only.
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/train_go2_him.sh" "$@"
