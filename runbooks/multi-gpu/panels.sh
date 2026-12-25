#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "usage: bash runbooks/multi-gpu/panels.sh RESULTS_DIR" >&2
    exit 2
fi
exec bash "$(dirname -- "$0")/run.sh" "$1" --panels
