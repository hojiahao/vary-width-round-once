#!/usr/bin/env bash
# Build the portable bundle on a CPU host. The rented A100 only needs launch.sh.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
work=${1:?Usage: run_joint.sh WORKDIR ASSETS [prepare|check|build|run|audit|all]}
assets=${2:?Pass the experiment-results/SC27 directory or - for an existing bundle}
action=${3:-all}
if [[ "$action" == prepare || "$action" == all ]]; then
    python3 -IB "$here/prepare_212.py" "$work" "$assets"
fi
if [[ "$action" != prepare ]]; then
    bash "$work/launch.sh" "$action"
fi
