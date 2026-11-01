#!/usr/bin/env bash
# Run one scenario in closed loop (Dora + MPC + Godot).
#   ./scripts/run_sim.sh --scenario B2              # GUI (real-time pacing)
#   ./scripts/run_sim.sh --scenario B2 --headless   # headless, as fast as possible
#   extra args are passed to the runner, e.g. --set timing.controller_hz=20 --out results/runs/x
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
scenario=B2; headless=0; args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --scenario) scenario="$2"; shift 2;;
    --headless) headless=1; shift;;
    *) args+=("$1"); shift;;
  esac
done
if [ "$headless" = 1 ]; then
  exec env -u PYTHONPATH python -m doraware.evaluation.runner --scenario "$scenario" "${args[@]}"
else
  exec env -u PYTHONPATH python -m doraware.evaluation.runner --scenario "$scenario" --gui \
    --set timing.realtime_factor=1.0 "${args[@]}"
fi
