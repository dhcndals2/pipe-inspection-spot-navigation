#!/bin/bash
set -euo pipefail

if [ -z "${TERM:-}" ] || [ "${TERM}" = "dumb" ]; then
  export TERM=xterm
fi

ROOT="/workspace/isaaclab"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${SCRIPT_DIR}/scripts/train_spot_horse.py"
TASK="Isaac-Spot-Horse-Local-v0"

NUM_ENVS=1024
HEADLESS=1
MAX_ITERS=""
RUN_NAME=""
SEED=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -n|--num-envs)
      NUM_ENVS="$2"; shift 2 ;;
    --max-iters)
      MAX_ITERS="$2"; shift 2 ;;
    --run-name)
      RUN_NAME="$2"; shift 2 ;;
    --seed)
      SEED="$2"; shift 2 ;;
    --headless)
      HEADLESS=1; shift ;;
    --no-headless)
      HEADLESS=0; shift ;;
    -h|--help)
      echo "Usage: ./run_train.sh [-n num_envs] [--max-iters N] [--run-name name] [--seed N] [--headless|--no-headless]"
      exit 0 ;;
    *)
      EXTRA_ARGS+=("$1"); shift ;;
  esac
done

ARGS=(--task "${TASK}" --num_envs "${NUM_ENVS}" --enable_cameras)
if [[ "${HEADLESS}" -eq 1 ]]; then
  ARGS+=(--headless)
fi
if [[ -n "${MAX_ITERS}" ]]; then
  ARGS+=(--max_iterations "${MAX_ITERS}")
fi
if [[ -n "${RUN_NAME}" ]]; then
  ARGS+=(--run_name "${RUN_NAME}")
fi
if [[ -n "${SEED}" ]]; then
  ARGS+=(--seed "${SEED}")
fi
ARGS+=("${EXTRA_ARGS[@]}")

echo ">> Spot HORSE mode training"
echo ">> task: ${TASK}"
echo ">> num_envs: ${NUM_ENVS}"

cd "${ROOT}"
./isaaclab.sh -p "${SCRIPT}" "${ARGS[@]}"
