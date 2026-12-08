#!/bin/bash
set -euo pipefail

if [ -z "${TERM:-}" ] || [ "${TERM}" = "dumb" ]; then
  export TERM=xterm
fi

ROOT="/workspace/isaaclab"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${SCRIPT_DIR}/scripts/train_spot_default.py"
TASK="Isaac-Spot-Default-Local-v0"

NUM_ENVS=2048
HEADLESS=1
MAX_ITERS=""
RUN_NAME=""
SEED=""
EXTRA_ARGS=()

print_help() {
  cat <<'EOF'
Usage:
  ./run_train.sh [options]

Options:
  -n, --num-envs <int>        Number of environments (default: 2048)
  --max-iters <int>           Override max training iterations
  --run-name <name>           Run name suffix
  --seed <int>                Random seed
  --headless                  Headless mode (default)
  --no-headless               Viewer mode
  -h, --help                  Show this help

Examples:
  ./run_train.sh
  ./run_train.sh -n 1024 --max-iters 5000
  ./run_train.sh -n 64 --no-headless --run-name debug
EOF
}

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
      print_help; exit 0 ;;
    *)
      EXTRA_ARGS+=("$1"); shift ;;
  esac
done

ARGS=(--task "${TASK}" --num_envs "${NUM_ENVS}")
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

echo ">> Spot training (local default config files)"
echo ">> task: ${TASK}"
echo ">> num_envs: ${NUM_ENVS}"
[[ -n "${MAX_ITERS}" ]] && echo ">> max_iterations: ${MAX_ITERS}"
[[ -n "${RUN_NAME}" ]] && echo ">> run_name: ${RUN_NAME}"

cd "${ROOT}"
./isaaclab.sh -p "${SCRIPT}" "${ARGS[@]}"
