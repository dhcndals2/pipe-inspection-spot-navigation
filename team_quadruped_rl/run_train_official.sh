#!/bin/bash
set -euo pipefail

if [ -z "${TERM:-}" ] || [ "${TERM}" = "dumb" ]; then
    export TERM=xterm
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/scripts/train_official.py"

if [ -f "/workspace/isaaclab/isaaclab.sh" ]; then
    USE_ISAACLAB_SH=1
elif command -v python >/dev/null 2>&1; then
    PYTHON_CMD="python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD="python3"
else
    echo "[ERROR] Python launcher not found"
    exit 1
fi

NUM_ENVS=4096
HEADLESS=1
EXTRA_ARGS=()

print_help() {
    cat <<'EOF'
Usage:
  ./run_train_official.sh [options]

Options:
  -n, --num-envs <int>   Number of environments (default: 4096)
  --headless             Run in headless mode (default)
  --no-headless          Run with viewer
  -h, --help             Show this help

Examples:
  ./run_train_official.sh
  ./run_train_official.sh -n 2048
  ./run_train_official.sh -n 64 --no-headless
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -n|--num-envs)
            if [[ $# -lt 2 ]]; then
                echo "[ERROR] Missing value for $1"
                exit 1
            fi
            NUM_ENVS="$2"
            shift 2
            ;;
        --headless)
            HEADLESS=1
            shift
            ;;
        --no-headless)
            HEADLESS=0
            shift
            ;;
        -h|--help)
            print_help
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

ARGS=(--num_envs "${NUM_ENVS}")
if [[ "${HEADLESS}" -eq 1 ]]; then
    ARGS+=(--headless)
fi
ARGS+=("${EXTRA_ARGS[@]}")

echo ">> Training with official IsaacLab velocity baseline"
echo ">> env cfg: env_official.py (FourFootOfficialFlatEnvCfg)"
echo ">> robot asset: robot_cfg.py (URDF/USD switchable)"
echo ">> num_envs: ${NUM_ENVS}"
if [[ "${HEADLESS}" -eq 1 ]]; then
    echo ">> mode: headless"
else
    echo ">> mode: viewer"
fi

if [ "${USE_ISAACLAB_SH:-0}" = "1" ]; then
    /workspace/isaaclab/isaaclab.sh -p "${TRAIN_SCRIPT}" "${ARGS[@]}"
else
    "${PYTHON_CMD}" "${TRAIN_SCRIPT}" "${ARGS[@]}"
fi
