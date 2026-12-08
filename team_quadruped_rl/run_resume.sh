#!/bin/bash
set -euo pipefail

if [ -z "${TERM:-}" ] || [ "${TERM}" = "dumb" ]; then
    export TERM=xterm
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/scripts/train.py"
LOG_BASE="${SCRIPT_DIR}/logs/rsl_rl/four_foot_rough"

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

NUM_ENVS=32
HEADLESS=1
LOAD_RUN=""
CHECKPOINT="model_last.pt"
EXTRA_ARGS=()

print_help() {
    cat <<'USAGE'
Usage:
  ./run_resume.sh [options]

Options:
  -n, --num-envs <int>     Number of environments (default: 32)
  --headless               Run in headless mode (default)
  --no-headless            Run with viewer
  -r, --run <run_name>     Resume run folder name (default: latest)
  -c, --checkpoint <file>  Checkpoint filename (default: model_last.pt)
  -h, --help               Show this help

Examples:
  ./run_resume.sh
  ./run_resume.sh -r 2026-03-25_05-05-49
  ./run_resume.sh -r 2026-03-25_05-05-49 -c model_400.pt
  ./run_resume.sh -n 64 --headless
USAGE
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
        -r|--run)
            if [[ $# -lt 2 ]]; then
                echo "[ERROR] Missing value for $1"
                exit 1
            fi
            LOAD_RUN="$2"
            shift 2
            ;;
        -c|--checkpoint)
            if [[ $# -lt 2 ]]; then
                echo "[ERROR] Missing value for $1"
                exit 1
            fi
            CHECKPOINT="$2"
            shift 2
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

if [[ -z "${LOAD_RUN}" ]]; then
    if [[ ! -d "${LOG_BASE}" ]]; then
        echo "[ERROR] No log directory found: ${LOG_BASE}"
        echo "        First run training once with ./run_train.sh"
        exit 1
    fi
    LOAD_RUN="$(ls -1dt "${LOG_BASE}"/*/ 2>/dev/null | head -n 1 | xargs -r basename)"
    if [[ -z "${LOAD_RUN}" ]]; then
        echo "[ERROR] No run folders found in: ${LOG_BASE}"
        exit 1
    fi
fi

CKPT_PATH="${LOG_BASE}/${LOAD_RUN}/${CHECKPOINT}"
if [[ ! -f "${CKPT_PATH}" ]]; then
    echo "[ERROR] Checkpoint not found: ${CKPT_PATH}"
    echo "        Try --checkpoint model_last.pt or an existing model_XXXX.pt"
    exit 1
fi

ARGS=(
    --num_envs "${NUM_ENVS}"
    --resume
    --load_run "${LOAD_RUN}"
    --checkpoint "${CHECKPOINT}"
)
if [[ "${HEADLESS}" -eq 1 ]]; then
    ARGS+=(--headless)
fi
ARGS+=("${EXTRA_ARGS[@]}")

echo ">> Resume training"
echo ">> run: ${LOAD_RUN}"
echo ">> checkpoint: ${CHECKPOINT}"
echo ">> num_envs: ${NUM_ENVS}"
if [[ "${HEADLESS}" -eq 1 ]]; then
    echo ">> mode: headless"
else
    echo ">> mode: viewer"
fi

if [[ "${USE_ISAACLAB_SH:-0}" = "1" ]]; then
    /workspace/isaaclab/isaaclab.sh -p "${TRAIN_SCRIPT}" "${ARGS[@]}"
else
    "${PYTHON_CMD}" "${TRAIN_SCRIPT}" "${ARGS[@]}"
fi
