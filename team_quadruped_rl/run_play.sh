#!/bin/bash
set -euo pipefail

if [ -z "${TERM:-}" ] || [ "${TERM}" = "dumb" ]; then
    export TERM=xterm
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLAY_SCRIPT="${SCRIPT_DIR}/scripts/play.py"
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

NUM_ENVS=16
HEADLESS=0
LOAD_RUN=""
CHECKPOINT="model_last.pt"
CHECKPOINT_SPECIFIED=0
EXTRA_ARGS=()

print_help() {
    cat <<'USAGE'
Usage:
  ./run_play.sh [options]

Options:
  -r, --run <run_name>       Run folder name (default: latest)
  -c, --checkpoint <file>    Checkpoint file (default: model_last.pt)
  -n, --num-envs <int>       Number of environments for playback (default: 1)
  --headless                 Run without GUI
  --no-headless              Run with GUI (default)
  -h, --help                 Show this help

Notes:
  - If model_last.pt does not exist and -c is not specified,
    the latest model_*.pt is selected automatically.

Examples:
  ./run_play.sh
  ./run_play.sh -r 2026-03-25_05-05-49 -c model_1000.pt
  ./run_play.sh --headless -n 8
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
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
            CHECKPOINT_SPECIFIED=1
            shift 2
            ;;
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

if [[ -z "${LOAD_RUN}" ]]; then
    if [[ ! -d "${LOG_BASE}" ]]; then
        echo "[ERROR] No log directory found: ${LOG_BASE}"
        echo "        Train first with ./run_train.sh"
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
    if [[ "${CHECKPOINT_SPECIFIED}" -eq 0 && "${CHECKPOINT}" = "model_last.pt" ]]; then
        LATEST_MODEL_PATH="$(ls -1 "${LOG_BASE}/${LOAD_RUN}"/model_*.pt 2>/dev/null | sort -V | tail -n 1)"
        if [[ -n "${LATEST_MODEL_PATH}" ]]; then
            CHECKPOINT="$(basename "${LATEST_MODEL_PATH}")"
            CKPT_PATH="${LATEST_MODEL_PATH}"
            echo "[INFO] model_last.pt not found. Using latest checkpoint: ${CHECKPOINT}"
        else
            echo "[ERROR] No checkpoint found in: ${LOG_BASE}/${LOAD_RUN}"
            echo "        Expected model_last.pt or model_*.pt"
            exit 1
        fi
    else
        echo "[ERROR] Checkpoint not found: ${CKPT_PATH}"
        echo "        Choose one from ${LOG_BASE}/${LOAD_RUN}/"
        exit 1
    fi
fi

ARGS=(
    --load_run "${LOAD_RUN}"
    --checkpoint "${CHECKPOINT}"
    --num_envs "${NUM_ENVS}"
)
if [[ "${HEADLESS}" -eq 1 ]]; then
    ARGS+=(--headless)
fi
ARGS+=("${EXTRA_ARGS[@]}")

echo ">> Play policy"
echo ">> run: ${LOAD_RUN}"
echo ">> checkpoint: ${CHECKPOINT}"
echo ">> num_envs: ${NUM_ENVS}"
if [[ "${HEADLESS}" -eq 1 ]]; then
    echo ">> mode: headless"
else
    echo ">> mode: GUI"
fi

if [[ "${USE_ISAACLAB_SH:-0}" = "1" ]]; then
    /workspace/isaaclab/isaaclab.sh -p "${PLAY_SCRIPT}" "${ARGS[@]}"
else
    "${PYTHON_CMD}" "${PLAY_SCRIPT}" "${ARGS[@]}"
fi
