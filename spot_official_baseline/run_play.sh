#!/bin/bash
set -euo pipefail

if [ -z "${TERM:-}" ] || [ "${TERM}" = "dumb" ]; then
  export TERM=xterm
fi

ROOT="/workspace/isaaclab"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${SCRIPT_DIR}/scripts/play_spot_default.py"
TASK="Isaac-Spot-Default-Local-Play-v0"
LOG_BASE="${SCRIPT_DIR}/logs/rsl_rl/spot_flat"

NUM_ENVS=1
HEADLESS=0
LOAD_RUN=""
CHECKPOINT=""
REAL_TIME=0
EXTRA_ARGS=()

print_help() {
  cat <<'EOF'
Usage:
  ./run_play.sh [options]

Options:
  -r, --run <run_name>        Run folder name (default: latest)
  -c, --checkpoint <file>     Checkpoint file (default: latest model_*.pt)
  -n, --num-envs <int>        Number of envs for playback (default: 1)
  --real-time                 Enable real-time playback
  --headless                  Headless mode
  --no-headless               Viewer mode (default)
  -h, --help                  Show this help

Examples:
  ./run_play.sh
  ./run_play.sh -r 2026-03-26_12-00-00 -c model_500.pt
  ./run_play.sh --real-time
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -r|--run)
      LOAD_RUN="$2"; shift 2 ;;
    -c|--checkpoint)
      CHECKPOINT="$2"; shift 2 ;;
    -n|--num-envs)
      NUM_ENVS="$2"; shift 2 ;;
    --real-time)
      REAL_TIME=1; shift ;;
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

if [[ ! -d "${LOG_BASE}" ]]; then
  echo "[ERROR] No Spot logs found: ${LOG_BASE}"
  echo "        Run training first with ./run_train.sh"
  exit 1
fi

if [[ -z "${LOAD_RUN}" ]]; then
  LOAD_RUN="$(ls -1dt "${LOG_BASE}"/*/ 2>/dev/null | head -n 1 | xargs -r basename)"
fi
if [[ -z "${LOAD_RUN}" ]]; then
  echo "[ERROR] Could not find Spot run directory in ${LOG_BASE}"
  exit 1
fi

if [[ -z "${CHECKPOINT}" ]]; then
  CKPT_PATH="$(ls -1 "${LOG_BASE}/${LOAD_RUN}"/model_*.pt 2>/dev/null | sort -V | tail -n 1)"
  if [[ -z "${CKPT_PATH}" ]]; then
    echo "[ERROR] No checkpoint found in ${LOG_BASE}/${LOAD_RUN}"
    exit 1
  fi
  CHECKPOINT="$(basename "${CKPT_PATH}")"
else
  CKPT_PATH="${LOG_BASE}/${LOAD_RUN}/${CHECKPOINT}"
  if [[ ! -f "${CKPT_PATH}" ]]; then
    echo "[ERROR] Checkpoint not found: ${CKPT_PATH}"
    exit 1
  fi
fi

ARGS=(
  --task "${TASK}"
  --num_envs "${NUM_ENVS}"
  --load_run "${LOAD_RUN}"
  --checkpoint "${CHECKPOINT}"
)
if [[ "${HEADLESS}" -eq 1 ]]; then
  ARGS+=(--headless)
fi
if [[ "${REAL_TIME}" -eq 1 ]]; then
  ARGS+=(--real-time)
fi
ARGS+=("${EXTRA_ARGS[@]}")

echo ">> Spot play (local default config files)"
echo ">> task: ${TASK}"
echo ">> run: ${LOAD_RUN}"
echo ">> checkpoint: ${CHECKPOINT}"

echo ">> num_envs: ${NUM_ENVS}"

cd "${ROOT}"
./isaaclab.sh -p "${SCRIPT}" "${ARGS[@]}"
