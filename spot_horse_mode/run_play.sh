#!/bin/bash
set -euo pipefail

if [ -z "${TERM:-}" ] || [ "${TERM}" = "dumb" ]; then
  export TERM=xterm
fi

ROOT="/workspace/isaaclab"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${SCRIPT_DIR}/scripts/play_spot_horse.py"
TASK="Isaac-Spot-Horse-Local-Play-v0"
LOG_BASE="${SCRIPT_DIR}/logs/rsl_rl/spot_horse_mode"

NUM_ENVS=64
HEADLESS=0
LOAD_RUN=""
CHECKPOINT=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -r|--run)
      LOAD_RUN="$2"; shift 2 ;;
    -c|--checkpoint)
      CHECKPOINT="$2"; shift 2 ;;
    -n|--num-envs)
      NUM_ENVS="$2"; shift 2 ;;
    --headless)
      HEADLESS=1; shift ;;
    --no-headless)
      HEADLESS=0; shift ;;
    -h|--help)
      echo "Usage: ./run_play.sh [-r run] [-c checkpoint] [-n num_envs] [--headless|--no-headless]"
      exit 0 ;;
    *)
      EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ ! -d "${LOG_BASE}" ]]; then
  echo "[ERROR] No logs found: ${LOG_BASE}"
  exit 1
fi

if [[ -z "${LOAD_RUN}" ]]; then
  LOAD_RUN="$(ls -1dt "${LOG_BASE}"/*/ 2>/dev/null | head -n 1 | xargs -r basename)"
fi
if [[ -z "${LOAD_RUN}" ]]; then
  echo "[ERROR] Could not find run directory in ${LOG_BASE}"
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
  --enable_cameras
)
if [[ "${HEADLESS}" -eq 1 ]]; then
  ARGS+=(--headless)
fi
ARGS+=("${EXTRA_ARGS[@]}")

echo ">> Spot HORSE mode play"
echo ">> run: ${LOAD_RUN}"
echo ">> checkpoint: ${CHECKPOINT}"

cd "${ROOT}"
./isaaclab.sh -p "${SCRIPT}" "${ARGS[@]}"
