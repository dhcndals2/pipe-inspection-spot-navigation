#!/bin/bash
set -euo pipefail

ROOT="/workspace/isaaclab"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${SCRIPT_DIR}/play_hybrid_autonav.py"

# Isaac Sim built-in factory/warehouse-style environment.
USD_DEFAULT="/Isaac/Environments/Simple_Warehouse/full_warehouse.usd"
WPS_DEFAULT="/workspace/isaaclab/my_work/spot_vslam_factory/config/waypoints_isaac_factory.txt"
MODEL_DIR="/workspace/isaaclab/my_work/spot_vslam_factory/models"

NUM_ENVS=1
HEADLESS=0
USD_PATH="${USD_DEFAULT}"
WPS_PATH="${WPS_DEFAULT}"
WAYPOINTS_INLINE=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --usd)
      USD_PATH="$2"; shift 2 ;;
    --waypoints-file)
      WPS_PATH="$2"; shift 2 ;;
    --waypoints)
      WAYPOINTS_INLINE="$2"; shift 2 ;;
    --waypoints=*)
      WAYPOINTS_INLINE="${1#*=}"; shift ;;
    -n|--num-envs)
      NUM_ENVS="$2"; shift 2 ;;
    --headless)
      HEADLESS=1; shift ;;
    --no-headless)
      HEADLESS=0; shift ;;
    -h|--help)
      echo "Usage: ./run_hybrid_autonav_isaac_factory.sh [--usd path] [--waypoints-file path | --waypoints \"x1,y1;x2,y2\"] [-n num_envs] [--headless]"
      exit 0 ;;
    *)
      EXTRA_ARGS+=("$1"); shift ;;
  esac
done

MODEL_PT="$(find "${MODEL_DIR}" -type f -name '*.pt' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | awk '{print $2}')"
if [[ -z "${MODEL_PT}" ]]; then
  echo "[ERROR] No .pt model found under: ${MODEL_DIR}"
  exit 1
fi

ARGS=(
  --num_envs "${NUM_ENVS}"
  --control_mode "waypoint"
  --usd "${USD_PATH}"
  --enable_cameras
)
if [[ -n "${WAYPOINTS_INLINE}" ]]; then
  ARGS+=(--waypoints="${WAYPOINTS_INLINE}")
else
  ARGS+=(--waypoints_file "${WPS_PATH}")
fi
ARGS+=(--rough_ckpt_path "${MODEL_PT}")
if [[ "${HEADLESS}" -eq 1 ]]; then
  ARGS+=(--headless)
fi
ARGS+=("${EXTRA_ARGS[@]}")

echo ">> Spot waypoint autonav (Isaac factory map)"
echo ">> usd: ${USD_PATH}"
if [[ -n "${WAYPOINTS_INLINE}" ]]; then
  echo ">> waypoints(inline): ${WAYPOINTS_INLINE}"
else
  echo ">> waypoints(file): ${WPS_PATH}"
fi
echo ">> rough ckpt(models latest): ${MODEL_PT}"

cd "${ROOT}"
./isaaclab.sh -p "${SCRIPT}" "${ARGS[@]}"
