#!/bin/bash
set -euo pipefail

ROOT="/workspace/isaaclab"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${SCRIPT_DIR}/play_hybrid_autonav.py"
GEN_FACTORY="${SCRIPT_DIR}/generate_factory_usd.py"
SIM_PY="/workspace/isaaclab/_isaac_sim/python.sh"
USD_DEFAULT="/workspace/isaaclab/my_work/spot_vslam_factory/maps/factory_pipes.usda"
WPS_DEFAULT="/workspace/isaaclab/my_work/spot_vslam_factory/config/waypoints_factory.txt"
MODEL_DIR="/workspace/isaaclab/my_work/spot_vslam_factory/models"

NUM_ENVS=1
HEADLESS=0
USD_PATH="${USD_DEFAULT}"
WPS_PATH="${WPS_DEFAULT}"
WAYPOINTS_INLINE=""
# Start waypoint index (1-based).
# Change this value to move the spawn/start point in waypoint mode.
# Example: 1 means first line in config/waypoints_factory.txt, 5 means fifth line.
START_WP_INDEX=5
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
    --start-wp-index)
      START_WP_INDEX="$2"; shift 2 ;;
    --headless)
      HEADLESS=1; shift ;;
    --no-headless)
      HEADLESS=0; shift ;;
    -h|--help)
      echo "Usage: ./run_hybrid_autonav.sh [--usd path] [--waypoints-file path | --waypoints \"x1,y1;x2,y2\"] [--start-wp-index N] [-n num_envs] [--headless]"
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
  --waypoint_raw_cmd
  --waypoint_obstacle_avoid
  --no-stair_motion_constraints
  --no-grade_center_assist
  --max_lin "2.0"
  --max_lat "0.6"
  --max_yaw "1.0"
  --startup_hold_sec "2.0"
  --startup_ramp_sec "2.0"
  --cmd_update_interval_steps "1"
  --cmd_slew_lin "1000000.0"
  --cmd_slew_yaw "1000000.0"
  --usd "${USD_PATH}"
  --start_wp_index "${START_WP_INDEX}"
  --enable_cameras
)
if [[ -n "${WAYPOINTS_INLINE}" ]]; then
  # Use --arg=value form so values like "-62,0;..." are never parsed as options.
  ARGS+=(--waypoints="${WAYPOINTS_INLINE}")
else
  ARGS+=(--waypoints_file "${WPS_PATH}")
fi
ARGS+=(--rough_ckpt_path "${MODEL_PT}")
if [[ "${HEADLESS}" -eq 1 ]]; then
  ARGS+=(--headless)
fi
ARGS+=("${EXTRA_ARGS[@]}")

echo ">> Spot waypoint autonav"
echo ">> usd: ${USD_PATH}"
if [[ -n "${WAYPOINTS_INLINE}" ]]; then
  echo ">> waypoints(inline): ${WAYPOINTS_INLINE}"
else
  echo ">> waypoints(file): ${WPS_PATH}"
fi
echo ">> start waypoint index: ${START_WP_INDEX} (1-based)"
echo ">> rough ckpt(models latest): ${MODEL_PT}"

# Always refresh the default custom factory map so edits are reflected immediately.
if [[ "${USD_PATH}" == "${USD_DEFAULT}" && -f "${GEN_FACTORY}" ]]; then
  echo ">> regenerating factory map: ${GEN_FACTORY}"
  if [[ -x "${SIM_PY}" ]]; then
    "${SIM_PY}" "${GEN_FACTORY}"
  else
    echo "[WARN] Isaac Sim python not found: ${SIM_PY}"
    echo "[WARN] Map regeneration skipped."
  fi
fi

cd "${ROOT}"
./isaaclab.sh -p "${SCRIPT}" "${ARGS[@]}"
