#!/bin/bash
set -euo pipefail

fail=0

check_cmd() {
  if command -v "$1" >/dev/null 2>&1; then
    echo "[OK] command found: $1"
  else
    echo "[WARN] command missing: $1"
    fail=1
  fi
}

echo "== Basic command checks =="
check_cmd ros2
check_cmd rviz2
check_cmd python3

if command -v ros2 >/dev/null 2>&1; then
  echo "== Package checks =="
  for pkg in isaac_ros_visual_slam nav2_bringup; do
    if ros2 pkg prefix "$pkg" >/dev/null 2>&1; then
      echo "[OK] ROS package found: $pkg"
    else
      echo "[WARN] ROS package missing: $pkg"
      fail=1
    fi
  done
fi

USD_PATH="/workspace/isaaclab/my_work/spot_vslam_factory/maps/factory_pipes.usda"
if [[ -f "$USD_PATH" ]]; then
  echo "[OK] factory map exists: $USD_PATH"
else
  echo "[WARN] factory map missing: $USD_PATH"
  echo "       run: ./scripts/run_generate_map.sh"
  fail=1
fi

if [[ "$fail" -ne 0 ]]; then
  echo "\n[RESULT] Some requirements are missing."
  exit 1
fi

echo "\n[RESULT] Pipeline prerequisites look good."
