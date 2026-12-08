#!/bin/bash
set -euo pipefail

# Example Nav2 bringup for map-less/localization-driven navigation.
# Update params/map file for your final setup.

if ! command -v ros2 >/dev/null 2>&1; then
  echo "[ERROR] ros2 command not found"
  exit 1
fi

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

ros2 launch nav2_bringup navigation_launch.py \
  use_sim_time:=true
