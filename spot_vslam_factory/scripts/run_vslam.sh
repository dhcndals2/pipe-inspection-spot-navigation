#!/bin/bash
set -euo pipefail

# Example launcher for Isaac ROS Visual SLAM.
# Adjust topic remaps/frames to your bridge setup.

if ! command -v ros2 >/dev/null 2>&1; then
  echo "[ERROR] ros2 command not found"
  exit 1
fi

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

ros2 launch isaac_ros_visual_slam isaac_ros_visual_slam.launch.py \
  use_sim_time:=true \
  base_frame:=base_link \
  camera_frame:=front_depth_camera \
  imu_frame:=imu_link
