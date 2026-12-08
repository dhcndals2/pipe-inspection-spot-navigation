#!/bin/bash
set -euo pipefail

ROOT="/workspace/isaaclab"
SCRIPT="/workspace/isaaclab/my_work/spot_vslam_factory/scripts/open_factory_stage.py"
USD="/workspace/isaaclab/my_work/spot_vslam_factory/maps/factory_pipes.usda"

cd "${ROOT}"
./isaaclab.sh -p "${SCRIPT}" --usd "${USD}" --enable_cameras
