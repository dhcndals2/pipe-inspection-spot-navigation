#!/bin/bash
set -euo pipefail

ROOT="/workspace/isaaclab"
SCRIPT="/workspace/isaaclab/my_work/spot_vslam_factory/scripts/generate_factory_usd.py"

cd "${ROOT}"
./_isaac_sim/python.sh "${SCRIPT}"
