#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USD_DEFAULT="/workspace/isaaclab/my_work/spot_vslam_factory/maps/factory_pipes.usda"

USD_PATH="$USD_DEFAULT"
if [[ $# -gt 0 && "${1:0:1}" != "-" ]]; then
  USD_PATH="$1"
  shift
fi

echo ">> Open factory map with Spot"
echo ">> usd: ${USD_PATH}"
echo ">> mode: visual size check"

export PYTHONUNBUFFERED=1
"/workspace/isaaclab/_isaac_sim/python.sh" "${SCRIPT_DIR}/open_factory_with_spot_visual.py" --usd "${USD_PATH}" "$@"
