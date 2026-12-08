#!/bin/bash
set -euo pipefail

HORSE_LOG_BASE="/workspace/isaaclab/my_work/spot_horse_mode/logs/rsl_rl/spot_horse_mode"
ROUGH_LOG_BASE="/workspace/isaaclab/my_work/spot_official_baseline/logs/rsl_rl/spot_rough_depth"
OUT_BASE="/workspace/isaaclab/my_work/spot_vslam_factory/models"

mkdir -p "${OUT_BASE}/horse" "${OUT_BASE}/rough"

latest_run() {
  local base="$1"
  ls -1dt "${base}"/*/ 2>/dev/null | head -n 1 || true
}

latest_ckpt() {
  local run_dir="$1"
  ls -1 "${run_dir}"model_*.pt 2>/dev/null | sort -V | tail -n 1 || true
}

HORSE_RUN="$(latest_run "${HORSE_LOG_BASE}")"
ROUGH_RUN="$(latest_run "${ROUGH_LOG_BASE}")"

if [[ -z "${HORSE_RUN}" || -z "${ROUGH_RUN}" ]]; then
  echo "[ERROR] Could not find run directories."
  exit 1
fi

HORSE_CKPT="$(latest_ckpt "${HORSE_RUN}")"
ROUGH_CKPT="$(latest_ckpt "${ROUGH_RUN}")"

if [[ -z "${HORSE_CKPT}" || -z "${ROUGH_CKPT}" ]]; then
  echo "[ERROR] Could not find latest checkpoints."
  exit 1
fi

HORSE_RUN_NAME="$(basename "$(dirname "${HORSE_CKPT}")")"
ROUGH_RUN_NAME="$(basename "$(dirname "${ROUGH_CKPT}")")"
HORSE_CKPT_NAME="$(basename "${HORSE_CKPT}")"
ROUGH_CKPT_NAME="$(basename "${ROUGH_CKPT}")"

HORSE_OUT_DIR="${OUT_BASE}/horse/${HORSE_RUN_NAME}"
ROUGH_OUT_DIR="${OUT_BASE}/rough/${ROUGH_RUN_NAME}"
mkdir -p "${HORSE_OUT_DIR}" "${ROUGH_OUT_DIR}"

# Keep original checkpoint filename (e.g., model_2925.pt), and preserve run datetime in directory name.
cp -f "${HORSE_CKPT}" "${HORSE_OUT_DIR}/${HORSE_CKPT_NAME}"
cp -f "${ROUGH_CKPT}" "${ROUGH_OUT_DIR}/${ROUGH_CKPT_NAME}"

cat > "${OUT_BASE}/MODEL_SOURCES.txt" << EOF
updated_utc: $(date -u +"%Y-%m-%dT%H:%M:%SZ")
horse_run: ${HORSE_RUN}
horse_checkpoint: ${HORSE_CKPT}
horse_local_copy: ${HORSE_OUT_DIR}/${HORSE_CKPT_NAME}
rough_run: ${ROUGH_RUN}
rough_checkpoint: ${ROUGH_CKPT}
rough_local_copy: ${ROUGH_OUT_DIR}/${ROUGH_CKPT_NAME}
EOF

echo "[OK] Synced latest models"
echo "  horse: ${HORSE_CKPT}"
echo "  rough: ${ROUGH_CKPT}"
echo "  horse(copy): ${HORSE_OUT_DIR}/${HORSE_CKPT_NAME}"
echo "  rough(copy): ${ROUGH_OUT_DIR}/${ROUGH_CKPT_NAME}"
echo "  out:   ${OUT_BASE}"
