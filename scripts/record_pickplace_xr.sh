#!/usr/bin/env bash
set -euo pipefail

ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/IsaacLab}"
DATASET_FILE="${DATASET_FILE:-./datasets/gr1t2_quest2_pickplace_visuomotor87878.hdf5}"
NUM_DEMOS="${NUM_DEMOS:-1}"

cd "$ISAACLAB_DIR"
exec ./isaaclab.sh -p scripts/tools/record_gr1t2_quest2_demos.py \
  --input-source isaac-xr \
  --xr-pose-space pose \
  --xr-initial-view robot-pov-cam \
  --task Isaac-PickPlace-GR1T2-Abs-Visuomotor-v0 \
  --dataset_file "$DATASET_FILE" \
  --num_demos "$NUM_DEMOS" \
  --enable_pinocchio \
  --enable_cameras \
  --overwrite
