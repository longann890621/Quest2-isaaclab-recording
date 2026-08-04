#!/usr/bin/env bash
set -euo pipefail

ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/IsaacLab}"
DATASET_FILE="${DATASET_FILE:-./datasets/gr1t2_quest2_exhaustpipe_highpd_visuomotor.hdf5}"
NUM_DEMOS="${NUM_DEMOS:-20}"
NUM_SUCCESS_STEPS="${NUM_SUCCESS_STEPS:-10}"

cd "$ISAACLAB_DIR"
exec ./isaaclab.sh -p scripts/tools/record_gr1t2_quest2_demos.py \
  --task Isaac-ExhaustPipe-GR1T2-HighPD-Pink-IK-Abs-v0 \
  --dataset_file "$DATASET_FILE" \
  --num_demos "$NUM_DEMOS" \
  --num_success_steps "$NUM_SUCCESS_STEPS" \
  --enable_pinocchio \
  --enable_cameras \
  --overwrite
