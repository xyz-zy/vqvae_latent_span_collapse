#!/bin/bash
# Start an auto-resuming run:  launch.sh CONFIG RUN_DIR CODE_DIR MAX_EPOCHS JOB_NAME [EVAL_OUT]
# RUN_DIR must equal the config's logger save_dir. The config and scripts are snapshotted there, so
# later jobs do not depend on this checkout. Safe to rerun: it continues an existing run.
set -euo pipefail
CONFIG=$1 RUN_DIR=${2%/} CODE_DIR=$3 MAX_EPOCHS=$4 JOB=$5 EVAL_OUT=${6:-}
HERE=$(cd "$(dirname "$0")" && pwd)
grep -qE "save_dir: $RUN_DIR/?$" "$CONFIG" || { echo "config save_dir is not $RUN_DIR"; exit 1; }
if squeue -h -u "$USER" -o %j | grep -qx "$JOB"; then echo "a job named $JOB is already queued"; exit 1; fi
mkdir -p "$RUN_DIR/scripts" "$RUN_DIR/slurm"
[ -f "$RUN_DIR/config.yaml" ] || cp "$CONFIG" "$RUN_DIR/config.yaml"
cp "$HERE"/{train.sbatch,eval_best.sbatch,train_once.py,ckpts.py,codebook_deff.py} "$RUN_DIR/scripts/"
[ -f "$RUN_DIR/exclude" ] || echo "${EXCLUDE:-node3101,node3300,node4100-c1}" > "$RUN_DIR/exclude"
export RUN_DIR CODE_DIR MAX_EPOCHS EVAL_OUT
sbatch --parsable ${SBATCH_EXTRA:-} --job-name="$JOB" --exclude="$(cat "$RUN_DIR/exclude")" \
  --output="$RUN_DIR/slurm/train-%j.out" --export=ALL "$RUN_DIR/scripts/train.sbatch"
