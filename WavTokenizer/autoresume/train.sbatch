#!/bin/bash
# Auto-resuming training that stops for good after MAX_EPOCHS. Start it with launch.sh.
#
# Each job queues its successor (afterany) before training, so a timeout, crash or node failure is
# always picked up from the newest checkpoint. Once MAX_EPOCHS epochs are complete, the successor is
# cancelled and the eval job is submitted. The chain also ends after MAX_STALLS consecutive jobs
# that complete no epoch, or if $RUN_DIR/STOP exists.
# To stop by hand: touch $RUN_DIR/STOP, then scancel the running job.
#
# Env: RUN_DIR (holds config.yaml and a snapshot of these scripts), CODE_DIR, MAX_EPOCHS, EVAL_OUT.
#SBATCH --time=48:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=lxz@mit.edu
#SBATCH --gres=gpu:h200:2
#SBATCH -p mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH -c 30
#SBATCH --mem=250G
#SBATCH --no-requeue

set -euo pipefail
: "${RUN_DIR:?}" "${CODE_DIR:?}" "${MAX_EPOCHS:?}"
S=$RUN_DIR/scripts
MAX_STALLS=5

eval "$(conda shell.bash hook)"
conda activate /home/lxz/orcd/scratch/WavTokenizer/env
cd "$CODE_DIR"

status() { python "$S/ckpts.py" latest "$RUN_DIR"; }
finish() {
  echo "COMPLETE: $1/$MAX_EPOCHS epochs; not resuming again."
  touch "$RUN_DIR/COMPLETE"
  if [ -n "${EVAL_OUT:-}" ] && [ ! -e "$RUN_DIR/EVAL_SUBMITTED" ]; then
    sbatch --parsable --job-name="eval_${SLURM_JOB_NAME}" --exclude="$(cat "$RUN_DIR/exclude")" \
      --output="$RUN_DIR/slurm/eval-%j.out" --export=ALL "$S/eval_best.sbatch" > "$RUN_DIR/EVAL_SUBMITTED.tmp"
    mv "$RUN_DIR/EVAL_SUBMITTED.tmp" "$RUN_DIR/EVAL_SUBMITTED"
    echo "Submitted eval job $(cat "$RUN_DIR/EVAL_SUBMITTED")"
  fi
  exit 0
}

if [ -e "$RUN_DIR/STOP" ]; then echo "STOP file present; ending chain."; exit 0; fi
ST=$(status); DONE=${ST%% *}; CKPT=${ST#* }
echo "$(date) job $SLURM_JOB_ID on $(hostname -s): $DONE/$MAX_EPOCHS epochs complete"
if [ "$DONE" -ge "$MAX_EPOCHS" ]; then finish "$DONE"; fi

# Consecutive job starts with no newly completed epoch.
read -r PREV STALLS < "$RUN_DIR/progress" 2>/dev/null || { PREV=-1; STALLS=0; }
if [ "$DONE" -eq "$PREV" ]; then STALLS=$((STALLS + 1)); else STALLS=0; fi
echo "$DONE $STALLS" > "$RUN_DIR/progress"
if [ "$STALLS" -ge "$MAX_STALLS" ]; then echo "STALLED: $STALLS jobs without a new epoch; ending chain."; exit 1; fi

# Some nodes hand out GPUs CUDA cannot see: exclude this one from all later jobs.
NGPU=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)
if [ "$NGPU" -lt 2 ]; then
  echo "CUDA sees $NGPU GPUs; excluding $(hostname -s)"
  echo "$(cat "$RUN_DIR/exclude"),$(hostname -s)" > "$RUN_DIR/exclude"
fi

NEXT=$(sbatch --parsable ${SBATCH_EXTRA:-} --job-name="$SLURM_JOB_NAME" --exclude="$(cat "$RUN_DIR/exclude")" \
  --output="$RUN_DIR/slurm/train-%j.out" --dependency="afterany:$SLURM_JOB_ID" --export=ALL "$S/train.sbatch")
echo "Successor queued: $NEXT"
if [ "$NGPU" -lt 2 ]; then exit 1; fi

RESUME=()
if [ "$DONE" -gt 0 ]; then echo "Resuming from $CKPT"; RESUME=(--trainer.resume_from_checkpoint "$CKPT"); fi
RC=0
PYTHONPATH=$CODE_DIR python "$S/train_once.py" fit --config "$RUN_DIR/config.yaml" \
  --trainer.max_epochs "$MAX_EPOCHS" "${RESUME[@]}" ${TRAIN_EXTRA:-} || RC=$?

ST=$(status); DONE=${ST%% *}
echo "Training exited with $RC at $DONE/$MAX_EPOCHS epochs"
if [ "$DONE" -ge "$MAX_EPOCHS" ]; then scancel "$NEXT"; finish "$DONE"; fi
exit 1  # the successor resumes
