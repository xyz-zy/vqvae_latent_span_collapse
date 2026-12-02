#!/bin/bash
# Baseline run on the fixed-respawn trainer: VQ from init, 4k codebook, dead-code threshold 2.0
# (same as the paper's WavTokenizer-4k baseline). Self-resuming: resubmit the same command and it
# continues from the newest last.ckpt in the run dir.
#
#   sbatch WavTokenizer/respawn/train_respawn_fromscratch_4k.sbatch
#
#SBATCH --job-name=wt_respawn_scratch_4k
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:h200:2
#SBATCH -p mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH -c 30
#SBATCH --mem=500G
#SBATCH --output=/orcd/compute/ppliang/001/lxz-vqvae/emafix/slurm_out/%x-%j.out
#SBATCH --error=/orcd/compute/ppliang/001/lxz-vqvae/emafix/slurm_out/%x-%j.err

set -euo pipefail

NAME=wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn_2gpu_respawn_fromscratch_thresh2.0
RUN_DIR=/orcd/compute/ppliang/001/lxz-vqvae/emafix/$NAME
# Code + untracked filelists + metric weights live in the main checkout's respawn/ dir.
CODE_DIR=/orcd/scratch/orcd/009/lxz/vqvae_latent_span_collapse/WavTokenizer/respawn
# Config is snapshotted into the run dir on first launch so resumes don't depend on any worktree.
SRC_CONFIG=${SRC_CONFIG:-$CODE_DIR/configs/$NAME.yaml}
CONFIG=$RUN_DIR/$NAME.yaml

mkdir -p "$RUN_DIR"
[ -f "$CONFIG" ] || cp "$SRC_CONFIG" "$CONFIG"

eval "$(conda shell.bash hook)"
conda activate /home/lxz/orcd/scratch/WavTokenizer/env
cd "$CODE_DIR"

RESUME_ARGS=()
LAST=$(ls -t "$RUN_DIR"/lightning_logs/version_*/checkpoints/last.ckpt 2>/dev/null | head -1 || true)
if [ -n "$LAST" ]; then
  echo "Resuming from $LAST"
  RESUME_ARGS=(--trainer.resume_from_checkpoint "$LAST")
fi

echo "Config: $CONFIG"; echo "Node: $(hostname)"; nvidia-smi --query-gpu=name,memory.used --format=csv

# Self-healing: some nodes hand out GPUs that CUDA can't see, and the data loader's sox call
# occasionally crashes. On either failure, resubmit this script (resuming from last.ckpt),
# excluding the bad node in the GPU case. Capped by RETRY so a persistent bug can't loop.
RETRY=${RETRY:-0}
MAX_RETRY=${MAX_RETRY:-5}
EXCLUDE=${EXCLUDE:-node3300,node4100-c1,node3101}
SELF=/orcd/scratch/orcd/009/lxz/vqvae_latent_span_collapse/.claude/worktrees/wavtok-respawn-fromscratch-4k/WavTokenizer/respawn/train_respawn_fromscratch_4k.sbatch
[ -f "$SELF" ] || SELF=$CODE_DIR/train_respawn_fromscratch_4k.sbatch
resubmit() {
  if [ "$RETRY" -ge "$MAX_RETRY" ]; then echo "Not resubmitting: RETRY=$RETRY reached MAX_RETRY=$MAX_RETRY"; exit 1; fi
  echo "Resubmitting (retry $((RETRY + 1))/$MAX_RETRY, exclude=$1): $2"
  RETRY=$((RETRY + 1)) EXCLUDE=$1 sbatch --export=ALL,RETRY=$((RETRY + 1)),EXCLUDE=$1 --exclude="$1" "$SELF"
  exit 0
}

NGPU=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)
if [ "$NGPU" -lt 2 ]; then
  resubmit "$EXCLUDE,$(hostname -s)" "CUDA sees $NGPU GPU(s) on $(hostname -s)"
fi

set +e
python train.py fit --config "$CONFIG" "${RESUME_ARGS[@]}"
RC=$?
set -e
if [ "$RC" -ne 0 ]; then resubmit "$EXCLUDE" "train.py exited with $RC"; fi
