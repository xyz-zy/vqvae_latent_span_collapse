#!/bin/bash
# Table 2 eval of the best-val_loss checkpoint within MAX_EPOCHS. Submitted by train.sbatch.
# Env: RUN_DIR, CODE_DIR (checkout providing eval.py and metrics/infer2.py), MAX_EPOCHS, EVAL_OUT.
#SBATCH --time=06:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=lxz@mit.edu
#SBATCH --gres=gpu:h200:1
#SBATCH -p mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH -c 16
#SBATCH --mem=128G

set -euo pipefail
: "${RUN_DIR:?}" "${CODE_DIR:?}" "${MAX_EPOCHS:?}" "${EVAL_OUT:?}"
S=$RUN_DIR/scripts
eval "$(conda shell.bash hook)"
conda activate /home/lxz/orcd/scratch/WavTokenizer/env
cd "$CODE_DIR"
python -c "import torch; assert torch.cuda.device_count() >= 1, 'no CUDA GPU visible'"

BEST=$(python "$S/ckpts.py" best "$RUN_DIR" "$MAX_EPOCHS")
read -r EPOCH VAL CKPT <<< "$BEST"
NAME=ep$EPOCH
CONFIG=$(dirname "$(dirname "$CKPT")")/config.yaml
mkdir -p "$EVAL_OUT/logs"
echo "epoch=$EPOCH val_loss=$VAL ckpt=$CKPT" | tee "$EVAL_OUT/checkpoint.txt"

PYTHONPATH=$CODE_DIR python "$S/codebook_deff.py" "$EVAL_OUT/codebook_deff.json" "$NAME=$CKPT"
for split in test-clean test-other; do
  python eval.py --input_path ${split}_filelist.txt --model_path "$CKPT" --config_path "$CONFIG" \
    --out_name "$NAME" --result_dir "$EVAL_OUT" > "$EVAL_OUT/logs/eval_$split.log" 2>&1
done
python metrics/infer2.py --prepath "$EVAL_OUT/infer/$NAME" > "$EVAL_OUT/logs/infer2.log" 2>&1

python - "$EVAL_OUT" "$NAME" <<'EOF' | tee "$EVAL_OUT/table2_row.txt"
import json, sys
out, name = sys.argv[1:]
m = json.load(open(f"{out}/infer/{name}/metrics_summary.json"))
d = json.load(open(f"{out}/codebook_deff.json"))[name]["codebook_deff_99"]
sp = ["test-clean", "test-other"]
cb = [json.load(open(f"{out}/eval/{name}/{s}_filelist/codebook_report_{s}_filelist.json")) for s in sp]
pair = lambda v: "/".join(f"{x:.3f}" for x in v)
print(f"{name} (test-clean/test-other): Util {pair([c['utilization'] for c in cb])} D {d} "
      f"Mel {pair([c['mel_loss_mean'] for c in cb])} " +
      " ".join(f"{k} {pair([m[s][q] for s in sp])}" for k, q in
               [("UTMOS", "UTMOS_encodec_mean"), ("PESQ", "PESQ_mean"), ("STOI", "STOI_mean"), ("F1", "F1_mean")]))
EOF
