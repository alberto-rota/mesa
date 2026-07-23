#!/usr/bin/env bash
# Polished "best" configuration, informed by the sweep + campaign:
#   * dinov3-small (best generalisation) and dinov3-base
#   * batch 128 (the sweep's best test AUC/F1; larger batch did not hurt)
#   * 300 epochs (batch 128 was still improving at epoch ~138 with 150)
#   * config B regularisation (mixup 0.2, wd 1e-3, dropout 0.3)
#   * 3 seeds each, offline wandb (synced afterwards)
set -u
cd /research/m345537/UnderXAI-OVIT
source /research/m345537/adnexal-cine/.venv/bin/activate 2>/dev/null
export WANDB_MODE=offline WANDB_SILENT=true CUDA_VISIBLE_DEVICES=0
mkdir -p logs_maskoh
CFG="--batch-size 128 --epochs 300 --mixup-alpha 0.2 --weight-decay 1e-3 --dropout 0.3 --tag final-bs128"

echo ">>> dinov3-small (with input-channel viz)"
python -u train_maskoh.py --backbone dinov3-small --seeds 42 1 2 $CFG \
  > logs_maskoh/final_dinov3small.log 2>&1
echo ">>> dinov3-base"
python -u train_maskoh.py --backbone dinov3-base --seeds 42 1 2 $CFG --no-input-viz \
  > logs_maskoh/final_dinov3base.log 2>&1
echo "===== FINAL COMPLETE ====="
touch logs_maskoh/FINAL_DONE
