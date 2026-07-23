#!/usr/bin/env bash
# Image-only maskoh head: batch-size sweep + 3-backbone x 3-seed campaign.
#
# Runs OFFLINE and SEQUENTIALLY. The per-epoch cost here is CPU-bound (sklearn
# metrics + AUC every epoch), so running many jobs at once just makes them
# contend for cores; one job at a time on a single H100 finishes a 150-epoch
# run in well under a minute. Online wandb from several concurrent jobs also
# stalls, so everything logs offline and is synced to the cloud at the end.
#
# "Config B": the regularised setting that flattens the validation-loss curve
# (manifold mixup 0.2 + weight_decay 1e-3 + dropout 0.3), on top of the smooth
# baseline (large batch, EMA, warmup->cosine, LayerNorm head, gated-MIL pool).
set -u
cd /research/m345537/UnderXAI-OVIT
source /research/m345537/adnexal-cine/.venv/bin/activate 2>/dev/null
export WANDB_MODE=offline WANDB_SILENT=true CUDA_VISIBLE_DEVICES=0
mkdir -p logs_maskoh

CFG="--epochs 150 --mixup-alpha 0.2 --weight-decay 1e-3 --dropout 0.3"

echo "===== PHASE 1: batch-size sweep (dinov3-base, seed 42) ====="
for bs in 16 32 64 128; do
  echo ">>> bs=$bs"
  python -u train_maskoh.py --backbone dinov3-base --seed 42 --batch-size $bs \
    $CFG --tag bs${bs}-sweep --no-input-viz > logs_maskoh/sweep_bs${bs}.log 2>&1
done
echo "===== PHASE 1 done ====="

echo "===== PHASE 2: campaign (3 backbones x 3 seeds, batch 64) ====="
# dinov3-base carries the input-channel visualisation (once).
echo ">>> dinov3-base"
python -u train_maskoh.py --backbone dinov3-base --seeds 42 1 2 \
  $CFG --tag campaign > logs_maskoh/camp_dinov3base.log 2>&1
echo ">>> google-32"
python -u train_maskoh.py --backbone google-32 --seeds 42 1 2 \
  $CFG --tag campaign --no-input-viz > logs_maskoh/camp_google32.log 2>&1
echo ">>> dinov3-small"
python -u train_maskoh.py --backbone dinov3-small --seeds 42 1 2 \
  $CFG --tag campaign --no-input-viz > logs_maskoh/camp_dinov3small.log 2>&1
echo "===== CAMPAIGN COMPLETE ====="
touch logs_maskoh/CAMPAIGN_DONE
