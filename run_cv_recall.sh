#!/bin/bash
set -e
cd /research/m345537/UnderXAI-OVIT
source /research/m345537/adnexal-cine/.venv/bin/activate 2>/dev/null || true
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export WANDB_MODE=offline CUDA_VISIBLE_DEVICES=0

# Honest cheap-levers run: train+val pooled, multi-backbone fusion ensemble,
# operating point chosen by 5-fold CV on the pool, test scored once + oracle.
python train_maskoh_cv.py \
  --fusion concat --aux-weight 0.3 \
  --backbones dinov3-base dinov3-small google-32 \
  --folds 5 --cv-seeds 0 1 2 --cv-epochs 300 \
  --final-seeds 0 1 2 3 4 --epochs 500 \
  --recall-floor 0.80 --tag cv_trainval_multibb
