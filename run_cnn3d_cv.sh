#!/bin/bash
set -u
cd /research/m345537/UnderXAI-OVIT
source /research/m345537/adnexal-cine/.venv/bin/activate 2>/dev/null || true
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=offline
mkdir -p logs_maskoh
run() { # gpu arch
  CUDA_VISIBLE_DEVICES=$1 python baselines_cnn3d_cv.py --architecture $2 \
    --folds 5 --epochs 60 --patience 12 --num-workers 4 \
    > logs_maskoh/cnn3dcv_$2.log 2>&1
  echo "[$(date +%H:%M:%S)] done $2 (exit $?)"
}
run 0 densenet121 &
run 1 resnet18 &
run 2 resnet50 &
wait
echo "[$(date +%H:%M:%S)] ALL CNN CV DONE"
