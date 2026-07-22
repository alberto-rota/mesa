#!/bin/bash
# Winning maskoh config (train+val pooled, 5-fold CV-selected operating point,
# concat+aux fusion, 5-seed final ensemble) run per single encoder, both WITH
# clinical (concat+aux fusion) and WITHOUT (image-only). One W&B run each.
# 14 jobs (7 encoders x 2) spread across 4 GPUs, run sequentially per GPU.
set -u
cd /research/m345537/UnderXAI-OVIT
source /research/m345537/adnexal-cine/.venv/bin/activate 2>/dev/null || true
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export WANDB_MODE=offline
mkdir -p logs_maskoh

ENCODERS=(google-32 google-16 dinov2-small dinov2-base dinov3-small dinov3-base dinov3-large)

# Fixed winning recipe.
COMMON="--folds 5 --cv-seeds 0 1 2 --cv-epochs 300 --final-seeds 0 1 2 3 4 --epochs 500 --recall-floor 0.80"

run_one() {  # $1 backbone  $2 mode(clinical|imageonly)  $3 gpu
  local bb="$1" mode="$2" gpu="$3"
  local tag="cv_${bb}_${mode}"
  local fusion_args
  if [ "$mode" = "clinical" ]; then fusion_args="--fusion concat --aux-weight 0.3";
  else fusion_args="--fusion image --aux-weight 0.0"; fi
  echo "[$(date +%H:%M:%S)] GPU$gpu START $tag"
  CUDA_VISIBLE_DEVICES=$gpu python train_maskoh_cv.py \
    --backbones "$bb" $fusion_args $COMMON --tag "$tag" \
    --wandb-name "$tag" > logs_maskoh/${tag}.log 2>&1
  echo "[$(date +%H:%M:%S)] GPU$gpu DONE  $tag (exit $?)"
}

# Build the 14-job list as "backbone mode" pairs.
JOBS=()
for bb in "${ENCODERS[@]}"; do
  JOBS+=("$bb clinical")
  JOBS+=("$bb imageonly")
done

# Partition round-robin into 4 GPU queues; each queue runs sequentially.
gpu_queue() {  # $1 gpu-index
  local gpu="$1"
  local i=0
  for job in "${JOBS[@]}"; do
    if [ $(( i % 4 )) -eq "$gpu" ]; then
      run_one $job "$gpu"
    fi
    i=$(( i + 1 ))
  done
}

for g in 0 1 2 3; do
  gpu_queue "$g" &
done
wait
echo "[$(date +%H:%M:%S)] ALL DONE"
