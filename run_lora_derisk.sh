#!/bin/bash
cd /research/m345537/UnderXAI-OVIT
source /research/m345537/adnexal-cine/.venv/bin/activate 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python train_lora.py --backbone dinov3-base --seed 0 \
  --epochs 50 --k-train 32 --m-eval 96 --batch-size 4 --top-layers 6 --lora-r 8 \
  --tag derisk
