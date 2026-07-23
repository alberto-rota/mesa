#!/usr/bin/env bash
# Validation-only hyperparameter search, sharded one-shard-per-GPU.
# 12 configs (backbone x soft-AUC weight x weight-decay) x 3 seeds, ranked on
# the mean validation target score. Nothing is selected on test.
set -u
cd /research/m345537/UnderXAI-OVIT
source /research/m345537/adnexal-cine/.venv/bin/activate 2>/dev/null
export WANDB_MODE=offline WANDB_SILENT=true
# The per-epoch eval is sklearn/BLAS on the CPU; without a thread cap four
# concurrent shards oversubscribe the job's few cores and thrash (a single run
# goes from 40s to >10min). Pin each shard to a few threads so the shards run
# genuinely in parallel instead of fighting over cores.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3
mkdir -p logs_maskoh
NGPU=$(nvidia-smi -L | wc -l)
echo "launching search across $NGPU GPUs"
for k in $(seq 0 $((NGPU - 1))); do
  CUDA_VISIBLE_DEVICES=$k python -u search_maskoh.py run \
    --shard "$k" --num-shards "$NGPU" --seeds 42 1 2 --epochs 200 --batch-size 256 \
    > "logs_maskoh/search_shard${k}.log" 2>&1 &
done
wait
python -u search_maskoh.py merge | tee logs_maskoh/search_ranking.txt
touch logs_maskoh/SEARCH_DONE
