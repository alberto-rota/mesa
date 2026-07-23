#!/usr/bin/env bash
# Final multimodal campaign on the ablation winner, then seed-ensemble.
#
# Winner (chosen on VALIDATION target score by run_fusion_ablation.sh):
#   concat fusion (image_embed ++ clinical_embed -> MLP) with auxiliary
#   per-modality supervision (aux-weight 0.3), image branch = the converged
#   maskoh recipe (mixup + feature noise + slice dropout, EMA, warmup->cosine).
#   Clinical = {age, logCA125, FIGO}, HE4 excluded. 500 epochs, batch 256.
#   Five seeds; their test probabilities are ensembled, thresholds chosen on the
#   pooled validation probabilities only. wandb logs offline, synced at the end.
set -u
cd /research/m345537/UnderXAI-OVIT
source /research/m345537/adnexal-cine/.venv/bin/activate 2>/dev/null
export WANDB_MODE=offline WANDB_SILENT=true
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
mkdir -p logs_maskoh

GPU=${GPU:-0}
FUSION=${FUSION:-concat}
AUX=${AUX:-0.3}
SEEDS=${SEEDS:-"42 1 2 3 4"}
TAG=${TAG:-fusion}

echo ">>> $FUSION aux=$AUX seeds [$SEEDS] on GPU $GPU (wandb offline)"
CUDA_VISIBLE_DEVICES=$GPU python -u train_fusion.py --backbone dinov3-base \
  --fusion $FUSION --aux-weight $AUX --seeds $SEEDS \
  --epochs 500 --eval-every 1 --select-metric val_target --op-point target --tag $TAG \
  > "logs_maskoh/fusion_${FUSION}_${TAG}.log" 2>&1

echo ">>> seed-ensemble (infix=$FUSION) at target + Youden + recall floors"
for floor in 0.80 0.85; do
  CUDA_VISIBLE_DEVICES=$GPU python -u ensemble_maskoh.py --backbone dinov3-base \
    --tag $TAG --infix $FUSION --seeds $SEEDS --recall-floor $floor \
    --output "results/maskoh/ensemble_${FUSION}_${TAG}_rf${floor}.json" \
    | tee -a "logs_maskoh/fusion_${FUSION}_${TAG}.log"
done

echo ">>> syncing offline wandb runs"
wandb sync --sync-all 2>&1 | tail -3
echo "===== FUSION FINAL COMPLETE ====="
touch logs_maskoh/FUSION_DONE
