#!/usr/bin/env bash
# Final long-schedule campaign on the search winner, then seed-ensemble.
#
# Recipe (dinov3-base, the search winner backbone; batch 256):
#   The 200-epoch search settled the backbone and confirmed the recall-floor
#   operating point, but at 500 epochs the head memorises the 326 training bags
#   (train AUC -> 1.0) and the validation curve DIVERGES. The fix that makes the
#   curves converge over the long schedule is manifold mixup plus frozen-feature
#   regularisation (Gaussian feature noise + slice dropout + dropout 0.4): these
#   keep train AUC ~0.92 so validation loss plateaus (~0.60) instead of climbing.
#   Mixup and the soft-AUC ranking term pull opposite ways -- ranking forces
#   perfect separation and reintroduces the divergence -- so this recipe uses
#   mixup, not ranking. eval_every=1 keeps the curves smooth for the figure.
#   Five seeds are trained (above the 3-seed floor) because the seed ensemble's
#   variance reduction is what sharpens the pooled ROC enough to clear recall
#   and precision together, which no single noisy-operating-point head does.
set -u
cd /research/m345537/UnderXAI-OVIT
source /research/m345537/adnexal-cine/.venv/bin/activate 2>/dev/null
export WANDB_MODE=offline WANDB_SILENT=true
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
mkdir -p logs_maskoh

GPU=${GPU:-1}
BACKBONE=${BACKBONE:-dinov3-base}
SEEDS=${SEEDS:-"42 1 2 3 4"}
TAG=${TAG:-long}
CFG="--backbone $BACKBONE --batch-size 256 --epochs 500 --warmup-epochs 25 \
  --mixup-alpha 0.3 --feature-noise 0.3 --slice-dropout 0.1 --dropout 0.4 \
  --weight-decay 1e-3 --label-smoothing 0.15 \
  --recall-floor 0.85 --op-point recall_floor --select-metric val_target \
  --eval-every 1 --tag $TAG"

echo ">>> $BACKBONE seeds [$SEEDS] on GPU $GPU"
CUDA_VISIBLE_DEVICES=$GPU python -u train_maskoh.py --seeds $SEEDS $CFG \
  > "logs_maskoh/long_${BACKBONE}_${TAG}.log" 2>&1

echo ">>> seed-ensemble at Youden + recall floors 0.80 and 0.85"
for floor in 0.80 0.85; do
  CUDA_VISIBLE_DEVICES=$GPU python -u ensemble_maskoh.py --backbone $BACKBONE --tag $TAG \
    --seeds $SEEDS --recall-floor $floor \
    --output "results/maskoh/ensemble_${BACKBONE}_${TAG}_rf${floor}.json" \
    | tee -a "logs_maskoh/long_${BACKBONE}_${TAG}.log"
done
echo "===== LONG CAMPAIGN COMPLETE ====="
touch logs_maskoh/LONG_DONE
