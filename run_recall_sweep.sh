#!/usr/bin/env bash
# Recall-oriented supervision sweep on the fusion winner (concat + aux0.3).
# Everything else is held at the converged recipe; only the training loss varies:
#   - weighted BCE with a scaled pos_weight (bias toward positives),
#   - focal BCE (concentrate on the hard positives),
#   - asymmetric loss (focus harder on negatives; imbalance without big pos_weight).
# 3 seeds each, ranked on the VALIDATION target score. Each config gets a DISTINCT
# tag so its prediction/result files do not clobber another's (the arm name does
# not encode the loss). Test metrics recorded, never used to choose.
set -u
cd /research/m345537/UnderXAI-OVIT
source /research/m345537/adnexal-cine/.venv/bin/activate 2>/dev/null
export WANDB_MODE=offline WANDB_SILENT=true
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3
mkdir -p logs_maskoh results/recall_sweep

GPUS=(${GPUS:-0 2 3})
SEEDS=${SEEDS:-"42 1 2"}
COMMON="--backbone dinov3-base --fusion concat --aux-weight 0.3 --epochs 500 \
  --eval-every 5 --select-metric val_target --op-point target \
  --output-dir results/recall_sweep --no-wandb"

# tag|loss-specific args
CONFIGS=(
  "bce_pw1.0|--loss bce --pos-weight-scale 1.0"
  "bce_pw1.5|--loss bce --pos-weight-scale 1.5"
  "bce_pw2.0|--loss bce --pos-weight-scale 2.0"
  "bce_pw2.5|--loss bce --pos-weight-scale 2.5"
  "focal_g2|--loss focal --focal-gamma 2.0"
  "focal_g2_pw1.5|--loss focal --focal-gamma 2.0 --pos-weight-scale 1.5"
  "asl_gn4|--loss asymmetric --asl-gamma-neg 4 --asl-gamma-pos 1 --asl-clip 0.05"
  "asl_gn4_gp0|--loss asymmetric --asl-gamma-neg 4 --asl-gamma-pos 0 --asl-clip 0.05"
)

i=0
for entry in "${CONFIGS[@]}"; do
  tag=${entry%%|*}; args=${entry##*|}
  gpu=${GPUS[$(( i % ${#GPUS[@]} ))]}
  echo ">>> $tag on GPU $gpu ($args)"
  CUDA_VISIBLE_DEVICES=$gpu python -u train_fusion.py $COMMON $args --seeds $SEEDS --tag "$tag" \
    > "logs_maskoh/rsw_${tag}.log" 2>&1 &
  i=$((i + 1))
  if (( i % ${#GPUS[@]} == 0 )); then wait; fi
done
wait
echo "===== RECALL SWEEP COMPLETE ====="
python -u - <<'PY' | tee logs_maskoh/recall_sweep_ranking.txt
import glob, json, numpy as np
from collections import defaultdict
rows=defaultdict(list)
for f in glob.glob("results/recall_sweep/results_*.json"):
    r=json.load(open(f)); rows[r["config"]["tag"]].append(r)
tab=[]
for tag,rs in rows.items():
    m=lambda g:float(np.mean([g(r) for r in rs]))
    op="target"
    tab.append((tag,len(rs),
        m(lambda r:r["val_target_score"]["n_met"]), m(lambda r:r["val_target_score"]["total_gap"]),
        m(lambda r:r["best_val_auc"]),
        m(lambda r:r["op_metrics"][op]["roc_auc"]), m(lambda r:r["op_metrics"][op]["recall"]),
        m(lambda r:r["op_metrics"][op]["precision"]), m(lambda r:r["op_metrics"][op]["f1"]),
        m(lambda r:r["op_metrics"][op]["accuracy"])))
tab.sort(key=lambda d:(-d[2],d[3],-d[4]))
print(f"{'config':16s}{'n':>2} {'vNmet':>6}{'vgap':>7}{'vAUC':>7} | {'tAUC':>6}{'tRec':>6}{'tPrec':>7}{'tF1':>6}{'tAcc':>6}")
for d in tab:
    print(f"{d[0]:16s}{d[1]:>2} {d[2]:6.2f}{d[3]:7.3f}{d[4]:7.3f} | {d[5]:6.3f}{d[6]:6.3f}{d[7]:7.3f}{d[8]:6.3f}{d[9]:6.3f}")
if tab: print("\nwinner (validation):", tab[0][0])
PY
touch logs_maskoh/RSWEEP_DONE
