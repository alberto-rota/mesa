#!/usr/bin/env bash
# Multimodal fusion ablation on the maskoh features (image + {age, CA125,
# logCA125, FIGO}; HE4 excluded). Screens the fusion strategies -- and the
# auxiliary per-modality supervision -- at the converging 500-epoch recipe,
# 3 seeds each, ranked on the VALIDATION target score. Test metrics are recorded
# but never used to choose. Configs are dispatched round-robin across GPUs.
set -u
cd /research/m345537/UnderXAI-OVIT
source /research/m345537/adnexal-cine/.venv/bin/activate 2>/dev/null
export WANDB_MODE=offline WANDB_SILENT=true
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3
mkdir -p logs_maskoh results/fusion_ablation

GPUS=(${GPUS:-0 2 3})
SEEDS=${SEEDS:-"42 1 2"}
COMMON="--epochs 500 --eval-every 5 --select-metric val_target --op-point target \
  --tag abl --output-dir results/fusion_ablation --no-wandb"

# fusion:aux_weight
CONFIGS=(image:0 clinical:0 concat:0 concat:0.3 film:0 film:0.3 late:0 late:0.3)

i=0
for cfg in "${CONFIGS[@]}"; do
  fus=${cfg%%:*}; aux=${cfg##*:}
  gpu=${GPUS[$(( i % ${#GPUS[@]} ))]}
  echo ">>> $fus aux=$aux on GPU $gpu"
  CUDA_VISIBLE_DEVICES=$gpu python -u train_fusion.py --backbone dinov3-base \
    --fusion $fus --aux-weight $aux --seeds $SEEDS $COMMON \
    > "logs_maskoh/abl_${fus}_aux${aux}.log" 2>&1 &
  i=$((i + 1))
  # keep at most ${#GPUS[@]} jobs in flight
  if (( i % ${#GPUS[@]} == 0 )); then wait; fi
done
wait
echo "===== ABLATION COMPLETE ====="
python -u - <<'PY' | tee logs_maskoh/fusion_ablation_ranking.txt
import glob, json, numpy as np
from collections import defaultdict
rows=defaultdict(list)
for f in glob.glob("results/fusion_ablation/results_*abl.json"):
    r=json.load(open(f)); key=(r["fusion"], r["config"]["aux_weight"])
    rows[key].append(r)
table=[]
for (fus,aux),rs in rows.items():
    m=lambda g:float(np.mean([g(r) for r in rs]))
    table.append({"cfg":f"{fus}|aux{aux}","n":len(rs),
        "val_n_met":m(lambda r:r["val_target_score"]["n_met"]),
        "val_gap":m(lambda r:r["val_target_score"]["total_gap"]),
        "val_auc":m(lambda r:r["best_val_auc"]),
        "t_auc":m(lambda r:r["op_metrics"]["target"]["roc_auc"]),
        "t_rec":m(lambda r:r["op_metrics"]["target"]["recall"]),
        "t_prec":m(lambda r:r["op_metrics"]["target"]["precision"]),
        "t_f1":m(lambda r:r["op_metrics"]["target"]["f1"]),
        "t_acc":m(lambda r:r["op_metrics"]["target"]["accuracy"])})
table.sort(key=lambda d:(-d["val_n_met"],d["val_gap"],-d["val_auc"]))
print(f"{'config':20s} {'vNmet':>6}{'vgap':>7}{'vAUC':>7} | {'tAUC':>6}{'tRec':>6}{'tPrec':>6}{'tF1':>6}{'tAcc':>6}")
for d in table:
    print(f"{d['cfg']:20s} {d['val_n_met']:6.2f}{d['val_gap']:7.3f}{d['val_auc']:7.3f} | "
          f"{d['t_auc']:6.3f}{d['t_rec']:6.3f}{d['t_prec']:6.3f}{d['t_f1']:6.3f}{d['t_acc']:6.3f}")
if table: print("\nwinner (validation):", table[0]["cfg"])
PY
touch logs_maskoh/ABLATION_DONE
