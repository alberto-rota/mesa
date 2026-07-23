#!/bin/bash
#
# Local (non-SLURM) runner for the Phase 1 architecture ablation grid.
#
# The debug partition's 32 MIG slices are fully occupied by another user's
# job backlog (thousands queued ahead of anything submitted now), so this
# bypasses SLURM entirely and runs directly on the 4 free full A100-80GB GPUs
# visible on this interactive node, round-robining jobs across them with
# bounded concurrency via xargs -P.
#
# Usage:
#   ./slurm/run_ablation_local.sh
#   DRY_RUN=1 ./slurm/run_ablation_local.sh
#   SEEDS="42 43 44" GPUS="0 1 2 3" JOBS_PER_GPU=4 ./slurm/run_ablation_local.sh

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p slurm/logs/local

VARIANTS="${VARIANTS:-mask ctxmask}"
BACKBONES="${BACKBONES:-google-32 dinov3-small}"
POOLING_TYPES="${POOLING_TYPES:-self_attn multihead gated_mil}"
FUSION_TYPES="${FUSION_TYPES:-concat film}"
LOSS_FUNCTIONS="${LOSS_FUNCTIONS:-WBCE focal}"
SEEDS="${SEEDS:-42}"
GPUS="${GPUS:-0 1 2 3}"
JOBS_PER_GPU="${JOBS_PER_GPU:-4}"
DRY_RUN="${DRY_RUN:-0}"

read -ra GPU_ARRAY <<< "${GPUS}"
n_gpus=${#GPU_ARRAY[@]}
concurrency=$((n_gpus * JOBS_PER_GPU))

cmd_file="$(mktemp)"
index=0
for seed in ${SEEDS}; do
    for variant in ${VARIANTS}; do
        for backbone in ${BACKBONES}; do
            for pooling in ${POOLING_TYPES}; do
                for fusion in ${FUSION_TYPES}; do
                    for loss in ${LOSS_FUNCTIONS}; do
                        gpu="${GPU_ARRAY[$((index % n_gpus))]}"
                        echo "CUDA_VISIBLE_DEVICES=${gpu} python3 train_head.py" \
                             "--variant ${variant} --backbone ${backbone} --seed ${seed}" \
                             "--pooling-type ${pooling} --fusion-type ${fusion} --loss-function ${loss}" \
                             "--config config_revision.yaml --device cuda" \
                             "> slurm/logs/local/${variant}__${backbone}__${pooling}__${fusion}__${loss}__seed${seed}.out 2>&1" \
                             >> "${cmd_file}"
                        index=$((index + 1))
                    done
                done
            done
        done
    done
done

echo "Generated ${index} arms, ${concurrency}-way concurrency across ${n_gpus} GPUs (${JOBS_PER_GPU}/GPU)."

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] first 5 commands:"
    head -5 "${cmd_file}"
    rm -f "${cmd_file}"
    exit 0
fi

xargs -P "${concurrency}" -I CMD bash -c CMD < "${cmd_file}"
status=$?
rm -f "${cmd_file}"
echo "Local ablation grid finished (xargs exit ${status})."
