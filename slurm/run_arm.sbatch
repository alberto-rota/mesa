#!/bin/bash
#SBATCH --job-name=ovit-arm
#SBATCH --partition=debug
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.out
#
# Train one transformer arm (input variant x backbone) on cached features.
#
# Expects VARIANT, BACKBONE and optionally SEED / CONFIG in the environment;
# submit_grid.sh sets them. POOLING_TYPE / FUSION_TYPE / LOSS_FUNCTION are
# optional overrides for the architecture ablation (submit_ablation_grid.sh);
# left unset, train_head.py falls back to the config file's values (the
# published architecture), so this script is unchanged for the original grid.
#
#   sbatch --export=ALL,VARIANT=ct,BACKBONE=dinov3-large slurm/run_arm.sbatch
#   sbatch --export=ALL,VARIANT=mask,BACKBONE=dinov3-small,POOLING_TYPE=gated_mil,FUSION_TYPE=film slurm/run_arm.sbatch

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p slurm/logs

SEED="${SEED:-42}"
CONFIG="${CONFIG:-config_revision.yaml}"

echo "host=$(hostname) job=${SLURM_JOB_ID:-none} gpu=${CUDA_VISIBLE_DEVICES:-none}"
echo "arm: variant=${VARIANT} backbone=${BACKBONE} seed=${SEED} config=${CONFIG} " \
     "pooling=${POOLING_TYPE:-<config default>} fusion=${FUSION_TYPE:-<config default>} " \
     "loss=${LOSS_FUNCTION:-<config default>}"

ARGS=(--variant "${VARIANT}" --backbone "${BACKBONE}" --config "${CONFIG}" --seed "${SEED}")
[[ -n "${POOLING_TYPE:-}" ]] && ARGS+=(--pooling-type "${POOLING_TYPE}")
[[ -n "${FUSION_TYPE:-}" ]] && ARGS+=(--fusion-type "${FUSION_TYPE}")
[[ -n "${LOSS_FUNCTION:-}" ]] && ARGS+=(--loss-function "${LOSS_FUNCTION}")

python3 train_head.py "${ARGS[@]}"
