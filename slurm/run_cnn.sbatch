#!/bin/bash
#SBATCH --job-name=ovit-cnn
#SBATCH --partition=debug
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.out
#
# Train one 3D CNN baseline end-to-end on the volume cache.
#
#   sbatch --export=ALL,ARCH=resnet50,VARIANT=ctxmask slurm/run_cnn.sbatch

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p slurm/logs

SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-100}"
VARIANT="${VARIANT:-ctxmask}"

echo "host=$(hostname) job=${SLURM_JOB_ID:-none} gpu=${CUDA_VISIBLE_DEVICES:-none}"
echo "cnn: arch=${ARCH} variant=${VARIANT} seed=${SEED} epochs=${EPOCHS}"

python3 baselines_cnn3d.py \
    --architecture "${ARCH}" \
    --variant "${VARIANT}" \
    --seed "${SEED}" \
    --epochs "${EPOCHS}" \
    --num-workers 6
