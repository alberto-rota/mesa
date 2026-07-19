#!/bin/bash
#
# Submit the full revision experiment grid to SLURM.
#
# Arms submitted:
#   3 input variants x 4 backbones x N seeds   (transformer, cached features)
#   3 CNN architectures x 1 variant x N seeds  (end-to-end 3D CNN baselines)
#
# The tabular baselines (radiomics, clinical) are CPU-only and fast, so they run
# locally rather than through the queue -- see baselines_tabular.py.
#
# Usage:
#   ./slurm/submit_grid.sh                 # seed 42 only
#   SEEDS="42 43 44" ./slurm/submit_grid.sh
#   DRY_RUN=1 ./slurm/submit_grid.sh       # print without submitting

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p slurm/logs

VARIANTS="${VARIANTS:-mask ct ctxmask}"
BACKBONES="${BACKBONES:-google-32 dinov3-small dinov3-base dinov3-large}"
CNN_ARCHS="${CNN_ARCHS:-resnet18 resnet50 densenet121}"
CNN_VARIANT="${CNN_VARIANT:-ctxmask}"
SEEDS="${SEEDS:-42}"
DRY_RUN="${DRY_RUN:-0}"

# Patients expected in a complete feature cache, taken from the manifests.
EXPECTED_PATIENTS="${EXPECTED_PATIENTS:-$(python3 - <<'PY'
import json, pathlib, sys
sys.path.insert(0, ".")
import paths
ids = set()
for split in ("train", "val", "test"):
    manifest = paths.MANIFEST_DIR / f"{split}.json"
    if manifest.is_file():
        ids |= {p["patient_id"] for p in json.loads(manifest.read_text())["patients"]}
print(len(ids) or 999999)
PY
)}"

submit() {
    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "  [dry-run] sbatch $*"
    else
        sbatch "$@"
    fi
}

count=0
echo "== Transformer arms =="
for seed in ${SEEDS}; do
    for variant in ${VARIANTS}; do
        for backbone in ${BACKBONES}; do
            # Skip arms whose feature cache is missing or still being built.
            # Checking completeness, not just directory existence, avoids
            # submitting against a half-extracted cache.
            cache_dir="${OVIT_FEATURE_ROOT:-/research/m345537/UnderXAI-OVIT-CACHE/features}/${variant}/${backbone}"
            have=$(ls "${cache_dir}" 2>/dev/null | wc -l)
            if [[ "${have}" -lt "${EXPECTED_PATIENTS}" ]]; then
                echo "  SKIP ${variant}/${backbone}: feature cache incomplete (${have}/${EXPECTED_PATIENTS})"
                continue
            fi
            submit --job-name="ovit-${variant}-${backbone}-s${seed}" \
                   --export=ALL,VARIANT="${variant}",BACKBONE="${backbone}",SEED="${seed}" \
                   slurm/run_arm.sbatch
            count=$((count + 1))
        done
    done
done

echo "== 3D CNN baselines =="
for seed in ${SEEDS}; do
    for arch in ${CNN_ARCHS}; do
        submit --job-name="ovit-cnn-${arch}-s${seed}" \
               --export=ALL,ARCH="${arch}",VARIANT="${CNN_VARIANT}",SEED="${seed}" \
               slurm/run_cnn.sbatch
        count=$((count + 1))
    done
done

echo
echo "Submitted ${count} jobs. Monitor with: squeue -u \$USER"
echo "Aggregate when finished with: python3 aggregate_results.py"
