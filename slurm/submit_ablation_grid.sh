#!/bin/bash
#
# Submit the Phase 1 architecture ablation grid: pooling_type x fusion_type x
# loss_function, on top of the two backbones/variants that led REVISION.md
# §6.1 (google-32 and dinov3-small, mask and ctxmask). Reuses the cached
# features from the original grid -- no new extraction needed -- and
# run_arm.sbatch, which passes POOLING_TYPE/FUSION_TYPE/LOSS_FUNCTION through
# to train_head.py only when set, so the original grid is untouched by this.
#
# 3 pooling x 2 fusion x 2 loss x 2 backbone x 2 variant = 48 arms.
#
# Usage:
#   ./slurm/submit_ablation_grid.sh
#   DRY_RUN=1 ./slurm/submit_ablation_grid.sh
#   SEEDS="42 43 44" ./slurm/submit_ablation_grid.sh   # Phase 5 multi-seed reuse

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p slurm/logs

VARIANTS="${VARIANTS:-mask ctxmask}"
BACKBONES="${BACKBONES:-google-32 dinov3-small}"
POOLING_TYPES="${POOLING_TYPES:-self_attn multihead gated_mil}"
FUSION_TYPES="${FUSION_TYPES:-concat film}"
LOSS_FUNCTIONS="${LOSS_FUNCTIONS:-WBCE focal}"
SEEDS="${SEEDS:-42}"
DRY_RUN="${DRY_RUN:-0}"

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
for seed in ${SEEDS}; do
    for variant in ${VARIANTS}; do
        for backbone in ${BACKBONES}; do
            cache_dir="${OVIT_FEATURE_ROOT:-/research/m345537/UnderXAI-OVIT-CACHE/features}/${variant}/${backbone}"
            have=$(ls "${cache_dir}" 2>/dev/null | wc -l)
            if [[ "${have}" -lt "${EXPECTED_PATIENTS}" ]]; then
                echo "  SKIP ${variant}/${backbone}: feature cache incomplete (${have}/${EXPECTED_PATIENTS})"
                continue
            fi
            for pooling in ${POOLING_TYPES}; do
                for fusion in ${FUSION_TYPES}; do
                    for loss in ${LOSS_FUNCTIONS}; do
                        submit --job-name="ovit-abl-${variant}-${backbone}-${pooling}-${fusion}-${loss}-s${seed}" \
                               --export=ALL,VARIANT="${variant}",BACKBONE="${backbone}",SEED="${seed}",POOLING_TYPE="${pooling}",FUSION_TYPE="${fusion}",LOSS_FUNCTION="${loss}" \
                               slurm/run_arm.sbatch
                        count=$((count + 1))
                    done
                done
            done
        done
    done
done

echo
echo "Submitted ${count} ablation arms. Monitor with: squeue -u \$USER"
echo "Rank when finished with: python3 rank_ablation.py"
