"""
Central location for every filesystem path the pipeline depends on.

The original code hardcoded absolute paths from the author's machine
(``/home/ffati/...``) inside the dataset JSONs and config files, which made the
project impossible to run anywhere else. Everything is resolved here instead,
and every value can be overridden with an environment variable so the same
checkout runs on a login node, a SLURM worker, or a collaborator's machine.
"""

import os
from pathlib import Path

# Root of this repository.
REPO_ROOT = Path(__file__).resolve().parent

# Raw data: LS_PCS/<year>/nii/<patient_id>/ plus the original split JSONs.
DATA_ROOT = Path(os.environ.get("OVIT_DATA_ROOT", "/research/m345537/UnderXAI-OVIT-DATA"))

# Preprocessed volume tensors. Large (~100 GB), so kept outside the repo.
CACHE_ROOT = Path(os.environ.get("OVIT_CACHE_ROOT", "/research/m345537/UnderXAI-OVIT-CACHE"))

# Per-slice frozen-backbone features, keyed by (input variant, backbone).
FEATURE_ROOT = Path(os.environ.get("OVIT_FEATURE_ROOT", CACHE_ROOT / "features"))

# Rebuilt split manifests with working paths, written by prepare_data.py.
MANIFEST_DIR = Path(os.environ.get("OVIT_MANIFEST_DIR", REPO_ROOT / "data"))

# Experiment outputs: checkpoints, metrics, predictions.
RESULTS_ROOT = Path(os.environ.get("OVIT_RESULTS_ROOT", REPO_ROOT / "results"))

# Subdirectory holding the OV-Seg prediction for each patient.
OVSEG_SUBDIR = "ovseg_predictions_pod_om"

# Filename used for both the CT and its OV-Seg prediction.
VOLUME_FILENAME = "CT_masked.nii.gz"

# The three image inputs compared in the revision. "mask" is the original
# published input; "ct" and "ctxmask" are the variants the reviewers asked for.
INPUT_VARIANTS = ("mask", "ct", "ctxmask")

# Backbones compared in the ablation.
BACKBONES = ("google-32", "dinov3-small", "dinov3-base", "dinov3-large")

# Target volume geometry, unchanged from the original pipeline.
SPATIAL_SIZE = (224, 224, 256)


def patient_dir(year: int | str, patient_id: str) -> Path:
    """Directory holding one patient's CT and OV-Seg prediction."""
    return DATA_ROOT / "LS_PCS" / str(year) / "nii" / str(patient_id)


def cache_dir(patient_id: str) -> Path:
    """Directory holding one patient's preprocessed .pth tensors."""
    return CACHE_ROOT / "volumes" / str(patient_id)


def feature_path(variant: str, backbone: str, patient_id: str) -> Path:
    """Path to the cached per-slice features for one patient."""
    return FEATURE_ROOT / variant / backbone / f"{patient_id}.pth"
