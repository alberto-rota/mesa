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

# The image inputs compared in the revision. "mask" is the original published
# input; "ct" and "ctxmask" are the variants the reviewers asked for. "maskoh"
# (scale-preserving one-hot lesion) and "ctcrop" (scale-preserving plain CT)
# use the fixed-FOV crop geometry defined in CROP_* below. "ct" vs "ctcrop"
# isolates the effect of the scale fix; "ctcrop" vs "maskoh" isolates the
# effect of the one-hot lesion encoding.
INPUT_VARIANTS = ("mask", "ct", "ctxmask", "maskoh", "ctcrop")

# Backbones compared in the ablation.
BACKBONES = ("google-32", "google-16", "dinov2-small", "dinov2-base",
             "dinov3-small", "dinov3-base", "dinov3-large")

# Target volume geometry for the "mask"/"ct"/"ctxmask" variants, unchanged from
# the original pipeline: every whole volume is resized into this fixed voxel
# box. Note that this discards physical scale -- because patients' fields of
# view vary widely, each is squashed by a different factor, so a 4 cm lesion
# ends up a different pixel size in every patient.
SPATIAL_SIZE = (224, 224, 256)

# Scale-preserving, lesion-centered crop geometry for the "maskoh" variant
# (revision item 1(a)+2). Instead of resizing the whole volume, the input is
# resampled to a fixed isotropic spacing and then a fixed *physical* field of
# view is cropped/padded around the lesion centroid. A 4 cm lesion is then 4 cm
# for every patient -- the same physical space the radiomics baseline lives in.
# The 336 x 336 x 432 mm field of view contains the union-of-disease bounding
# box for essentially every patient (sampled cohort max extent 338 x 247 x
# 400 mm); only the single most-extensive case touches the in-plane border.
# In-plane stays 224 so slices feed the 224-pretrained backbones without any
# position-embedding interpolation or per-slice resize.
CROP_SPACING = (1.5, 1.5, 1.5)   # mm, isotropic
CROP_SIZE = (224, 224, 288)      # voxels -> 336 x 336 x 432 mm field of view

# OV-Seg label values in the raw prediction: pelvic/ovarian disease and omental
# disease. Used to build the one-hot channels of the "maskoh" variant.
LABEL_PELVIC = 1
LABEL_OMENTAL = 9


def patient_dir(year: int | str, patient_id: str) -> Path:
    """Directory holding one patient's CT and OV-Seg prediction."""
    return DATA_ROOT / "LS_PCS" / str(year) / "nii" / str(patient_id)


def cache_dir(patient_id: str) -> Path:
    """Directory holding one patient's preprocessed .pth tensors."""
    return CACHE_ROOT / "volumes" / str(patient_id)


def feature_path(variant: str, backbone: str, patient_id: str) -> Path:
    """Path to the cached per-slice features for one patient."""
    return FEATURE_ROOT / variant / backbone / f"{patient_id}.pth"
