"""
PCS (primary cytoreductive surgery) dataset.

Rewritten for the revision. Changes from the original implementation:

* **Lazy loading.** The original ``_load_data`` read every patient volume into
  RAM inside ``__init__``. At 224x224x256 float32 that is ~51 MB per volume and
  ~24 GB for the training split alone (more when a mask is also requested),
  which does not fit alongside the model. Volumes are now memory-mapped from the
  preprocessed cache and read per item.

* **Selectable image input.** ``seg`` / ``seg_as_im`` are replaced by a single
  ``input_variant`` in {mask, ct, ctxmask}, covering the published input and the
  two variants requested in review.

* **Correct clinical normalisation.** The original computed
  ``clinical_features.mean(dim=0)`` on a 4-element per-patient vector, i.e. it
  averaged age, CA125, HE4 and FIGO stage *together* and divided each patient's
  values by that patient's own spread. Statistics are now fit per feature across
  the training split and applied unchanged to val/test.

* **Explicit missing-data handling.** ``-1`` is a missing-value sentinel in the
  source data (FIGO stage is missing for 102/326 training patients). Sentinels
  are imputed with the training median and flagged with an indicator column
  rather than being fed to the network as the number -1.

* **No silent failure fallback.** The original ``__getitem__`` caught every
  exception and returned item 0 instead, which would quietly duplicate one
  patient across the epoch and corrupt metrics. Errors now propagate.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

import paths

logger = logging.getLogger(__name__)

# Clinical variables used by the model, in a fixed order.
CLINICAL_FEATURES = [
    "Age at diagnosis",
    "CA125 (U/mL)",
    "HE4 (pmol/l)",
    "Ovarian/Peritoneum/Fallopian Tube Cancer FIGO Staging",
]

# Value used in the source data to encode "not recorded".
MISSING_SENTINEL = -1


@dataclass
class ClinicalNormalizer:
    """
    Per-feature median imputation and z-scoring, fit on the training split only.

    Fitting on train alone matters here: val and test are small (64 and 75
    patients), and normalising them with their own statistics would leak
    split-level information into the features.
    """

    medians: np.ndarray
    means: np.ndarray
    stds: np.ndarray
    add_missing_indicators: bool = True

    @classmethod
    def fit(cls, rows: np.ndarray, add_missing_indicators: bool = True) -> "ClinicalNormalizer":
        observed = np.where(rows == MISSING_SENTINEL, np.nan, rows)
        medians = np.nanmedian(observed, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)

        imputed = np.where(np.isnan(observed), medians, observed)
        means = imputed.mean(axis=0)
        # Guard against a constant column producing a divide-by-zero.
        stds = imputed.std(axis=0)
        stds = np.where(stds < 1e-6, 1.0, stds)
        return cls(
            medians=medians.astype(np.float32),
            means=means.astype(np.float32),
            stds=stds.astype(np.float32),
            add_missing_indicators=add_missing_indicators,
        )

    def transform(self, row: np.ndarray) -> np.ndarray:
        missing = row == MISSING_SENTINEL
        imputed = np.where(missing, self.medians, row)
        scaled = (imputed - self.means) / self.stds
        if self.add_missing_indicators:
            return np.concatenate([scaled, missing.astype(np.float32)])
        return scaled

    @property
    def output_dim(self) -> int:
        base = len(self.medians)
        return base * 2 if self.add_missing_indicators else base

    def to_dict(self) -> dict:
        return {
            "medians": self.medians.tolist(),
            "means": self.means.tolist(),
            "stds": self.stds.tolist(),
            "add_missing_indicators": self.add_missing_indicators,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "ClinicalNormalizer":
        return cls(
            medians=np.asarray(payload["medians"], dtype=np.float32),
            means=np.asarray(payload["means"], dtype=np.float32),
            stds=np.asarray(payload["stds"], dtype=np.float32),
            add_missing_indicators=payload["add_missing_indicators"],
        )


@dataclass
class LegacyClinicalNormalizer:
    """
    Reproduces the original per-patient normalization bug, verbatim.

    The original ``pcs_dataset.py`` computed ``row.mean()`` / ``row.std()``
    over a patient's own 4 raw clinical values (age, CA125, HE4, FIGO) and used
    that to scale the row -- i.e. it standardized each patient against their
    own within-row spread rather than against the cohort. It also fed the -1
    missing-value sentinel into that computation unimputed.

    This class exists to test, in isolation, whether that specific bug
    contributed to the previously reported numbers -- it is not a recommended
    setting. Stateless: nothing is fit on the training split, since the
    original computed this per-row with no cohort statistics at all.
    """

    add_missing_indicators: bool = False  # the original had no such concept

    @classmethod
    def fit(cls, rows: np.ndarray) -> "LegacyClinicalNormalizer":
        return cls()

    def transform(self, row: np.ndarray) -> np.ndarray:
        row = row.astype(np.float32)
        mean = row.mean()
        std = row.std() + 1e-6
        return (row - mean) / std

    @property
    def output_dim(self) -> int:
        return len(CLINICAL_FEATURES)

    def to_dict(self) -> dict:
        return {"kind": "legacy_per_patient"}


def load_clinical_matrix_from_patients(patients: List[dict]) -> np.ndarray:
    """Raw clinical matrix for an explicit list of patient records."""
    return np.asarray(
        [[float(p.get(f, MISSING_SENTINEL)) for f in CLINICAL_FEATURES] for p in patients],
        dtype=np.float32,
    )


def load_clinical_matrix(manifest_path: str | Path) -> np.ndarray:
    """Read the raw clinical matrix for a split, for fitting the normalizer."""
    with open(manifest_path) as handle:
        patients = json.load(handle)["patients"]
    return load_clinical_matrix_from_patients(patients)


def fit_normalizer(
    patients: List[dict], add_missing_indicators: bool = True, mode: str = "fixed"
) -> "ClinicalNormalizer | LegacyClinicalNormalizer":
    """
    Build the clinical normalizer from an explicit list of patient records.

    Used directly by ``fit_normalizer_on_train`` (the fixed train split) and by
    nested cross-validation, where the "training" cohort is a fold-specific
    subset rather than a file on disk.

    Args:
        mode: "fixed" (cohort-level, train-only stats, imputed -- the default,
            correct behavior) or "legacy" (the original per-patient bug; see
            LegacyClinicalNormalizer).
    """
    train_matrix = load_clinical_matrix_from_patients(patients)
    if mode == "legacy":
        return LegacyClinicalNormalizer.fit(train_matrix)
    if mode == "fixed":
        return ClinicalNormalizer.fit(train_matrix, add_missing_indicators=add_missing_indicators)
    raise ValueError(f"Unknown clinical normalization mode {mode!r}")


def fit_normalizer_on_train(
    add_missing_indicators: bool = True, mode: str = "fixed"
) -> "ClinicalNormalizer | LegacyClinicalNormalizer":
    """Convenience helper: build the clinical normalizer from the fixed training split."""
    with open(paths.MANIFEST_DIR / "train.json") as handle:
        patients = json.load(handle)["patients"]
    return fit_normalizer(patients, add_missing_indicators=add_missing_indicators, mode=mode)


class PCSDataset(Dataset):
    """
    Loads preprocessed volumes and clinical features for PCS patients.

    Args:
        manifest: Path to a split manifest written by ``prepare_data.py``.
        input_variant: Which cached image to use -- "mask" (the published
            input), "ct", or "ctxmask".
        clinical_normalizer: Fit on the training split; required whenever
            clinical features are enabled.
        use_clinical: Whether to return clinical features.
        transform: Optional augmentation applied to the image during training.
        is_training: Enables ``transform``.
        excluded_years: Years to drop from the split.
        binarize_mask: Collapse OV-Seg labels {0,1,9} to {0,1}. The published
            model used the raw label values, so this defaults to False.
    """

    def __init__(
        self,
        manifest: str | Path,
        input_variant: str = "mask",
        clinical_normalizer: Optional[ClinicalNormalizer] = None,
        use_clinical: bool = True,
        transform: Optional[Any] = None,
        is_training: bool = False,
        excluded_years: List[int] = (2015,),
        binarize_mask: bool = False,
    ):
        super().__init__()
        if input_variant not in paths.INPUT_VARIANTS:
            raise ValueError(
                f"input_variant must be one of {paths.INPUT_VARIANTS}, got {input_variant!r}"
            )
        if use_clinical and clinical_normalizer is None:
            raise ValueError(
                "clinical_normalizer is required when use_clinical=True. "
                "Fit it on the training split with ClinicalNormalizer.fit()."
            )

        self.input_variant = input_variant
        self.normalizer = clinical_normalizer
        self.use_clinical = use_clinical
        self.transform = transform
        self.is_training = is_training
        self.binarize_mask = binarize_mask

        with open(manifest) as handle:
            payload = json.load(handle)
        self.split = payload.get("split", Path(manifest).stem)

        self.records: List[dict] = []
        missing_cache: List[str] = []
        for patient in payload["patients"]:
            if patient["year"] in tuple(excluded_years):
                continue
            volume = Path(patient["cache_dir"]) / f"{input_variant}.pth"
            if not volume.is_file():
                missing_cache.append(patient["patient_id"])
                continue
            self.records.append({**patient, "volume_path": str(volume)})

        if missing_cache:
            raise FileNotFoundError(
                f"{len(missing_cache)} patients have no cached '{input_variant}' volume "
                f"(e.g. {missing_cache[:5]}). Run preprocess.py first."
            )

        # "Residual tumor" is recorded as 0/1/2; 2 is collapsed into the
        # positive class, matching the original implementation.
        self.labels = np.asarray(
            [min(int(r["label"]), 1) for r in self.records], dtype=np.int64
        )
        self.clinical = np.asarray(
            [[float(r.get(f, MISSING_SENTINEL)) for f in CLINICAL_FEATURES] for r in self.records],
            dtype=np.float32,
        )

    def __len__(self) -> int:
        return len(self.records)

    @property
    def clinical_dim(self) -> int:
        return self.normalizer.output_dim if self.use_clinical else 0

    def class_counts(self) -> Dict[int, int]:
        values, counts = np.unique(self.labels, return_counts=True)
        return {int(v): int(c) for v, c in zip(values, counts)}

    def pos_weight(self) -> float:
        """Negative-to-positive ratio, for the weighted BCE loss."""
        counts = self.class_counts()
        return counts.get(0, 0) / max(counts.get(1, 0), 1)

    def patient_ids(self) -> List[str]:
        return [r["patient_id"] for r in self.records]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        record = self.records[idx]

        # mmap keeps peak memory at one volume per worker rather than the
        # whole split.
        image = torch.load(record["volume_path"], map_location="cpu", mmap=True).float()

        if self.input_variant == "mask" and self.binarize_mask:
            image = (image > 0).float()

        if self.is_training and self.transform is not None:
            image = torch.from_numpy(self.transform(image=image.numpy())["image"])

        sample = {
            "image": image,
            "label": F.one_hot(torch.tensor(self.labels[idx]), num_classes=2).float(),
            "patient_id": record["patient_id"],
        }
        if self.use_clinical:
            sample["clinical_features"] = torch.from_numpy(
                self.normalizer.transform(self.clinical[idx]).astype(np.float32)
            )
        return sample
