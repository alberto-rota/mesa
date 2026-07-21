"""
Dataset over precomputed frozen-backbone features.

Because the backbone never receives gradients, its per-slice output is constant
across epochs and runs. Training therefore reads a [256, D] tensor per patient
instead of decoding and encoding a 26 MB volume, which is what lets a full
training run finish in seconds inside a 20 GB MIG slice.

The whole split fits in memory here (465 x 256 x 1024 float16 is under 250 MB
even for the largest backbone), so features are loaded once at construction.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

import paths
from pcs_dataset import CLINICAL_FEATURES, MISSING_SENTINEL, ClinicalNormalizer


class FeatureDataset(Dataset):
    """
    Loads cached slice features, labels and clinical variables for one split.

    Args:
        split: "train", "val" or "test". Ignored when ``patients`` is given.
        variant: Image input the features were extracted from.
        backbone: Backbone the features were extracted with.
        clinical_normalizer: Fit on the training split.
        use_clinical: Whether to return clinical features.
        excluded_years: Years to drop.
        patients: Explicit list of patient records (manifest-shaped dicts) to
            use instead of reading ``split``'s manifest file. Lets a caller
            build a dataset over an arbitrary patient subset -- e.g. a nested
            cross-validation fold -- while reusing the same feature-cache and
            normalization logic as the fixed train/val/test grid.
    """

    def __init__(
        self,
        split: Optional[str] = None,
        variant: str = "",
        backbone: str = "",
        clinical_normalizer: Optional[ClinicalNormalizer] = None,
        use_clinical: bool = True,
        excluded_years: tuple = (2015,),
        patients: Optional[List[dict]] = None,
    ):
        super().__init__()
        if use_clinical and clinical_normalizer is None:
            raise ValueError("clinical_normalizer is required when use_clinical=True")
        if patients is None and split is None:
            raise ValueError("either split or patients must be given")

        self.split = split if split is not None else "custom"
        self.variant = variant
        self.backbone = backbone
        self.use_clinical = use_clinical
        self.normalizer = clinical_normalizer

        if patients is None:
            with open(paths.MANIFEST_DIR / f"{split}.json") as handle:
                patients = json.load(handle)["patients"]

        self.records: List[dict] = []
        features, missing = [], []
        for patient in patients:
            if patient["year"] in excluded_years:
                continue
            path = paths.feature_path(variant, backbone, patient["patient_id"])
            if not path.is_file():
                missing.append(patient["patient_id"])
                continue
            features.append(torch.load(path, map_location="cpu"))
            self.records.append(patient)

        if missing:
            raise FileNotFoundError(
                f"{len(missing)} patients missing features for {variant}/{backbone} "
                f"(e.g. {missing[:5]}). Run extract_features.py first."
            )

        self.features = torch.stack(features)
        self.labels = np.asarray([min(int(r["label"]), 1) for r in self.records], dtype=np.int64)
        raw_clinical = np.asarray(
            [[float(r.get(f, MISSING_SENTINEL)) for f in CLINICAL_FEATURES] for r in self.records],
            dtype=np.float32,
        )
        self.clinical = (
            np.stack([self.normalizer.transform(row) for row in raw_clinical]).astype(np.float32)
            if use_clinical
            else np.zeros((len(self.records), 0), dtype=np.float32)
        )

    def __len__(self) -> int:
        return len(self.records)

    @property
    def feature_dim(self) -> int:
        return self.features.shape[-1]

    @property
    def clinical_dim(self) -> int:
        return self.clinical.shape[1]

    def class_counts(self) -> Dict[int, int]:
        values, counts = np.unique(self.labels, return_counts=True)
        return {int(v): int(c) for v, c in zip(values, counts)}

    def pos_weight(self) -> float:
        counts = self.class_counts()
        return counts.get(0, 0) / max(counts.get(1, 0), 1)

    def patient_ids(self) -> List[str]:
        return [r["patient_id"] for r in self.records]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = {
            "features": self.features[idx].float(),
            "label": F.one_hot(torch.tensor(self.labels[idx]), num_classes=2).float(),
            "patient_id": self.records[idx]["patient_id"],
        }
        if self.use_clinical:
            sample["clinical_features"] = torch.from_numpy(self.clinical[idx])
        return sample
