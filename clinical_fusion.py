"""
Clinical variables and multimodal fusion for the image-only maskoh head.

The image branch tops out at ROC-AUC ~0.81 (see ``MASKOH_RESULTS.md``); the
recall/precision targets need a sharper decision, which the clinical variables
can supply. This module holds (a) a restricted, log-aware clinical feature set
and its train-only normaliser, and (b) a fusion head that combines the frozen
per-slice image features with the clinical vector under several fusion
strategies, so the strategies can be ablated on equal footing.

Clinical set (HE4 excluded by request):
    age, log(CA125), FIGO stage.
CA125 spans 7 - 31000 U/mL (right-skewed by orders of magnitude), so a raw
z-score is dominated by a handful of patients; ``log1p`` is the informative
transform, and CA125 enters only through it (not the raw column as well). FIGO
stage is missing for ~30% and, when present, is nearly always III -- so its
signal lives mostly in the "III vs IV / missing" indicator, modelled explicitly.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

import paths
from pcs_dataset import MISSING_SENTINEL
from feature_dataset import FeatureDataset

AGE = "Age at diagnosis"
CA125 = "CA125 (U/mL)"
FIGO = "Ovarian/Peritoneum/Fallopian Tube Cancer FIGO Staging"

# Raw columns pulled from the manifest (HE4 deliberately omitted). log(CA125) is
# derived from the CA125 column, not read from disk.
RAW_FEATURES = [AGE, CA125, FIGO]
# Columns that carry a missing-value sentinel worth flagging (age is complete).
MISSING_FLAG_COLS = [CA125, FIGO]


def _raw_matrix(records: List[dict]) -> np.ndarray:
    return np.asarray(
        [[float(r.get(f, MISSING_SENTINEL)) for f in RAW_FEATURES] for r in records],
        dtype=np.float64,
    )


@dataclass
class FusionClinicalNormalizer:
    """
    Median-impute + z-score + clip for {age, logCA125, FIGO}, fit on the
    training records only, with missing indicators for CA125 and FIGO.

    Output layout (dim = 5): ``[z_age, z_logca125, z_figo, miss_ca125,
    miss_figo]``. Standardised values are clipped to +/- ``clip`` so the extreme
    CA125 tail cannot dominate the gradient even after the log.
    """

    medians: np.ndarray      # over [age, logca125, figo]
    means: np.ndarray
    stds: np.ndarray
    clip: float = 5.0

    @staticmethod
    def _expand(raw: np.ndarray) -> np.ndarray:
        """[age, ca125, figo] -> [age, logca125, figo] with NaN for missing."""
        obs = np.where(raw == MISSING_SENTINEL, np.nan, raw)
        age, ca125, figo = obs[:, 0], obs[:, 1], obs[:, 2]
        logca125 = np.log1p(ca125)  # NaN propagates where CA125 is missing
        return np.stack([age, logca125, figo], axis=1)

    @classmethod
    def fit(cls, records: List[dict], clip: float = 5.0) -> "FusionClinicalNormalizer":
        cols = cls._expand(_raw_matrix(records))
        medians = np.nanmedian(cols, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
        imputed = np.where(np.isnan(cols), medians, cols)
        means = imputed.mean(axis=0)
        stds = imputed.std(axis=0)
        stds = np.where(stds < 1e-6, 1.0, stds)
        return cls(medians.astype(np.float32), means.astype(np.float32),
                   stds.astype(np.float32), clip=clip)

    def transform(self, records: List[dict]) -> np.ndarray:
        raw = _raw_matrix(records)
        cols = self._expand(raw)                       # [N, 3], NaN = missing
        missing = np.isnan(cols)
        imputed = np.where(missing, self.medians, cols)
        z = np.clip((imputed - self.means) / self.stds, -self.clip, self.clip)
        # Indicators: CA125 (drives the logCA125 col) and FIGO.
        miss_ca125 = missing[:, 1:2].astype(np.float32)
        miss_figo = missing[:, 2:3].astype(np.float32)
        return np.concatenate([z.astype(np.float32), miss_ca125, miss_figo], axis=1)

    @property
    def output_dim(self) -> int:
        return 5


class FusionDataset(torch.utils.data.Dataset):
    """
    Frozen per-slice image features + the restricted clinical vector for one split.

    Wraps ``FeatureDataset`` (image side, ``use_clinical=False``) and attaches
    the clinical vector built from the same patient records, so the two
    modalities stay aligned by construction.
    """

    def __init__(self, split: Optional[str], backbone: str, normalizer: FusionClinicalNormalizer,
                 variant: str = "maskoh", patients: Optional[List[dict]] = None,
                 excluded_years: tuple = (2015,)):
        self.image = FeatureDataset(split=split, variant=variant, backbone=backbone,
                                    use_clinical=False, patients=patients,
                                    excluded_years=excluded_years)
        self.records = self.image.records
        self.labels = self.image.labels
        self.clinical = normalizer.transform(self.records).astype(np.float32)

    def __len__(self) -> int:
        return len(self.image)

    @property
    def feature_dim(self) -> int:
        return self.image.feature_dim

    @property
    def clinical_dim(self) -> int:
        return self.clinical.shape[1]

    def pos_weight(self) -> float:
        return self.image.pos_weight()

    def patient_ids(self) -> List[str]:
        return self.image.patient_ids()

    def __getitem__(self, idx: int) -> dict:
        item = self.image[idx]
        item["clinical"] = torch.from_numpy(self.clinical[idx])
        return item


# --------------------------------------------------------------------------
# Fusion model. Shares the image branch with train_maskoh (gated-MIL pooling +
# frozen-feature regularisation) and adds a clinical branch + a fusion rule.
# --------------------------------------------------------------------------
class ClinicalEncoder(nn.Module):
    """LayerNorm/GELU MLP encoding the clinical vector (no BatchNorm, to match
    the image branch and keep train/eval statistics identical)."""

    def __init__(self, clinical_dim: int, hidden: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(clinical_dim),
            nn.Linear(clinical_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, out_dim), nn.GELU(),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _mlp_classifier(in_dim: int, hidden_dims, dropout: float) -> nn.Sequential:
    widths = [in_dim, *hidden_dims]
    layers: list[nn.Module] = []
    for i, o in zip(widths[:-1], widths[1:]):
        layers += [nn.LayerNorm(i), nn.Linear(i, o), nn.GELU(), nn.Dropout(dropout)]
    layers += [nn.LayerNorm(widths[-1]), nn.Linear(widths[-1], 1)]
    return nn.Sequential(*layers)


class FusionHead(nn.Module):
    """
    Multimodal resectability head with a selectable fusion strategy.

    Strategies (``fusion``):
      * ``image``    -- image branch only (the maskoh baseline).
      * ``clinical`` -- clinical branch only.
      * ``concat``   -- early/feature fusion: [image_embed ++ clinical_embed] -> MLP.
      * ``film``     -- clinical FiLM-modulates the pooled image, then concatenated.
      * ``late``     -- decision fusion: separate image and clinical logits combined
                        by a learned (softmax) weight.

    With ``aux_head=True`` (concat/film) the pooled image and the clinical
    embedding each get their own auxiliary logit, so an auxiliary loss can force
    both modalities to be independently predictive instead of one free-riding.
    """

    def __init__(self, input_dim: int, clinical_dim: int, fusion: str = "concat",
                 hidden_dims=(256, 64), attn_hidden: int = 128, dropout: float = 0.3,
                 clinical_hidden: int = 32, clinical_embed: int = 16,
                 feature_noise: float = 0.0, slice_dropout: float = 0.0,
                 clinical_dropout: float = 0.0, aux_head: bool = False):
        super().__init__()
        # Import here to avoid a circular import at module load.
        from train_maskoh import GatedAttentionMIL

        self.fusion = fusion
        self.aux_head = aux_head and fusion in ("concat", "film")
        self.feature_noise = feature_noise
        self.slice_dropout = slice_dropout
        self.clinical_dropout = clinical_dropout

        self.pool = GatedAttentionMIL(input_dim, attn_hidden, dropout)
        pooled_dim = self.pool.output_dim

        if fusion != "clinical":
            self.image_embed = nn.Sequential(
                nn.LayerNorm(pooled_dim), nn.Linear(pooled_dim, hidden_dims[0]), nn.GELU())
            img_dim = hidden_dims[0]
        if fusion != "image":
            self.clinical_encoder = ClinicalEncoder(clinical_dim, clinical_hidden,
                                                    clinical_embed, dropout)

        if fusion == "image":
            combined = pooled_dim
            self.classifier = _mlp_classifier(combined, hidden_dims, dropout)
        elif fusion == "clinical":
            self.classifier = _mlp_classifier(clinical_embed, hidden_dims, dropout)
        elif fusion == "concat":
            self.classifier = _mlp_classifier(img_dim + clinical_embed, hidden_dims, dropout)
        elif fusion == "film":
            self.to_gamma = nn.Linear(clinical_embed, img_dim)
            self.to_beta = nn.Linear(clinical_embed, img_dim)
            for m in (self.to_gamma, self.to_beta):
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)  # start as identity
            self.classifier = _mlp_classifier(img_dim + clinical_embed, hidden_dims, dropout)
        elif fusion == "late":
            self.image_logit = _mlp_classifier(img_dim, hidden_dims, dropout)
            self.clinical_logit = _mlp_classifier(clinical_embed, hidden_dims, dropout)
            self.late_weight = nn.Parameter(torch.zeros(2))  # softmax -> learned mix
        else:
            raise ValueError(f"unknown fusion {fusion!r}")

        if self.aux_head:
            self.image_aux = nn.Linear(img_dim, 1)
            self.clinical_aux = nn.Linear(clinical_embed, 1)

    def _regularise(self, features: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return features
        if self.feature_noise > 0:
            features = features + self.feature_noise * torch.randn_like(features)
        if self.slice_dropout > 0:
            keep = (torch.rand(features.shape[:2], device=features.device)
                    >= self.slice_dropout).float().unsqueeze(-1)
            features = features * keep / (1 - self.slice_dropout)
        return features

    def forward(self, features: torch.Tensor, clinical: torch.Tensor):
        """Returns (logit, weights, aux) where aux = (image_logit, clinical_logit)
        or None. ``weights`` are the per-slice attention weights (None for
        clinical-only)."""
        weights, img_emb, clin_emb = None, None, None
        if self.fusion != "clinical":
            pooled, weights = self.pool(self._regularise(features))
            img_emb = self.image_embed(pooled)
        if self.fusion != "image":
            c = clinical
            if self.training and self.clinical_dropout > 0:
                c = nn.functional.dropout(c, self.clinical_dropout)
            clin_emb = self.clinical_encoder(c)

        aux = None
        if self.fusion == "image":
            logit = self.classifier(pooled)
        elif self.fusion == "clinical":
            logit = self.classifier(clin_emb)
        elif self.fusion == "concat":
            logit = self.classifier(torch.cat([img_emb, clin_emb], dim=1))
        elif self.fusion == "film":
            modulated = img_emb * (1 + self.to_gamma(clin_emb)) + self.to_beta(clin_emb)
            logit = self.classifier(torch.cat([modulated, clin_emb], dim=1))
        elif self.fusion == "late":
            li, lc = self.image_logit(img_emb), self.clinical_logit(clin_emb)
            w = torch.softmax(self.late_weight, dim=0)
            logit = w[0] * li + w[1] * lc
            aux = (li, lc)
        if self.aux_head:
            aux = (self.image_aux(img_emb), self.clinical_aux(clin_emb))
        return logit, weights, aux
