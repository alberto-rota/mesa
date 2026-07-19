"""
Model definitions for PCS resectability classification.

The architecture is unchanged in spirit from the published version: a frozen
image-transformer backbone extracts a CLS embedding per axial slice, attention
pooling aggregates across slices, and an MLP head combines the pooled embedding
with encoded clinical features.

Restructured for the revision:

* The backbone and the trainable head are now separate modules. The backbone is
  frozen and therefore produces identical features every epoch, so features are
  extracted once (``extract_features.py``) and the head trains directly on the
  cache. This is what makes the 3x4 ablation grid affordable.

* DINOv3 ViT-S/16, ViT-B/16 and ViT-L/16 are added alongside the original
  ViT-B/32 backbone.

* ``VolumeProcessor`` previously left ``self.mean``/``self.std`` undefined for
  any backbone outside a hardcoded if/elif, which would surface as a confusing
  ``AttributeError`` deep in the forward pass. Normalisation constants are now
  looked up from the backbone registry.

* Backbone inference is chunked so that patch-16 models (4x the tokens of the
  original patch-32 model) fit in a 20 GB MIG slice.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, ViTModel

# ImageNet statistics, used by the DINOv3 family.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Inception-style statistics, used by the original google/vit checkpoints.
INCEPTION_MEAN = (0.5, 0.5, 0.5)
INCEPTION_STD = (0.5, 0.5, 0.5)

# Every supported backbone: HF id, loader class, normalisation, embedding width.
BACKBONES = {
    "google-16": {
        "hf_id": "google/vit-base-patch16-224-in21k",
        "loader": ViTModel,
        "mean": INCEPTION_MEAN,
        "std": INCEPTION_STD,
        "hidden_size": 768,
    },
    "google-32": {
        "hf_id": "google/vit-base-patch32-224-in21k",
        "loader": ViTModel,
        "mean": INCEPTION_MEAN,
        "std": INCEPTION_STD,
        "hidden_size": 768,
    },
    "dinov2-small": {
        "hf_id": "facebook/dinov2-small",
        "loader": AutoModel,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "hidden_size": 384,
    },
    "dinov2-base": {
        "hf_id": "facebook/dinov2-base",
        "loader": AutoModel,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "hidden_size": 768,
    },
    "dinov3-small": {
        "hf_id": "facebook/dinov3-vits16-pretrain-lvd1689m",
        "loader": AutoModel,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "hidden_size": 384,
    },
    "dinov3-base": {
        "hf_id": "facebook/dinov3-vitb16-pretrain-lvd1689m",
        "loader": AutoModel,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "hidden_size": 768,
    },
    "dinov3-large": {
        "hf_id": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "loader": AutoModel,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "hidden_size": 1024,
    },
}


def backbone_spec(name: str) -> dict:
    """Look up a backbone's configuration, with a helpful error if unknown."""
    if name not in BACKBONES:
        raise ValueError(
            f"Unknown feature_extractor {name!r}. Available: {sorted(BACKBONES)}"
        )
    return BACKBONES[name]


def load_backbone(name: str, device: torch.device | str = "cpu") -> nn.Module:
    """Load a pretrained backbone in eval mode with gradients disabled."""
    spec = backbone_spec(name)
    model = spec["loader"].from_pretrained(spec["hf_id"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model.to(device)


class VolumeProcessor(nn.Module):
    """
    Prepares axial slices for a 2D image transformer.

    Normalises intensities per volume (so that a patient's slices share a
    common scale), replicates the single channel to RGB, and applies the
    backbone's channel statistics.
    """

    def __init__(self, backbone: str):
        super().__init__()
        spec = backbone_spec(backbone)
        self.register_buffer("mean", torch.tensor(spec["mean"]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(spec["std"]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor, num_slices: int) -> torch.Tensor:
        """
        Args:
            x: Slices of shape [B*S, 1, H, W].
            num_slices: Slices per volume, used to normalise volume-wise.
        Returns:
            Tensor of shape [B*S, 3, H, W].
        """
        batch_slices = x.shape[0]
        batch_size = batch_slices // num_slices

        # Min-max normalise across each whole volume rather than per slice.
        volumes = x.reshape(batch_size, num_slices, x.shape[2], x.shape[3])
        flat = volumes.reshape(batch_size, -1)
        minimum = flat.min(dim=1)[0].view(batch_size, 1, 1, 1)
        maximum = flat.max(dim=1)[0].view(batch_size, 1, 1, 1)
        volumes = (volumes - minimum) / (maximum - minimum + 1e-6)

        x = volumes.reshape(batch_slices, 1, x.shape[2], x.shape[3])
        x = x.repeat(1, 3, 1, 1)
        return (x - self.mean) / self.std


class AttentionPooling(nn.Module):
    """Self-attention across slices, followed by mean pooling."""

    def __init__(self, input_dim: int, dropout_rate: float, attention_resc: int = 1):
        super().__init__()
        self.query = nn.Linear(input_dim, input_dim // attention_resc)
        self.key = nn.Linear(input_dim, input_dim // attention_resc)
        self.value = nn.Linear(input_dim, input_dim // attention_resc)
        self.norm = nn.LayerNorm(input_dim)
        self.drop = nn.Dropout(dropout_rate)
        self.output_dim = input_dim // attention_resc

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Slice features of shape [B, S, D].
        Returns:
            pooled: [B, D // attention_resc]
            weights: [B, S, S] attention map, retained for the XAI analysis.
        """
        x = self.norm(x)
        q, k, v = self.query(x), self.key(x), self.value(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(x.size(-1))
        weights = self.drop(F.softmax(scores, dim=-1))
        pooled = torch.matmul(weights, v).mean(dim=1)
        return pooled, weights


class ClinicalDataEncoder(nn.Module):
    """Encodes tabular clinical variables into a dense representation."""

    def __init__(self, clinical_dim: int, encoding_dim: int):
        super().__init__()
        self.encoding_dim = encoding_dim
        self.encoder = nn.Sequential(
            nn.LayerNorm(clinical_dim),
            nn.Linear(clinical_dim, encoding_dim),
            nn.BatchNorm1d(encoding_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class PCSHead(nn.Module):
    """
    The trainable part of the model: attention pooling, optional clinical
    encoder, and the MLP classifier.

    Operates on precomputed slice features, so it is shared by the end-to-end
    model and by training runs that read from the feature cache.
    """

    def __init__(self, config: dict, input_dim: int):
        super().__init__()
        dropout = config["dropout"]
        self.use_clinical = config["clinical_features"]

        self.attention_pool = AttentionPooling(input_dim, dropout, config["attention_resc"])
        pooled_dim = self.attention_pool.output_dim

        if self.use_clinical:
            self.clinical_encoder = ClinicalDataEncoder(
                config["clinical_input_dim"], config["clinical_encoding_dim"]
            )
            combined_dim = pooled_dim + config["clinical_encoding_dim"]
        else:
            self.clinical_encoder = None
            combined_dim = pooled_dim

        # The original head divides the width by 2, 8 and 32 in sequence. Those
        # divisions collapse to zero for narrow inputs (e.g. DINOv3-S with
        # attention_resc=2 gives 192 -> 6), so widths are floored at 8.
        widths = [combined_dim] + [max(combined_dim // d, 8) for d in (2, 8, 32)]
        layers: list[nn.Module] = [nn.LayerNorm(combined_dim)]
        for in_dim, out_dim in zip(widths[:-1], widths[1:]):
            layers += [
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
        layers.append(nn.Linear(widths[-1], 1))
        self.classifier = nn.Sequential(*layers)

    def forward(
        self, features: torch.Tensor, clinical_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            features: Slice features [B, S, D].
            clinical_features: Clinical vector [B, C], required if enabled.
        Returns:
            (logits [B, 1], attention weights [B, S, S], pooled features [B, D'])
        """
        pooled, attention = self.attention_pool(features)
        if self.use_clinical:
            if clinical_features is None:
                raise ValueError("clinical_features required but not provided")
            combined = torch.cat([pooled, self.clinical_encoder(clinical_features)], dim=1)
        else:
            combined = pooled
        return self.classifier(combined), attention, pooled


class Vit_Classifier(nn.Module):
    """
    End-to-end model: frozen backbone over slices, then :class:`PCSHead`.

    Used for feature extraction and for gradient-based explanation; routine
    training runs use ``PCSHead`` on cached features instead.
    """

    def __init__(self, config: dict, slice_chunk: int = 64):
        super().__init__()
        self.config = config
        self.backbone_name = config["feature_extractor"]
        self.slice_chunk = slice_chunk
        self.max_slices = 256

        self.feature_extractor = load_backbone(self.backbone_name)
        self.volume_processor = VolumeProcessor(self.backbone_name)
        self.head = PCSHead(config, backbone_spec(self.backbone_name)["hidden_size"])

    def _validate_input(self, images: torch.Tensor) -> None:
        if images.dim() != 5:
            raise ValueError(f"Expected 5D input (B,C,H,W,S), got {images.dim()}D")
        if images.size(1) != 1:
            raise ValueError(f"Expected 1 channel, got {images.size(1)}")
        if images.size(-1) > self.max_slices:
            raise ValueError(f"Max slices exceeded: {images.size(-1)} > {self.max_slices}")

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """
        Run the frozen backbone over every slice.

        Args:
            images: Volume batch [B, 1, H, W, S].
        Returns:
            Slice features [B, S, D].
        """
        self._validate_input(images)
        batch_size, _, height, width, num_slices = images.shape

        slices = images.permute(0, 4, 1, 2, 3).reshape(-1, 1, height, width)
        slices = self.volume_processor(slices, num_slices)

        # Chunked so that patch-16 backbones fit in a 20 GB MIG slice.
        outputs = []
        with torch.no_grad():
            for start in range(0, slices.shape[0], self.slice_chunk):
                chunk = slices[start : start + self.slice_chunk]
                outputs.append(self.feature_extractor(chunk).last_hidden_state[:, 0, :])
        return torch.cat(outputs, dim=0).reshape(batch_size, num_slices, -1)

    def forward(
        self, images: torch.Tensor, clinical_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.head(self.encode(images), clinical_features)
