"""
Training losses for the classification head, shared by every training entry
point (``train_head.py``, ``nested_cv_ensemble.py``) so the loss construction
isn't duplicated and drifts between them.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Binary focal loss (Lin et al., 2017): down-weights already well-classified
    examples so training concentrates on the hard cases, on top of the same
    ``pos_weight`` class-imbalance correction the WBCE baseline uses.
    """

    def __init__(self, gamma: float = 2.0, pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", pos_weight, persistent=False)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=self.pos_weight, reduction="none"
        )
        prob = torch.sigmoid(logits)
        p_t = prob * labels + (1 - prob) * (1 - labels)
        focal_weight = (1 - p_t).clamp(min=0) ** self.gamma
        return (focal_weight * bce).mean()


def pairwise_ranking_loss(logits: torch.Tensor, labels: torch.Tensor,
                          margin: float = 1.0) -> torch.Tensor:
    """
    Differentiable soft-AUC: a smooth surrogate for the Wilcoxon-Mann-Whitney
    statistic that ROC-AUC equals.

    AUC is the probability that a random positive scores above a random
    negative. This penalises every positive/negative pair whose score gap is
    smaller than ``margin`` via ``softplus(margin - (s_pos - s_neg))``,
    directly pushing positives above negatives. Unlike BCE it optimises the
    *ranking* rather than the absolute probability, so it sharpens the ROC
    curve -- which is exactly what a recall-floor operating point needs to also
    clear the precision target -- without inflating logit confidence (BCE's
    failure mode that makes the validation loss diverge on a small set).

    ``labels`` may be soft (label smoothing); pairs are formed from the hard
    class, so smoothing does not corrupt the ordering. Returns 0 if the batch
    is single-class (no valid pairs).
    """
    labels = labels.reshape(-1)
    logits = logits.reshape(-1)
    hard = (labels >= 0.5)
    pos, neg = logits[hard], logits[~hard]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.new_zeros(())
    gaps = pos.unsqueeze(1) - neg.unsqueeze(0)          # [n_pos, n_neg]
    return F.softplus(margin - gaps).mean()


def focal_bce(logits: torch.Tensor, targets: torch.Tensor,
              pos_weight: Optional[torch.Tensor] = None, gamma: float = 2.0) -> torch.Tensor:
    """
    Focal BCE (Lin et al., 2017), functional and soft-target safe.

    Down-weights the already-confident examples by ``(1 - p_t) ** gamma`` on top
    of the ``pos_weight`` imbalance correction, so the gradient concentrates on
    the hard cases -- in this cohort the small set of hard positives that a plain
    BCE gives up on, which is exactly where recall is lost. Works with the soft
    targets produced by label smoothing / mixup (``p_t`` uses the soft target).
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight,
                                             reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * targets + (1 - p) * (1 - targets)
    return ((1 - p_t).clamp(min=0) ** gamma * bce).mean()


def asymmetric_loss(logits: torch.Tensor, targets: torch.Tensor,
                    gamma_pos: float = 1.0, gamma_neg: float = 4.0,
                    clip: float = 0.05) -> torch.Tensor:
    """
    Asymmetric loss (Ben-Baruch et al., 2020), binary form.

    Focuses harder on negatives (``gamma_neg`` > ``gamma_pos``) and shifts the
    negative probability down by ``clip`` before its focusing term, so easy
    negatives are discarded while positives keep contributing -- an
    imbalance/recall-oriented alternative to a large ``pos_weight`` that does not
    inflate positive-class confidence the way weighted BCE does. Soft targets
    interpolate the positive and negative branches.
    """
    p = torch.sigmoid(logits)
    p_neg = (p - clip).clamp(min=0) if clip > 0 else p
    los_pos = targets * (1 - p).clamp(min=1e-8).pow(gamma_pos) * torch.log(p.clamp(min=1e-8))
    los_neg = (1 - targets) * p_neg.clamp(min=1e-8).pow(gamma_neg) * torch.log((1 - p_neg).clamp(min=1e-8))
    return -(los_pos + los_neg).mean()


def make_loss(cfg: dict, pos_weight: torch.Tensor):
    """
    Build the training loss callable ``(logits, targets) -> scalar`` from config.

    ``loss`` in {"bce", "focal", "asymmetric"}. ``pos_weight`` is scaled by
    ``pos_weight_scale`` (a >1 value trades precision for recall); it is ignored
    by the asymmetric loss, which handles imbalance through its focusing terms.
    """
    kind = cfg.get("loss", "bce")
    scaled_pw = pos_weight * float(cfg.get("pos_weight_scale", 1.0))
    if kind == "bce":
        return lambda logits, targets: F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=scaled_pw)
    if kind == "focal":
        gamma = float(cfg.get("focal_gamma", 2.0))
        return lambda logits, targets: focal_bce(logits, targets, scaled_pw, gamma)
    if kind == "asymmetric":
        gp, gn = float(cfg.get("asl_gamma_pos", 1.0)), float(cfg.get("asl_gamma_neg", 4.0))
        clip = float(cfg.get("asl_clip", 0.05))
        return lambda logits, targets: asymmetric_loss(logits, targets, gp, gn, clip)
    raise ValueError(f"unknown loss {kind!r}")


def build_criterion(config: dict, pos_weight: torch.Tensor) -> nn.Module:
    """
    Construct the training loss from config.

    ``loss_function: "WBCE"`` (the published default) and any other value
    besides ``"focal"`` reproduce the original behavior exactly: weighted BCE
    for "WBCE", plain BCE otherwise.
    """
    loss_function = config.get("loss_function", "WBCE")
    if loss_function == "WBCE":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if loss_function == "focal":
        return FocalLoss(gamma=config.get("focal_gamma", 2.0), pos_weight=pos_weight)
    return nn.BCEWithLogitsLoss()
