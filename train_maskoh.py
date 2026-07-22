"""
Train an image-only resectability head on the "maskoh" features.

``maskoh`` is the corrected, scale-preserving, one-hot-lesion input (revision
item 1(a)+2): every patient is resampled to a fixed physical field of view so a
4 cm lesion is 4 cm for everyone, and the OV-Seg label map is fed as one-hot
channels (0: pelvic/ovarian, 1: omental, 2: masked CT) instead of a single
channel whose omental voxels carried nine times the intensity of pelvic ones.

This script is deliberately separate from ``train_head.py`` (the ablation-grid
workhorse, which reproduces the *published* architecture bit-for-bit). Here the
goal is different: image features only -- no clinical variables -- and a clean,
smoothly converging optimisation. The changes that buy that smoothness, over
the published head, are:

* **No BatchNorm in the head.** The published classifier stacks ``BatchNorm1d``
  layers; with the published effective batch and a 35% minority class the batch
  statistics jump between steps and the train/eval running-stat mismatch makes
  the validation AUC curve jagged. The head here is LayerNorm + GELU, whose
  statistics are per-sample and identical in train and eval.

* **Large batch.** The features are precomputed [S, D] tensors of a few hundred
  KB, so the whole training split fits on one H100 many times over. A large
  batch (default 64, up to full-batch) removes the minibatch-gradient noise that
  the published batch_size=2 + 16-step accumulation could never escape, without
  costing anything.

* **Gated-attention MIL pooling** (Ilse et al., 2018) instead of
  self-attention-then-mean. A single learned context scores each slice; it is
  the standard, stable inductive bias for "many slices, one bag label" and does
  not build an S x S attention matrix that mean-pooling then washes out.

* **Weight EMA.** An exponential moving average of the weights is what actually
  gets evaluated and checkpointed. EMA tracks the centre of the loss basin
  rather than the last noisy step, so the validation curve is smooth and the
  selected model is not a lucky single epoch.

* **Warmup then cosine.** A short linear warmup avoids the early-epoch spikes a
  cold AdamW takes on a fresh head, then a single cosine decay to a small floor.

* **Supervision.** ``pos_weight`` for the imbalance plus optional label
  smoothing and optional manifold mixup on the slice features, both off by
  default and exposed as knobs.

Usage:
    python train_maskoh.py --backbone dinov3-base --seed 42
    python train_maskoh.py --backbone dinov3-base --seeds 0 1 2 --tag smooth-v1
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import evaluation
import paths
import wandb_logging
from feature_dataset import FeatureDataset
from losses import pairwise_ranking_loss
from seeding import seed_worker, seeded_generator, set_seed

VARIANT = "maskoh"


# --------------------------------------------------------------------------
# Model: gated-attention MIL pooling + LayerNorm/GELU classifier, image only.
# --------------------------------------------------------------------------
class GatedAttentionMIL(nn.Module):
    """
    Gated-attention pooling over slices (Ilse et al., 2018, "Attention-based
    Deep Multiple Instance Learning").

    Each slice ``s`` gets a scalar weight ``a_s = softmax_s(w^T (tanh(V x_s) *
    sigmoid(U x_s)))`` and the bag embedding is ``sum_s a_s x_s``. The gate
    (tanh * sigmoid) lets the network both select and suppress slices, which a
    plain softmax-attention cannot. The per-slice weights are returned for the
    XAI analysis (which slices drove the prediction).
    """

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.attn_v = nn.Linear(input_dim, hidden_dim)
        self.attn_u = nn.Linear(input_dim, hidden_dim)
        self.attn_w = nn.Linear(hidden_dim, 1)
        self.drop = nn.Dropout(dropout)
        self.output_dim = input_dim

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.norm(x)                                  # [B, S, D]
        gate = torch.tanh(self.attn_v(x)) * torch.sigmoid(self.attn_u(x))
        scores = self.attn_w(gate).squeeze(-1)            # [B, S]
        weights = self.drop(F.softmax(scores, dim=-1))
        pooled = torch.einsum("bs,bsd->bd", weights, x)   # [B, D]
        return pooled, weights


class MaskohHead(nn.Module):
    """Image-only head: gated-MIL pooling then a LayerNorm/GELU MLP."""

    def __init__(self, input_dim: int, hidden_dims=(256, 64),
                 attn_hidden: int = 128, dropout: float = 0.2,
                 feature_noise: float = 0.0, slice_dropout: float = 0.0):
        super().__init__()
        # Frozen-feature regularisation, applied only in train(). The backbone
        # output is constant across epochs, so a head with enough capacity
        # memorises the 326 training bags and the validation curve diverges over
        # a long schedule. Injecting Gaussian noise into the per-slice features
        # (feature_noise) and randomly dropping whole slices before pooling
        # (slice_dropout) makes each bag look slightly different every epoch --
        # the standard fix for overfitting a frozen representation -- so the
        # curves plateau instead of overfitting.
        self.feature_noise = feature_noise
        self.slice_dropout = slice_dropout
        self.pool = GatedAttentionMIL(input_dim, attn_hidden, dropout)

        widths = [self.pool.output_dim, *hidden_dims]
        layers: list[nn.Module] = []
        for in_dim, out_dim in zip(widths[:-1], widths[1:]):
            layers += [
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
        layers += [nn.LayerNorm(widths[-1]), nn.Linear(widths[-1], 1)]
        self.classifier = nn.Sequential(*layers)

    def _regularise(self, features: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return features
        if self.feature_noise > 0:
            features = features + self.feature_noise * torch.randn_like(features)
        if self.slice_dropout > 0:
            # Drop whole slices (bag instances); renormalisation keeps the
            # feature scale so the pooling statistics are unchanged in expectation.
            keep = (torch.rand(features.shape[:2], device=features.device)
                    >= self.slice_dropout).float().unsqueeze(-1)
            features = features * keep / (1 - self.slice_dropout)
        return features

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, weights = self.pool(self._regularise(features))
        return self.classifier(pooled), weights


# --------------------------------------------------------------------------
# Weight EMA.
# --------------------------------------------------------------------------
class WeightEMA:
    """Exponential moving average of model parameters, used for eval/checkpoint."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for s, m in zip(self.shadow.state_dict().values(), model.state_dict().values()):
            if s.dtype.is_floating_point:
                s.mul_(self.decay).add_(m.detach(), alpha=1 - self.decay)
            else:
                s.copy_(m)

    @property
    def module(self) -> nn.Module:
        return self.shadow


# --------------------------------------------------------------------------
# Data.
# --------------------------------------------------------------------------
def build_loaders(backbone: str, batch_size: int, seed: int):
    datasets = {
        split: FeatureDataset(split=split, variant=VARIANT, backbone=backbone,
                              use_clinical=False)
        for split in ("train", "val", "test")
    }
    generator = seeded_generator(seed)
    # Guard drop_last: it must never empty a small split.
    drop_last = len(datasets["train"]) % batch_size != 0 and len(datasets["train"]) > batch_size
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=batch_size, shuffle=True,
                            drop_last=drop_last, num_workers=0,
                            generator=generator, worker_init_fn=seed_worker),
        "val": DataLoader(datasets["val"], batch_size=256, shuffle=False),
        "test": DataLoader(datasets["test"], batch_size=256, shuffle=False),
    }
    return datasets, loaders


@torch.no_grad()
def infer(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    logits, labels, ids = [], [], []
    for batch in loader:
        out, _ = model(batch["features"].to(device))
        logits.append(out.squeeze(-1).cpu())
        labels.append(batch["label"][:, 1].cpu())
        ids.extend(batch["patient_id"])
    logits = torch.cat(logits)
    return torch.cat(labels).numpy(), torch.sigmoid(logits).numpy(), ids, logits


def point_metrics(labels, probs, threshold):
    m = evaluation.compute_metrics(labels, probs, threshold)
    return {k: m[k] for k in ("roc_auc", "accuracy", "precision", "recall", "f1")}


# --------------------------------------------------------------------------
# Training.
# --------------------------------------------------------------------------
def train_one(cfg: dict, backbone: str, seed: int, device: torch.device,
              output_dir: Path, use_wandb: bool = True, log_inputs: bool = False) -> dict:
    set_seed(seed)
    datasets, loaders = build_loaders(backbone, cfg["batch_size"], seed)
    feat_dim = datasets["train"].feature_dim
    n_train = len(datasets["train"])

    model = MaskohHead(feat_dim, hidden_dims=tuple(cfg["hidden_dims"]),
                       attn_hidden=cfg["attn_hidden"], dropout=cfg["dropout"],
                       feature_noise=cfg.get("feature_noise", 0.0),
                       slice_dropout=cfg.get("slice_dropout", 0.0)).to(device)
    ema = WeightEMA(model, decay=cfg["ema_decay"])

    pos_weight = torch.tensor([datasets["train"].pos_weight()], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])

    steps_per_epoch = max(len(loaders["train"]), 1)
    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = cfg["warmup_epochs"] * steps_per_epoch

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return cfg["lr_min_ratio"] + (1 - cfg["lr_min_ratio"]) * 0.5 * (1 + np.cos(np.pi * progress))

    arm = f"{VARIANT}__{backbone}__imgonly__seed{seed}"
    if cfg.get("tag"):
        arm += f"__{cfg['tag']}"
    run = wandb_logging.start_run(
        name=arm,
        config={**cfg, "variant": VARIANT, "backbone": backbone, "seed": seed,
                "clinical_features": False, "feature_dim": feat_dim, "n_train": n_train,
                "architecture": "gated_mil+layernorm_mlp", "pooling_type": "gated_mil"},
        tags=["maskoh", backbone, "image-only", "gated_mil", cfg.get("tag", "")],
        enabled=use_wandb,
    )
    if log_inputs and run is not None:
        log_input_channels(run, datasets["train"], backbone)

    mixup_alpha = cfg.get("mixup_alpha", 0.0)
    smoothing = cfg.get("label_smoothing", 0.0)
    auc_weight = cfg.get("auc_loss_weight", 0.0)
    auc_margin = cfg.get("auc_loss_margin", 1.0)
    select_metric = cfg.get("select_metric", "val_auc")
    # Per-epoch validation eval (sklearn AUC/metrics) is the pipeline's CPU
    # bottleneck; evaluating every k-th epoch keeps the smooth curves for final
    # runs (k=1) while making the hyperparameter search cheap (k=5). The final
    # epoch always evaluates so selection sees the fully-decayed model.
    eval_every = max(int(cfg.get("eval_every", 1)), 1)
    best = {"score": -np.inf, "val_auc": -np.inf, "epoch": -1, "state": None}
    history, step = [], 0
    started = time.time()

    for epoch in range(cfg["epochs"]):
        model.train()
        epoch_loss = 0.0
        for batch in loaders["train"]:
            for g in optimizer.param_groups:
                g["lr"] = cfg["lr"] * lr_at(step)

            feats = batch["features"].to(device)
            hard_labels = batch["label"][:, 1].to(device).unsqueeze(1)
            labels = hard_labels
            if smoothing > 0:
                labels = labels * (1 - smoothing) + 0.5 * smoothing

            # Mixup smooths the decision boundary (regularises, prevents the head
            # memorising the 326 bags so the curves converge); the ranking term
            # sharpens the ROC (helps precision at the recall floor). They can be
            # combined: mixup mixes the batch and defeats a clean positive/
            # negative pairing, so the BCE runs on the mixed batch while the
            # ranking term is computed on a second, unmixed forward pass.
            clean_feats = feats
            mixed = mixup_alpha > 0 and feats.size(0) > 1
            if mixed:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(feats.size(0), device=device)
                feats = lam * feats + (1 - lam) * feats[perm]
                labels = lam * labels + (1 - lam) * labels[perm]

            logits, _ = model(feats)
            loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
            if auc_weight > 0:
                clean_logits = model(clean_feats)[0] if mixed else logits
                loss = loss + auc_weight * pairwise_ranking_loss(clean_logits, hard_labels, auc_margin)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            ema.update(model)
            epoch_loss += loss.item()
            step += 1

        train_loss = epoch_loss / steps_per_epoch
        if epoch % eval_every != 0 and epoch != cfg["epochs"] - 1:
            continue

        # Evaluate the EMA weights -- that is what we select and ship.
        tr_labels, tr_probs, _, _ = infer(ema.module, loaders["train"], device)
        va_labels, va_probs, _, va_logits = infer(ema.module, loaders["val"], device)
        val_auc = evaluation.compute_metrics(va_labels, va_probs)["roc_auc"]
        val_loss = F.binary_cross_entropy_with_logits(
            va_logits, torch.tensor(va_labels).float(), pos_weight=pos_weight.cpu()).item()
        train_auc = evaluation.compute_metrics(tr_labels, tr_probs)["roc_auc"]
        thr = evaluation.youden_threshold(va_labels, va_probs)
        vpm = point_metrics(va_labels, va_probs, thr)
        # Recall-floor operating point on validation: the metrics the shipped
        # configuration is actually judged on, and the basis for target-aware
        # model selection.
        rf_thr = evaluation.recall_threshold(va_labels, va_probs, cfg["recall_floor"])
        rf_pm = point_metrics(va_labels, va_probs, rf_thr)
        val_target = evaluation.target_score(rf_pm)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "train_auc": float(train_auc), "val_auc": float(val_auc),
                        "val_n_met": val_target["n_met"], "val_gap": val_target["total_gap"], **vpm})
        if run is not None:
            run.log({"epoch": epoch, "train/loss": train_loss, "val/loss": val_loss,
                     "train/auc": float(train_auc), "val/auc": float(val_auc),
                     "val/accuracy": vpm["accuracy"], "val/precision": vpm["precision"],
                     "val/recall": vpm["recall"], "val/f1": vpm["f1"],
                     "val/rf_recall": rf_pm["recall"], "val/rf_precision": rf_pm["precision"],
                     "val/rf_f1": rf_pm["f1"], "val/n_targets_met": val_target["n_met"],
                     "val/composite_gap": val_target["total_gap"],
                     "train/lr": optimizer.param_groups[0]["lr"]})

        # Selection score. Default keeps the published behaviour (peak val AUC);
        # "val_loss" ships the pre-divergence epoch; "val_target" selects the
        # epoch closest to clearing all five study targets simultaneously
        # (n_met dominates, composite gap breaks ties, AUC breaks those).
        if select_metric == "val_loss":
            sel_score = -val_loss
        elif select_metric == "val_target":
            sel_score = 10.0 * val_target["n_met"] - val_target["total_gap"] + float(val_auc)
        else:
            sel_score = float(val_auc)

        if sel_score > best["score"]:
            best = {"score": sel_score, "val_auc": float(val_auc), "epoch": epoch,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in ema.module.state_dict().items()}}

        if epoch % 25 == 0 or epoch == cfg["epochs"] - 1:
            print(f"    epoch {epoch:3d}  loss {train_loss:.4f}  val_loss {val_loss:.4f} "
                  f" train_auc {train_auc:.4f}  val_auc {val_auc:.4f}")

    # Restore best EMA weights, pick BOTH operating points on validation, test
    # once. Two thresholds, chosen on validation only, are reported for every
    # run: Youden (balanced) and the recall floor (highest threshold whose
    # validation recall >= recall_floor -- best precision that still meets the
    # sensitivity the clinical target demands). The test set is touched once.
    ema.module.load_state_dict(best["state"])
    va_labels, va_probs, va_ids, _ = infer(ema.module, loaders["val"], device)
    te_labels, te_probs, te_ids, _ = infer(ema.module, loaders["test"], device)

    thresholds = {
        "youden": evaluation.youden_threshold(va_labels, va_probs),
        "recall_floor": evaluation.recall_threshold(va_labels, va_probs, cfg["recall_floor"]),
    }
    n_boot = cfg.get("bootstrap_iterations", 2000)
    op_results = {
        name: evaluation.bootstrap_metrics(te_labels, te_probs, threshold=thr,
                                           n_iterations=n_boot, seed=seed)
        for name, thr in thresholds.items()
    }
    primary = cfg.get("op_point", "youden")
    threshold = thresholds[primary]
    bootstrap = op_results[primary]

    val_target = evaluation.target_score(
        evaluation.compute_metrics(va_labels, va_probs, threshold))
    wandb_logging.log_val_target_score(run, val_target)
    wandb_logging.log_test_results(run, te_labels, te_probs, threshold, bootstrap,
                                   best_epoch=best["epoch"], best_val_auc=best["val_auc"])
    # Log the recall-floor operating point alongside the primary one.
    if run is not None:
        rf = op_results["recall_floor"]
        run.summary.update({f"test/rf_{k}": rf[k]["estimate"]
                            for k in ("recall", "precision", "f1", "accuracy")})
        run.summary["test/rf_threshold"] = thresholds["recall_floor"]
    wandb_logging.finish(run)

    output_dir.mkdir(parents=True, exist_ok=True)
    # Save test AND validation probabilities so seeds can be ensembled after the
    # fact (the ensemble picks its own threshold on the pooled validation probs).
    np.savez(output_dir / f"predictions_{arm}.npz", patient_ids=np.array(te_ids),
             y_true=te_labels, y_score=te_probs, threshold=threshold,
             val_patient_ids=np.array(va_ids), val_y_true=va_labels, val_y_score=va_probs)
    torch.save({"model_state_dict": best["state"], "config": cfg, "backbone": backbone,
                "seed": seed, "threshold": threshold, "thresholds": thresholds},
               output_dir / f"checkpoint_{arm}.pt")

    op_metrics = {
        name: {k: res[k]["estimate"] for k in ("roc_auc", "accuracy", "precision", "recall", "f1")}
        for name, res in op_results.items()
    }
    result = {"arm": arm, "backbone": backbone, "seed": seed, "threshold": float(threshold),
              "op_point": primary, "thresholds": {k: float(v) for k, v in thresholds.items()},
              "best_epoch": best["epoch"], "best_val_auc": best["val_auc"],
              "select_metric": select_metric, "val_target_score": val_target,
              "metrics": bootstrap, "op_metrics": op_metrics, "history": history,
              "train_seconds": round(time.time() - started, 1)}
    with open(output_dir / f"results_{arm}.json", "w") as h:
        json.dump(result, h, indent=1, default=float)
    return result


# --------------------------------------------------------------------------
# Input-channel visualisation.
# --------------------------------------------------------------------------
def _norm01(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo + 1e-6)


def log_input_channels(run, dataset: FeatureDataset, backbone: str, n_patients: int = 6) -> None:
    """
    Log, for a handful of patients, the three maskoh channels and an RGB
    composite at the most-diseased axial slice, so the actual model input is
    inspectable in W&B rather than only its features.

    Channels: 0 pelvic/ovarian one-hot, 1 omental one-hot, 2 masked CT.
    Composite: R = pelvic, G = omental, B = CT.
    """
    try:
        import wandb
    except ImportError:
        return

    labels = dataset.labels
    pos = [i for i in range(len(dataset)) if labels[i] == 1]
    neg = [i for i in range(len(dataset)) if labels[i] == 0]
    rng = np.random.default_rng(0)
    picks = list(rng.choice(pos, min(len(pos), n_patients // 2), replace=False)) + \
            list(rng.choice(neg, min(len(neg), n_patients // 2), replace=False))

    panels = []
    for idx in picks:
        rec = dataset.records[idx]
        vp = paths.cache_dir(rec["patient_id"]) / f"{VARIANT}.pth"
        if not vp.is_file():
            continue
        vol = torch.load(vp, map_location="cpu", mmap=True).float().numpy()  # [3, H, W, S]
        lesion = vol[0] + vol[1]                       # [H, W, S]
        z = int(lesion.sum(axis=(0, 1)).argmax())      # most-diseased slice
        pelvic, omental, ct = vol[0, :, :, z], vol[1, :, :, z], vol[2, :, :, z]
        rgb = np.stack([_norm01(pelvic), _norm01(omental), _norm01(ct)], axis=-1)
        tag = "resectable" if labels[idx] == 1 else "non-resectable"
        cap = f"{rec['patient_id']} ({tag}) z={z}"
        panels += [
            wandb.Image(_norm01(pelvic), caption=f"{cap} | ch0 pelvic"),
            wandb.Image(_norm01(omental), caption=f"{cap} | ch1 omental"),
            wandb.Image(_norm01(ct), caption=f"{cap} | ch2 masked CT"),
            wandb.Image(rgb, caption=f"{cap} | RGB(R=pelvic,G=omental,B=CT)"),
        ]
    if panels:
        run.log({"inputs/maskoh_channels": panels})


# --------------------------------------------------------------------------
# CLI.
# --------------------------------------------------------------------------
def default_cfg() -> dict:
    return {
        "batch_size": 64,
        "epochs": 300,
        "warmup_epochs": 15,
        "lr": 3e-4,
        "lr_min_ratio": 1e-3,
        "weight_decay": 1e-4,
        "dropout": 0.2,
        "attn_hidden": 128,
        "hidden_dims": [256, 64],
        "ema_decay": 0.995,
        "grad_clip": 1.0,
        "label_smoothing": 0.05,
        "mixup_alpha": 0.0,
        # Frozen-feature regularisation for long schedules (see MaskohHead).
        "feature_noise": 0.0,
        "slice_dropout": 0.0,
        # Soft-AUC ranking term (0 = off) that sharpens the ROC so the recall
        # floor also clears precision; see losses.pairwise_ranking_loss.
        "auc_loss_weight": 0.0,
        "auc_loss_margin": 1.0,
        # Operating points. recall_floor = clinical sensitivity target; the
        # threshold is the highest one whose *validation* recall clears it.
        "recall_floor": 0.85,
        "op_point": "youden",          # which threshold the checkpoint ships
        "select_metric": "val_auc",    # val_auc | val_loss | val_target
        "eval_every": 1,               # per-epoch eval cadence (1 = smooth curves)
        "bootstrap_iterations": 2000,
        "tag": "",
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", default="dinov3-base", choices=list(paths.BACKBONES))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="Train several seeds and report mean +/- std (>=3 advised).")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--label-smoothing", type=float, default=None)
    p.add_argument("--mixup-alpha", type=float, default=None)
    p.add_argument("--feature-noise", type=float, default=None,
                   help="Std of Gaussian noise added to per-slice features in train().")
    p.add_argument("--slice-dropout", type=float, default=None,
                   help="Probability of dropping whole slices before pooling in train().")
    p.add_argument("--ema-decay", type=float, default=None)
    p.add_argument("--warmup-epochs", type=int, default=None)
    p.add_argument("--auc-loss-weight", type=float, default=None,
                   help="Weight of the pairwise soft-AUC ranking term (0=off).")
    p.add_argument("--auc-loss-margin", type=float, default=None)
    p.add_argument("--recall-floor", type=float, default=None,
                   help="Sensitivity floor for the recall-floor operating point.")
    p.add_argument("--op-point", choices=("youden", "recall_floor"), default=None,
                   help="Which validation-chosen threshold the checkpoint ships.")
    p.add_argument("--select-metric", choices=("val_auc", "val_loss", "val_target"),
                   default=None, help="Epoch-selection criterion on validation.")
    p.add_argument("--eval-every", type=int, default=None,
                   help="Evaluate/select every k-th epoch (1=smooth curves, 5=fast search).")
    p.add_argument("--tag", default="")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-wandb", dest="wandb", action="store_false", default=True)
    p.add_argument("--no-input-viz", dest="input_viz", action="store_false", default=True)
    args = p.parse_args()

    cfg = default_cfg()
    for key in ("epochs", "batch_size", "lr", "dropout", "weight_decay",
                "label_smoothing", "mixup_alpha", "ema_decay", "warmup_epochs",
                "auc_loss_weight", "auc_loss_margin", "recall_floor",
                "op_point", "select_metric", "eval_every",
                "feature_noise", "slice_dropout"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val
    cfg["tag"] = args.tag

    device = torch.device(args.device)
    output_dir = Path(args.output_dir) if args.output_dir else paths.RESULTS_ROOT / "maskoh"
    seeds = args.seeds if args.seeds is not None else [args.seed]

    results = []
    for i, seed in enumerate(seeds):
        print(f"\n=== {VARIANT} / {args.backbone} / seed {seed} "
              f"(batch {cfg['batch_size']}, {cfg['epochs']} epochs) ===")
        res = train_one(cfg, args.backbone, seed, device, output_dir,
                        use_wandb=args.wandb, log_inputs=(args.input_viz and i == 0))
        results.append(res)
        print(f"  best val AUC {res['best_val_auc']:.4f} @ epoch {res['best_epoch']} "
              f"({res['train_seconds']}s)")
        print("  test:", evaluation.summarize(res["metrics"]))

    if len(results) > 1:
        print(f"\n=== {args.backbone}: {len(results)} seeds ===")
        for op in ("youden", "recall_floor"):
            print(f"  -- {op} operating point --")
            for metric in ("roc_auc", "recall", "precision", "f1", "accuracy"):
                vals = [r["op_metrics"][op][metric] for r in results]
                print(f"    {metric:12s} {np.mean(vals):.4f} +/- {np.std(vals):.4f}  "
                      f"(seeds: {', '.join(f'{v:.3f}' for v in vals)})")


if __name__ == "__main__":
    main()
