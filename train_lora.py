"""
End-to-end LoRA fine-tuning of the image backbone for the maskoh resectability
task -- the "better features" lever deferred from the frozen-feature work.

The frozen-feature pipeline tops out because the backbone never adapts to CT /
one-hot-lesion input it was never trained on; its per-slice CLS embedding is
fixed. Here the backbone is fine-tuned with LoRA adapters (top layers only, see
``lora.py``) *through* the gated-MIL pooling and the concat+aux fusion head, so
the representation itself can move toward the handful of hard positives that cap
recall. Everything else -- the converging recipe (mixup + frozen-feature reg +
EMA + warmup->cosine), the clinical set, the aux per-modality loss, the
validation-only operating points -- is carried over from ``train_fusion.py``.

Because a full volume is 288 axial slices and backbone gradients cost ~130
slices/s, training on all slices is intractable. Each patient's slices carry a
known lesion mass (the maskoh one-hot channels), so training samples ``k_train``
slices per patient weighted toward diseased slices (with a uniform floor for
anatomical context) and evaluation uses the top ``m_eval`` by lesion mass. The
gated-MIL pooling is permutation- and count-invariant, so a variable slice
budget is fine.

This ``split`` mode trains on the train split and reports val + test -- the cheap
derisk: does LoRA beat the frozen features on validation at all? The honest
train+val CV version is a separate, much longer run, gated on this.

Usage:
    python train_lora.py --backbone dinov3-base --epochs 40 --k-train 32 \
        --top-layers 6 --lora-r 8 --seed 0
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
from torch.utils.data import DataLoader, Dataset

import evaluation
import paths
from clinical_fusion import FusionClinicalNormalizer, FusionHead
from losses import make_loss
from lora import inject_lora, lora_parameters
from model import backbone_spec, load_backbone, VolumeProcessor
from seeding import seed_worker, seeded_generator, set_seed

VARIANT = "maskoh"
MASS_CACHE = paths.RESULTS_ROOT / "maskoh" / "lesion_mass_cache.npz"


# --------------------------------------------------------------------------
# Per-slice lesion mass (cached): drives the slice sampling.
# --------------------------------------------------------------------------
def load_lesion_mass(records: list[dict]) -> dict[str, np.ndarray]:
    cache = {}
    if MASS_CACHE.is_file():
        z = np.load(MASS_CACHE, allow_pickle=True)
        cache = {str(k): z[k] for k in z.files}
    out, dirty = {}, False
    for r in records:
        pid = r["patient_id"]
        if pid not in cache:
            v = torch.load(paths.cache_dir(pid) / f"{VARIANT}.pth", map_location="cpu", mmap=True)
            cache[pid] = (v[0].float() + v[1].float()).sum(dim=(0, 1)).numpy().astype(np.float32)
            dirty = True
        out[pid] = cache[pid]
    if dirty:
        MASS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(MASS_CACHE, **cache)
    return out


class VolumeDataset(Dataset):
    """maskoh volumes with lesion-weighted slice sampling + the clinical vector."""

    def __init__(self, records: list[dict], normalizer: FusionClinicalNormalizer,
                 train: bool, k_train: int, m_eval: int, mass: dict[str, np.ndarray]):
        self.records = records
        self.train = train
        self.k_train = k_train
        self.m_eval = m_eval
        self.mass = mass
        self.clinical = normalizer.transform(records).astype(np.float32)
        self.labels = np.asarray([min(int(r["label"]), 1) for r in records], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.records)

    def pos_weight(self) -> float:
        n1 = int(self.labels.sum())
        return (len(self.labels) - n1) / max(n1, 1)

    def _select(self, pid: str, rng: np.random.Generator | None) -> np.ndarray:
        mass = self.mass[pid]
        s = len(mass)
        if self.train:
            k = min(self.k_train, s)
            # Sample without replacement, weighted toward diseased slices with a
            # uniform floor so some non-lesion context is always seen.
            w = mass + 0.05 * mass.max() + 1e-6
            w = w / w.sum()
            sel = rng.choice(s, size=k, replace=False, p=w)
        else:
            m = min(self.m_eval, s)
            sel = np.argsort(-mass, kind="stable")[:m]
        return np.sort(sel)

    def __getitem__(self, idx: int) -> dict:
        pid = self.records[idx]["patient_id"]
        rng = np.random.default_rng(abs(hash((pid, int(torch.randint(0, 2**31, (1,)).item())))) % 2**32) \
            if self.train else None
        sel = self._select(pid, rng)
        v = torch.load(paths.cache_dir(pid) / f"{VARIANT}.pth", map_location="cpu", mmap=True)
        slices = v[:, :, :, sel].float().permute(3, 0, 1, 2).contiguous()  # [K, 3, H, W]
        return {"slices": slices, "clinical": torch.from_numpy(self.clinical[idx]),
                "label": torch.tensor(float(self.labels[idx])), "patient_id": pid}


# --------------------------------------------------------------------------
# End-to-end model: LoRA backbone -> gated-MIL + concat/aux fusion head.
# --------------------------------------------------------------------------
class LoRAModel(nn.Module):
    def __init__(self, backbone_name: str, clinical_dim: int, cfg: dict):
        super().__init__()
        self.backbone = load_backbone(backbone_name, "cpu")
        self.n_adapters = inject_lora(self.backbone, r=cfg["lora_r"], alpha=cfg["lora_alpha"],
                                      dropout=cfg["lora_dropout"], top_layers=cfg["top_layers"])
        self.processor = VolumeProcessor(backbone_name)
        d = backbone_spec(backbone_name)["hidden_size"]
        self.head = FusionHead(
            d, clinical_dim, fusion=cfg["fusion"], hidden_dims=tuple(cfg["hidden_dims"]),
            attn_hidden=cfg["attn_hidden"], dropout=cfg["dropout"],
            clinical_hidden=cfg["clinical_hidden"], clinical_embed=cfg["clinical_embed"],
            feature_noise=cfg["feature_noise"], slice_dropout=cfg["slice_dropout"],
            clinical_dropout=cfg["clinical_dropout"], aux_head=cfg["aux_weight"] > 0,
        )
        self.chunk = cfg["slice_chunk"]

    def encode(self, slices: torch.Tensor) -> torch.Tensor:
        """[B, K, 3, H, W] -> [B, K, D], gradients flowing through the adapters."""
        b, k = slices.shape[:2]
        flat = self.processor(slices.reshape(b * k, *slices.shape[2:]), k)
        outs = []
        for i in range(0, flat.shape[0], self.chunk):
            outs.append(self.backbone(flat[i:i + self.chunk]).last_hidden_state[:, 0, :])
        return torch.cat(outs, dim=0).reshape(b, k, -1)

    def forward(self, slices, clinical, feats=None):
        feats = self.encode(slices) if feats is None else feats
        return self.head(feats, clinical)


# --------------------------------------------------------------------------
# EMA over trainable params only (the frozen backbone is shared, not copied).
# --------------------------------------------------------------------------
class TrainableEMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: nn.Module):
        params = dict(model.named_parameters())
        for n in self.names:
            self.shadow[n].mul_(self.decay).add_(params[n].detach(), alpha=1 - self.decay)

    def copy_to(self, model: nn.Module):
        params = dict(model.named_parameters())
        self._backup = {n: params[n].detach().clone() for n in self.names}
        for n in self.names:
            params[n].data.copy_(self.shadow[n])

    def restore(self, model: nn.Module):
        params = dict(model.named_parameters())
        for n in self.names:
            params[n].data.copy_(self._backup[n])


def collate(batch):
    return {
        "slices": torch.stack([b["slices"] for b in batch]),
        "clinical": torch.stack([b["clinical"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]).unsqueeze(1),
        "patient_id": [b["patient_id"] for b in batch],
    }


@torch.no_grad()
def infer(model: nn.Module, loader: DataLoader, device, amp_dtype):
    model.eval()
    probs, labels, ids = [], [], []
    for batch in loader:
        with torch.autocast("cuda", dtype=amp_dtype):
            logit, _, _ = model(batch["slices"].to(device), batch["clinical"].to(device))
        probs.append(torch.sigmoid(logit.squeeze(-1).float()).cpu())
        labels.append(batch["label"].squeeze(-1))
        ids.extend(batch["patient_id"])
    return torch.cat(labels).numpy(), torch.cat(probs).numpy(), ids


def default_cfg() -> dict:
    return {
        "fusion": "concat", "aux_weight": 0.3, "epochs": 40, "warmup_epochs": 4,
        "batch_size": 4, "k_train": 32, "m_eval": 96, "slice_chunk": 64,
        "lr_head": 3e-4, "lr_lora": 2e-4, "lr_min_ratio": 1e-2, "weight_decay": 1e-3,
        "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "top_layers": 6,
        "dropout": 0.4, "attn_hidden": 128, "hidden_dims": [256, 64],
        "clinical_hidden": 32, "clinical_embed": 16, "clinical_dropout": 0.1,
        "ema_decay": 0.997, "grad_clip": 1.0, "label_smoothing": 0.15,
        "mixup_alpha": 0.3, "feature_noise": 0.3, "slice_dropout": 0.1,
        "loss": "bce", "pos_weight_scale": 1.0,
        "recall_floor": 0.80, "select_metric": "val_target",
    }


def train_split(cfg, backbone, seed, device, amp_dtype, tag):
    set_seed(seed)
    def recs(s):
        with open(paths.MANIFEST_DIR / f"{s}.json") as h:
            return [p for p in json.load(h)["patients"] if p["year"] != 2015]
    train_r, val_r, test_r = recs("train"), recs("val"), recs("test")
    mass = load_lesion_mass(train_r + val_r + test_r)
    normalizer = FusionClinicalNormalizer.fit(train_r)

    train_ds = VolumeDataset(train_r, normalizer, True, cfg["k_train"], cfg["m_eval"], mass)
    val_ds = VolumeDataset(val_r, normalizer, False, cfg["k_train"], cfg["m_eval"], mass)
    test_ds = VolumeDataset(test_r, normalizer, False, cfg["k_train"], cfg["m_eval"], mass)
    gen = seeded_generator(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              collate_fn=collate, num_workers=4, generator=gen,
                              worker_init_fn=seed_worker, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=6, shuffle=False, collate_fn=collate, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=6, shuffle=False, collate_fn=collate, num_workers=4)

    model = LoRAModel(backbone, train_ds.clinical.shape[1], cfg).to(device)
    print(f"  injected {model.n_adapters} LoRA adapters; "
          f"trainable params {sum(p.numel() for p in lora_parameters(model))/1e6:.3f}M")
    ema = TrainableEMA(model, cfg["ema_decay"])

    pos_weight = torch.tensor([train_ds.pos_weight()], device=device)
    criterion = make_loss(cfg, pos_weight)
    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and "head" not in n]
    head_p = [p for n, p in model.named_parameters() if p.requires_grad and "head" in n]
    optimizer = torch.optim.AdamW(
        [{"params": lora_p, "lr": cfg["lr_lora"]}, {"params": head_p, "lr": cfg["lr_head"]}],
        weight_decay=cfg["weight_decay"])
    steps_per_epoch = max(len(train_loader), 1)
    total_steps = cfg["epochs"] * steps_per_epoch
    warmup = cfg["warmup_epochs"] * steps_per_epoch

    def lr_scale(step):
        if step < warmup:
            return step / max(warmup, 1)
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return cfg["lr_min_ratio"] + (1 - cfg["lr_min_ratio"]) * 0.5 * (1 + np.cos(np.pi * prog))

    mixup_alpha, smoothing, aux_weight = cfg["mixup_alpha"], cfg["label_smoothing"], cfg["aux_weight"]
    base_lr = {"lora": cfg["lr_lora"], "head": cfg["lr_head"]}
    best = {"score": -np.inf, "epoch": -1, "shadow": None}
    history, step, started = [], 0, time.time()

    for epoch in range(cfg["epochs"]):
        model.train()
        ep_loss = 0.0
        for batch in train_loader:
            scale = lr_scale(step)
            optimizer.param_groups[0]["lr"] = base_lr["lora"] * scale
            optimizer.param_groups[1]["lr"] = base_lr["head"] * scale
            slices = batch["slices"].to(device)
            clin = batch["clinical"].to(device)
            labels = batch["label"].to(device)
            if smoothing > 0:
                labels = labels * (1 - smoothing) + 0.5 * smoothing
            with torch.autocast("cuda", dtype=amp_dtype):
                feats = model.encode(slices)                    # [B, K, D]
                if mixup_alpha > 0 and feats.size(0) > 1:
                    lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                    perm = torch.randperm(feats.size(0), device=device)
                    feats = lam * feats + (1 - lam) * feats[perm]
                    clin_m = lam * clin + (1 - lam) * clin[perm]
                    labels_m = lam * labels + (1 - lam) * labels[perm]
                else:
                    clin_m, labels_m = clin, labels
                logit, _, aux = model.head(feats, clin_m)
                loss = criterion(logit, labels_m)
                if aux_weight > 0 and aux is not None:
                    for a in aux:
                        loss = loss + aux_weight * criterion(a, labels_m)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(lora_parameters(model), cfg["grad_clip"])
            optimizer.step()
            ema.update(model)
            ep_loss += loss.item()
            step += 1

        # Evaluate EMA weights on validation.
        ema.copy_to(model)
        va_y, va_p, _ = infer(model, val_loader, device, amp_dtype)
        val_auc = evaluation.compute_metrics(va_y, va_p)["roc_auc"]
        val_loss = F.binary_cross_entropy_with_logits(
            torch.logit(torch.tensor(va_p).clamp(1e-6, 1 - 1e-6)),
            torch.tensor(va_y).float(), pos_weight=pos_weight.cpu()).item()
        rf_thr = evaluation.recall_threshold(va_y, va_p, cfg["recall_floor"])
        rf = evaluation.compute_metrics(va_y, va_p, rf_thr)
        vt = evaluation.target_score(rf, evaluation.MASKOH_TARGETS)
        tgt_thr = evaluation.target_threshold(va_y, va_p, evaluation.MASKOH_TARGETS)
        vt_pt = evaluation.target_score(
            evaluation.compute_metrics(va_y, va_p, tgt_thr), evaluation.MASKOH_TARGETS)
        history.append({"epoch": epoch, "train_loss": ep_loss / steps_per_epoch,
                        "val_loss": val_loss, "val_auc": float(val_auc),
                        "val_n_met": vt_pt["n_met"]})

        if cfg["select_metric"] == "val_target":
            sel = 10.0 * vt_pt["n_met"] - vt_pt["total_gap"] + float(val_auc)
        elif cfg["select_metric"] == "val_loss":
            sel = -val_loss
        else:
            sel = float(val_auc)
        if sel > best["score"]:
            best = {"score": sel, "epoch": epoch,
                    "shadow": {n: t.detach().clone() for n, t in ema.shadow.items()}}
        ema.restore(model)
        print(f"    epoch {epoch:2d}  train {ep_loss/steps_per_epoch:.4f}  val_loss {val_loss:.4f}  "
              f"val_auc {val_auc:.4f}  val_met(target) {vt_pt['n_met']}/5", flush=True)

    # Ship the best EMA; pick thresholds on val, score test once.
    for n, t in best["shadow"].items():
        dict(model.named_parameters())[n].data.copy_(t)
    va_y, va_p, va_ids = infer(model, val_loader, device, amp_dtype)
    te_y, te_p, te_ids = infer(model, test_loader, device, amp_dtype)
    targets = evaluation.MASKOH_TARGETS
    thresholds = {
        "target": evaluation.target_threshold(va_y, va_p, targets),
        "recall_floor": evaluation.recall_threshold(va_y, va_p, cfg["recall_floor"]),
        "youden": evaluation.youden_threshold(va_y, va_p),
    }
    out_dir = paths.RESULTS_ROOT / "maskoh"
    out_dir.mkdir(parents=True, exist_ok=True)
    arm = f"lora__{backbone}__seed{seed}__{tag}"
    np.savez(out_dir / f"predictions_{arm}.npz", patient_ids=np.array(te_ids),
             y_true=te_y, y_score=te_p, val_patient_ids=np.array(va_ids),
             val_y_true=va_y, val_y_score=va_p)

    report = {"arm": arm, "backbone": backbone, "seed": seed, "best_epoch": best["epoch"],
              "val_auc": float(evaluation.compute_metrics(va_y, va_p)["roc_auc"]),
              "test_auc": float(evaluation.compute_metrics(te_y, te_p)["roc_auc"]),
              "thresholds": {}, "operating_points": {}, "history": history,
              "train_seconds": round(time.time() - started, 1), "config": cfg}
    for name, thr in thresholds.items():
        boot = evaluation.bootstrap_metrics(te_y, te_p, threshold=thr, seed=seed)
        report["thresholds"][name] = float(thr)
        report["operating_points"][name] = {
            "threshold": float(thr),
            "val": {k: evaluation.compute_metrics(va_y, va_p, thr)[k]
                    for k in ("recall", "precision", "f1", "accuracy")},
            "test": {k: boot[k]["estimate"] for k in ("roc_auc", "accuracy", "precision", "recall", "f1")},
            "test_ci": {k: [boot[k]["ci_low"], boot[k]["ci_high"]]
                        for k in ("roc_auc", "recall", "precision", "f1", "accuracy")},
            "targets_met": evaluation.target_score(
                evaluation.compute_metrics(te_y, te_p, thr), targets)["n_met"],
        }
    oracle_thr = evaluation.target_threshold(te_y, te_p, targets)
    om = evaluation.compute_metrics(te_y, te_p, oracle_thr)
    report["oracle_test"] = {"threshold": float(oracle_thr),
                             "targets_met": evaluation.target_score(om, targets)["n_met"],
                             "metrics": {k: om[k] for k in ("roc_auc", "accuracy", "precision", "recall", "f1")}}
    with open(out_dir / f"results_{arm}.json", "w") as h:
        json.dump(report, h, indent=1, default=float)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", default="dinov3-base", choices=list(paths.BACKBONES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--k-train", type=int, default=None)
    p.add_argument("--m-eval", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--top-layers", type=int, default=None)
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--lr-lora", type=float, default=None)
    p.add_argument("--lr-head", type=float, default=None)
    p.add_argument("--tag", default="lora_derisk")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    cfg = default_cfg()
    for k in ("epochs", "k_train", "m_eval", "batch_size", "top_layers", "lora_r",
              "lr_lora", "lr_head"):
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v

    device = torch.device(args.device)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"=== LoRA {args.backbone} seed {args.seed}  "
          f"(epochs {cfg['epochs']}, k_train {cfg['k_train']}, top_layers {cfg['top_layers']}, "
          f"amp {amp_dtype}) ===")
    rep = train_split(cfg, args.backbone, args.seed, device, amp_dtype, args.tag)

    print(f"\n=== {rep['arm']} ===  val AUC {rep['val_auc']:.4f}  test AUC {rep['test_auc']:.4f} "
          f"(best epoch {rep['best_epoch']}, {rep['train_seconds']}s)")
    for name, op in rep["operating_points"].items():
        t = op["test"]
        print(f"  [{name:12s}] thr {op['threshold']:.3f}  AUC {t['roc_auc']:.3f} acc {t['accuracy']:.3f} "
              f"prec {t['precision']:.3f} rec {t['recall']:.3f} f1 {t['f1']:.3f}  "
              f"({op['targets_met']}/5)")
    o = rep["oracle_test"]; m = o["metrics"]
    print(f"  [oracle-test ] thr {o['threshold']:.3f}  AUC {m['roc_auc']:.3f} acc {m['accuracy']:.3f} "
          f"prec {m['precision']:.3f} rec {m['recall']:.3f} f1 {m['f1']:.3f}  ({o['targets_met']}/5)")


if __name__ == "__main__":
    main()
