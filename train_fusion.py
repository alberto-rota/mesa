"""
Train a multimodal (image + clinical) resectability head on the maskoh features.

Same converging-curve recipe as ``train_maskoh.py`` -- gated-MIL image pooling,
frozen-feature regularisation (feature noise + slice dropout), manifold mixup,
weight EMA, warmup->cosine LR, label smoothing, and the Youden / recall-floor /
target operating points chosen on validation only -- with a clinical branch
fused in. The clinical set is {age, CA125, log CA125, FIGO} (HE4 excluded); see
``clinical_fusion.py``.

The fusion strategy is a first-class knob so the strategies can be ablated:
    image | clinical | concat | film | late
and an auxiliary per-modality loss (``--aux-weight``) can force both modalities
to stay independently predictive.

Predictions are saved in the same schema ``ensemble_maskoh.py`` reads, with the
fusion strategy as the arm infix, so seed-ensembling works unchanged
(``--infix <fusion>``).

Usage:
    python train_fusion.py --backbone dinov3-base --fusion concat --seeds 42 1 2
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
from clinical_fusion import FusionClinicalNormalizer, FusionDataset, FusionHead
from losses import make_loss
from seeding import seed_worker, seeded_generator, set_seed
from train_maskoh import WeightEMA, point_metrics

VARIANT = "maskoh"


def build_loaders(backbone: str, batch_size: int, seed: int):
    import json as _json
    with open(paths.MANIFEST_DIR / "train.json") as h:
        train_patients = [p for p in _json.load(h)["patients"] if p["year"] != 2015]
    normalizer = FusionClinicalNormalizer.fit(train_patients)
    datasets = {s: FusionDataset(s, backbone, normalizer, VARIANT)
                for s in ("train", "val", "test")}
    generator = seeded_generator(seed)
    n = len(datasets["train"])
    drop_last = n % batch_size != 0 and n > batch_size
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=batch_size, shuffle=True,
                            drop_last=drop_last, num_workers=0,
                            generator=generator, worker_init_fn=seed_worker),
        "val": DataLoader(datasets["val"], batch_size=256, shuffle=False),
        "test": DataLoader(datasets["test"], batch_size=256, shuffle=False),
    }
    return datasets, loaders, normalizer


@torch.no_grad()
def infer(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    logits, labels, ids = [], [], []
    for batch in loader:
        out, _, _ = model(batch["features"].to(device), batch["clinical"].to(device))
        logits.append(out.squeeze(-1).cpu())
        labels.append(batch["label"][:, 1].cpu())
        ids.extend(batch["patient_id"])
    logits = torch.cat(logits)
    return torch.cat(labels).numpy(), torch.sigmoid(logits).numpy(), ids, logits


def train_one(cfg: dict, backbone: str, seed: int, device: torch.device,
              output_dir: Path, use_wandb: bool = True) -> dict:
    set_seed(seed)
    datasets, loaders, _ = build_loaders(backbone, cfg["batch_size"], seed)
    feat_dim = datasets["train"].feature_dim
    clin_dim = datasets["train"].clinical_dim
    n_train = len(datasets["train"])
    fusion = cfg["fusion"]

    model = FusionHead(
        feat_dim, clin_dim, fusion=fusion, hidden_dims=tuple(cfg["hidden_dims"]),
        attn_hidden=cfg["attn_hidden"], dropout=cfg["dropout"],
        clinical_hidden=cfg["clinical_hidden"], clinical_embed=cfg["clinical_embed"],
        feature_noise=cfg["feature_noise"], slice_dropout=cfg["slice_dropout"],
        clinical_dropout=cfg["clinical_dropout"], aux_head=cfg["aux_weight"] > 0,
    ).to(device)
    ema = WeightEMA(model, decay=cfg["ema_decay"])

    pos_weight = torch.tensor([datasets["train"].pos_weight()], device=device)
    criterion = make_loss(cfg, pos_weight)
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

    arm = f"{VARIANT}__{backbone}__{fusion}__seed{seed}"
    if cfg.get("tag"):
        arm += f"__{cfg['tag']}"
    run = wandb_logging.start_run(
        name=arm,
        config={**cfg, "variant": VARIANT, "backbone": backbone, "seed": seed,
                "clinical_features": True, "feature_dim": feat_dim, "clinical_dim": clin_dim,
                "n_train": n_train, "architecture": f"fusion:{fusion}"},
        tags=["maskoh", backbone, "fusion", fusion, cfg.get("tag", "")], enabled=use_wandb)

    mixup_alpha = cfg["mixup_alpha"]
    smoothing = cfg["label_smoothing"]
    aux_weight = cfg["aux_weight"]
    eval_every = max(int(cfg.get("eval_every", 1)), 1)
    select_metric = cfg["select_metric"]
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
            clin = batch["clinical"].to(device)
            hard_labels = batch["label"][:, 1].to(device).unsqueeze(1)
            labels = hard_labels
            if smoothing > 0:
                labels = labels * (1 - smoothing) + 0.5 * smoothing

            # Manifold mixup mixes both modalities and the labels with one shared
            # lambda/permutation so image and clinical stay paired.
            if mixup_alpha > 0 and feats.size(0) > 1:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(feats.size(0), device=device)
                feats = lam * feats + (1 - lam) * feats[perm]
                clin = lam * clin + (1 - lam) * clin[perm]
                labels = lam * labels + (1 - lam) * labels[perm]

            logit, _, aux = model(feats, clin)
            loss = criterion(logit, labels)
            # Auxiliary per-modality supervision: each modality must predict on
            # its own, so fusion cannot collapse onto the stronger branch. Uses
            # the same (possibly recall-oriented) criterion as the fused head.
            if aux_weight > 0 and aux is not None:
                for a in aux:
                    loss = loss + aux_weight * criterion(a, labels)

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

        va_labels, va_probs, _, va_logits = infer(ema.module, loaders["val"], device)
        tr_labels, tr_probs, _, _ = infer(ema.module, loaders["train"], device)
        val_auc = evaluation.compute_metrics(va_labels, va_probs)["roc_auc"]
        val_loss = F.binary_cross_entropy_with_logits(
            va_logits, torch.tensor(va_labels).float(), pos_weight=pos_weight.cpu()).item()
        train_auc = evaluation.compute_metrics(tr_labels, tr_probs)["roc_auc"]
        rf_thr = evaluation.recall_threshold(va_labels, va_probs, cfg["recall_floor"])
        rf_pm = point_metrics(va_labels, va_probs, rf_thr)
        val_target = evaluation.target_score(rf_pm, evaluation.MASKOH_TARGETS)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "train_auc": float(train_auc), "val_auc": float(val_auc),
                        "val_n_met": val_target["n_met"], "val_gap": val_target["total_gap"]})
        if run is not None:
            run.log({"epoch": epoch, "train/loss": train_loss, "val/loss": val_loss,
                     "train/auc": float(train_auc), "val/auc": float(val_auc),
                     "val/rf_recall": rf_pm["recall"], "val/rf_precision": rf_pm["precision"],
                     "val/n_targets_met": val_target["n_met"],
                     "train/lr": optimizer.param_groups[0]["lr"]})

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

        if epoch % 50 == 0 or epoch == cfg["epochs"] - 1:
            print(f"    epoch {epoch:3d}  loss {train_loss:.4f}  val_loss {val_loss:.4f} "
                  f" train_auc {train_auc:.4f}  val_auc {val_auc:.4f}")

    # Restore best, pick operating points on validation, test once.
    ema.module.load_state_dict(best["state"])
    va_labels, va_probs, va_ids, _ = infer(ema.module, loaders["val"], device)
    te_labels, te_probs, te_ids, _ = infer(ema.module, loaders["test"], device)
    targets = evaluation.MASKOH_TARGETS
    thresholds = {
        "target": evaluation.target_threshold(va_labels, va_probs, targets),
        "youden": evaluation.youden_threshold(va_labels, va_probs),
        "recall_floor": evaluation.recall_threshold(va_labels, va_probs, cfg["recall_floor"]),
    }
    n_boot = cfg.get("bootstrap_iterations", 2000)
    op_results = {name: evaluation.bootstrap_metrics(te_labels, te_probs, threshold=thr,
                                                     n_iterations=n_boot, seed=seed)
                  for name, thr in thresholds.items()}
    primary = cfg["op_point"]
    threshold, bootstrap = thresholds[primary], op_results[primary]

    val_target = evaluation.target_score(
        evaluation.compute_metrics(va_labels, va_probs, threshold), targets)
    wandb_logging.log_val_target_score(run, val_target)
    wandb_logging.log_test_results(run, te_labels, te_probs, threshold, bootstrap,
                                   best_epoch=best["epoch"], best_val_auc=best["val_auc"])
    wandb_logging.finish(run)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / f"predictions_{arm}.npz", patient_ids=np.array(te_ids),
             y_true=te_labels, y_score=te_probs, threshold=threshold,
             val_patient_ids=np.array(va_ids), val_y_true=va_labels, val_y_score=va_probs)
    torch.save({"model_state_dict": best["state"], "config": cfg, "backbone": backbone,
                "seed": seed, "threshold": threshold, "thresholds": thresholds},
               output_dir / f"checkpoint_{arm}.pt")

    op_metrics = {name: {k: res[k]["estimate"] for k in
                         ("roc_auc", "accuracy", "precision", "recall", "f1")}
                  for name, res in op_results.items()}
    result = {"arm": arm, "backbone": backbone, "fusion": fusion, "seed": seed,
              "threshold": float(threshold), "op_point": primary,
              "thresholds": {k: float(v) for k, v in thresholds.items()},
              "best_epoch": best["epoch"], "best_val_auc": best["val_auc"],
              "select_metric": select_metric, "val_target_score": val_target,
              "metrics": bootstrap, "op_metrics": op_metrics, "config": cfg,
              "history": history, "train_seconds": round(time.time() - started, 1)}
    with open(output_dir / f"results_{arm}.json", "w") as h:
        json.dump(result, h, indent=1, default=float)
    return result


def default_cfg() -> dict:
    return {
        "fusion": "concat", "batch_size": 256, "epochs": 500, "warmup_epochs": 25,
        "lr": 3e-4, "lr_min_ratio": 1e-3, "weight_decay": 1e-3, "dropout": 0.4,
        "attn_hidden": 128, "hidden_dims": [256, 64],
        "clinical_hidden": 32, "clinical_embed": 16, "clinical_dropout": 0.1,
        "ema_decay": 0.995, "grad_clip": 1.0, "label_smoothing": 0.15,
        "mixup_alpha": 0.3, "feature_noise": 0.3, "slice_dropout": 0.1,
        "aux_weight": 0.0,
        # Recall-oriented supervision. loss in {bce, focal, asymmetric};
        # pos_weight_scale > 1 trades precision for recall on the BCE path.
        "loss": "bce", "pos_weight_scale": 1.0, "focal_gamma": 2.0,
        "asl_gamma_pos": 1.0, "asl_gamma_neg": 4.0, "asl_clip": 0.05,
        "recall_floor": 0.85, "op_point": "target",
        "select_metric": "val_target", "eval_every": 1, "bootstrap_iterations": 2000,
        "tag": "",
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", default="dinov3-base", choices=list(paths.BACKBONES))
    p.add_argument("--fusion", default="concat",
                   choices=("image", "clinical", "concat", "film", "late"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    for key in ("epochs", "batch_size", "warmup_epochs"):
        p.add_argument(f"--{key.replace('_', '-')}", type=int, default=None)
    for key in ("lr", "dropout", "weight_decay", "label_smoothing", "mixup_alpha",
                "feature_noise", "slice_dropout", "clinical_dropout", "aux_weight",
                "recall_floor", "ema_decay", "pos_weight_scale", "focal_gamma",
                "asl_gamma_pos", "asl_gamma_neg", "asl_clip"):
        p.add_argument(f"--{key.replace('_', '-')}", type=float, default=None)
    p.add_argument("--loss", choices=("bce", "focal", "asymmetric"), default=None)
    p.add_argument("--op-point", choices=("youden", "recall_floor", "target"), default=None)
    p.add_argument("--select-metric", choices=("val_auc", "val_loss", "val_target"), default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-wandb", dest="wandb", action="store_false", default=True)
    args = p.parse_args()

    cfg = default_cfg()
    cfg["fusion"] = args.fusion
    for key in ("epochs", "batch_size", "warmup_epochs", "lr", "dropout", "weight_decay",
                "label_smoothing", "mixup_alpha", "feature_noise", "slice_dropout",
                "clinical_dropout", "aux_weight", "recall_floor", "ema_decay",
                "op_point", "select_metric", "eval_every", "loss", "pos_weight_scale",
                "focal_gamma", "asl_gamma_pos", "asl_gamma_neg", "asl_clip"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val
    cfg["tag"] = args.tag

    device = torch.device(args.device)
    output_dir = Path(args.output_dir) if args.output_dir else paths.RESULTS_ROOT / "maskoh"
    seeds = args.seeds if args.seeds is not None else [args.seed]

    results = []
    for seed in seeds:
        print(f"\n=== fusion:{args.fusion} / {args.backbone} / seed {seed} "
              f"(batch {cfg['batch_size']}, {cfg['epochs']} ep) ===")
        res = train_one(cfg, args.backbone, seed, device, output_dir, use_wandb=args.wandb)
        results.append(res)
        print(f"  best val AUC {res['best_val_auc']:.4f} @ {res['best_epoch']} "
              f"({res['train_seconds']}s)")
        print("  test:", evaluation.summarize(res["metrics"]))

    if len(results) > 1:
        print(f"\n=== fusion:{args.fusion} / {args.backbone}: {len(results)} seeds ===")
        for op in ("target", "youden", "recall_floor"):
            print(f"  -- {op} --")
            for m in ("roc_auc", "recall", "precision", "f1", "accuracy"):
                vals = [r["op_metrics"][op][m] for r in results]
                print(f"    {m:12s} {np.mean(vals):.4f} +/- {np.std(vals):.4f}")


if __name__ == "__main__":
    main()
