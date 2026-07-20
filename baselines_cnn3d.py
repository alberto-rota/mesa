"""
3D CNN comparators trained end-to-end on the volumes.

Provides the deep-learning half of the state-of-the-art comparison: MONAI's
3D ResNet-18, ResNet-50 and DenseNet-121, which are the architectures most
commonly reported for volumetric CT classification. Unlike the main model these
are trained end-to-end, so they read the volume cache rather than the frozen
feature cache.

Volumes are downsampled before the network. At the full 224x224x256 a 3D
ResNet-50 activation stack does not fit in a 20 GB MIG slice at any usable batch
size; 128x128x128 keeps the memory envelope reasonable while preserving enough
resolution for lesion-scale structure.

Uses the same splits, seed, validation-selected threshold and bootstrap as every
other arm, so DeLong tests against the transformer arms are valid.

Usage:
    python baselines_cnn3d.py --architecture resnet18 --variant ctxmask
"""

import argparse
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
from pcs_dataset import PCSDataset, fit_normalizer_on_train
from seeding import seed_worker, seeded_generator, set_seed

# Spatial size fed to the CNNs, downsampled from the cached 224x224x256.
CNN_INPUT_SIZE = (128, 128, 128)


def build_network(architecture: str, clinical_dim: int) -> nn.Module:
    """Instantiate a MONAI 3D backbone wrapped to accept clinical features."""
    from monai.networks.nets import DenseNet121, resnet18, resnet50

    if architecture == "resnet18":
        backbone = resnet18(spatial_dims=3, n_input_channels=1, num_classes=1)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
    elif architecture == "resnet50":
        backbone = resnet50(spatial_dims=3, n_input_channels=1, num_classes=1)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
    elif architecture == "densenet121":
        backbone = DenseNet121(spatial_dims=3, in_channels=1, out_channels=1)
        feature_dim = backbone.class_layers.out.in_features
        backbone.class_layers.out = nn.Identity()
    else:
        raise ValueError(f"Unknown architecture {architecture!r}")

    return CNNWithClinical(backbone, feature_dim, clinical_dim)


class CNNWithClinical(nn.Module):
    """A 3D backbone whose pooled features are concatenated with clinical data."""

    def __init__(self, backbone: nn.Module, feature_dim: int, clinical_dim: int):
        super().__init__()
        self.backbone = backbone
        self.clinical_dim = clinical_dim
        combined = feature_dim + (16 if clinical_dim else 0)

        if clinical_dim:
            self.clinical_encoder = nn.Sequential(
                nn.LayerNorm(clinical_dim), nn.Linear(clinical_dim, 16), nn.ReLU()
            )
        else:
            self.clinical_encoder = None

        self.classifier = nn.Sequential(
            nn.Linear(combined, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1)
        )

    def forward(self, images: torch.Tensor, clinical: torch.Tensor | None = None) -> torch.Tensor:
        features = self.backbone(images)
        if self.clinical_encoder is not None:
            features = torch.cat([features, self.clinical_encoder(clinical)], dim=1)
        return self.classifier(features)


def collate_downsample(batch: list[dict]) -> dict:
    """Stack a batch and trilinearly downsample the volumes to CNN_INPUT_SIZE."""
    images = torch.stack([item["image"] for item in batch])
    images = F.interpolate(images, size=CNN_INPUT_SIZE, mode="trilinear", align_corners=False)
    out = {
        "image": images,
        "label": torch.stack([item["label"] for item in batch]),
        "patient_id": [item["patient_id"] for item in batch],
    }
    if "clinical_features" in batch[0]:
        out["clinical_features"] = torch.stack([item["clinical_features"] for item in batch])
    return out


@torch.no_grad()
def infer(model, loader, device, use_clinical):
    """Return (labels, probabilities, patient_ids)."""
    model.eval()
    logits, labels, ids = [], [], []
    for batch in loader:
        clinical = batch["clinical_features"].to(device) if use_clinical else None
        out = model(batch["image"].to(device), clinical)
        logits.append(out.squeeze(-1).float().cpu())
        labels.append(batch["label"][:, 1].cpu())
        ids.extend(batch["patient_id"])
    return torch.cat(labels).numpy(), torch.sigmoid(torch.cat(logits)).numpy(), ids


def train_cnn(architecture: str, variant: str, seed: int, device: torch.device,
              output_dir: Path, epochs: int, batch_size: int, learning_rate: float,
              use_clinical: bool, patience: int, bootstrap_iterations: int,
              num_workers: int, use_wandb: bool = True) -> dict:
    """Train one CNN arm end-to-end and evaluate it on the test split."""
    set_seed(seed)
    arm = f"cnn3d-{architecture}__{variant}__seed{seed}"
    run = wandb_logging.start_run(
        name=arm,
        config={"architecture": architecture, "variant": variant, "seed": seed,
                "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
                "use_clinical": use_clinical, "patience": patience},
        tags=["cnn3d", architecture, variant], enabled=use_wandb,
    )
    normalizer = fit_normalizer_on_train() if use_clinical else None

    datasets = {
        split: PCSDataset(
            manifest=paths.MANIFEST_DIR / f"{split}.json",
            input_variant=variant,
            clinical_normalizer=normalizer,
            use_clinical=use_clinical,
            is_training=(split == "train"),
        )
        for split in ("train", "val", "test")
    }

    loaders = {
        "train": DataLoader(
            datasets["train"], batch_size=batch_size, shuffle=True, drop_last=True,
            num_workers=num_workers, collate_fn=collate_downsample,
            generator=seeded_generator(seed), worker_init_fn=seed_worker, pin_memory=True,
        ),
        "val": DataLoader(datasets["val"], batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, collate_fn=collate_downsample),
        "test": DataLoader(datasets["test"], batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, collate_fn=collate_downsample),
    }

    clinical_dim = datasets["train"].clinical_dim if use_clinical else 0
    model = build_network(architecture, clinical_dim).to(device)

    pos_weight = torch.tensor([datasets["train"].pos_weight()], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best = {"val_auc": -np.inf, "epoch": -1, "state": None}
    history, stale = [], 0
    started = time.time()

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            clinical = batch["clinical_features"].to(device) if use_clinical else None
            labels = batch["label"][:, 1].to(device).unsqueeze(1)

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(batch["image"].to(device), clinical)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()

        scheduler.step()
        val_labels, val_probs, _ = infer(model, loaders["val"], device, use_clinical)
        val_auc = float(evaluation.compute_metrics(val_labels, val_probs)["roc_auc"])
        train_loss = epoch_loss / len(loaders["train"])
        history.append({"epoch": epoch, "train_loss": train_loss, "val_auc": val_auc})
        wandb_logging.log_epoch(run, epoch, train_loss, val_auc,
                                lr=optimizer.param_groups[0]["lr"])

        if val_auc > best["val_auc"]:
            best = {"val_auc": val_auc, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

        print(f"    epoch {epoch:3d}  loss {history[-1]['train_loss']:.4f}  val_auc {val_auc:.4f}")

    if best["state"] is not None:
        model.load_state_dict(best["state"])

    val_labels, val_probs, _ = infer(model, loaders["val"], device, use_clinical)
    threshold = evaluation.youden_threshold(val_labels, val_probs)
    test_labels, test_probs, test_ids = infer(model, loaders["test"], device, use_clinical)
    bootstrap = evaluation.bootstrap_metrics(
        test_labels, test_probs, threshold=threshold,
        n_iterations=bootstrap_iterations, seed=seed,
    )
    wandb_logging.log_test_results(
        run, test_labels, test_probs, threshold, bootstrap,
        best_epoch=best["epoch"], best_val_auc=best["val_auc"],
    )
    wandb_logging.finish(run)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / f"predictions_{arm}.npz",
             patient_ids=np.array(test_ids), y_true=test_labels,
             y_score=test_probs, threshold=threshold)
    torch.save({"model_state_dict": model.state_dict(), "architecture": architecture,
                "variant": variant, "seed": seed, "threshold": threshold},
               output_dir / f"checkpoint_{arm}.pt")

    result = {
        "arm": arm, "family": "cnn3d", "model": architecture, "variant": variant,
        "seed": seed, "threshold": float(threshold),
        "best_epoch": best["epoch"], "best_val_auc": best["val_auc"],
        "epochs_run": len(history), "train_seconds": round(time.time() - started, 1),
        "input_size": list(CNN_INPUT_SIZE), "metrics": bootstrap, "history": history,
    }
    with open(output_dir / f"results_{arm}.json", "w") as handle:
        json.dump(result, handle, indent=1, default=float)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", required=True,
                        choices=["resnet18", "resnet50", "densenet121"])
    parser.add_argument("--variant", default="ctxmask", choices=list(paths.INPUT_VARIANTS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-clinical", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb", dest="wandb", action="store_true", default=True)
    parser.add_argument("--no-wandb", dest="wandb", action="store_false")
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else paths.RESULTS_ROOT / "baselines"
    print(f"Training 3D {args.architecture} on {args.variant} (seed {args.seed})")

    result = train_cnn(
        architecture=args.architecture, variant=args.variant, seed=args.seed,
        device=torch.device(args.device), output_dir=output_dir, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        use_clinical=not args.no_clinical, patience=args.patience,
        bootstrap_iterations=args.bootstrap, num_workers=args.num_workers,
        use_wandb=args.wandb,
    )

    print(f"\n  best val AUC {result['best_val_auc']:.4f} @ epoch {result['best_epoch']}"
          f"  ({result['train_seconds']}s)")
    for name, value in evaluation.summarize(result["metrics"]).items():
        print(f"    {name:20s} {value}")


if __name__ == "__main__":
    main()
