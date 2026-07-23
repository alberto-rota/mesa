"""
Train and evaluate one (input variant, backbone) arm on cached features.

This is the workhorse for the ablation grid. It replaces the training loop in
``engine.py`` for the frozen-backbone setting and fixes several defects there:

* ``engine.py`` constructed a ``GradScaler`` but never used it -- it called
  ``loss.backward()`` and ``optimizer.step()`` directly, so the scaler was dead
  code and there was no mixed precision.
* Its comment claimed gradient clipping, but no clipping was ever applied.
* Gradients were only zeroed inside the accumulation branch, so the first
  accumulation window of each epoch mixed in whatever was left over.
* Both a ``ReduceLROnPlateau`` and a ``StepLR`` were stepped against the same
  optimizer, one per epoch and one per batch, so the effective schedule was the
  product of the two rather than either one.
* Early stopping tracked ``best_val_loss`` but the checkpoint written at the end
  was the *final* model, not the best one.
* The operating point was fixed at 0.5 despite a positive class weight near 2.9;
  it is now selected on validation by Youden's J.

Usage:
    python train_head.py --variant mask --backbone google-32 --config config.yaml
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

import evaluation
import losses
import paths
import wandb_logging
from feature_dataset import FeatureDataset
from model import PCSHead
from pcs_dataset import fit_normalizer_on_train
from seeding import seed_worker, seeded_generator, set_seed


def build_loaders(config: dict, variant: str, backbone: str, seed: int, clinical_mode: str = "fixed"):
    """Construct the train/val/test loaders and the fitted clinical normalizer."""
    use_clinical = config["clinical_features"]
    normalizer = fit_normalizer_on_train(mode=clinical_mode) if use_clinical else None

    datasets = {
        split: FeatureDataset(
            split=split,
            variant=variant,
            backbone=backbone,
            clinical_normalizer=normalizer,
            use_clinical=use_clinical,
        )
        for split in ("train", "val", "test")
    }

    generator = seeded_generator(seed)
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=config["batch_size"],
            shuffle=True,
            drop_last=True,          # BatchNorm in the head needs >1 sample
            num_workers=0,           # features are already in memory
            generator=generator,
            worker_init_fn=seed_worker,
        ),
        "val": DataLoader(datasets["val"], batch_size=64, shuffle=False),
        "test": DataLoader(datasets["test"], batch_size=64, shuffle=False),
    }
    return datasets, loaders, normalizer


@torch.no_grad()
def infer(model: nn.Module, loader: DataLoader, device: torch.device, use_clinical: bool):
    """Return (labels, probabilities, patient_ids) for a loader."""
    model.eval()
    logits, labels, ids = [], [], []
    for batch in loader:
        clinical = batch["clinical_features"].to(device) if use_clinical else None
        out, _, _ = model(batch["features"].to(device), clinical)
        logits.append(out.squeeze(-1).cpu())
        labels.append(batch["label"][:, 1].cpu())
        ids.extend(batch["patient_id"])
    logits = torch.cat(logits)
    return torch.cat(labels).numpy(), torch.sigmoid(logits).numpy(), ids


def train_arm(config: dict, variant: str, backbone: str, seed: int,
              device: torch.device, output_dir: Path, quiet: bool = False,
              clinical_mode: str = "fixed", use_wandb: bool = True) -> dict:
    """Train one arm and evaluate it on the test split."""
    set_seed(seed)
    datasets, loaders, normalizer = build_loaders(config, variant, backbone, seed, clinical_mode)
    use_clinical = config["clinical_features"]

    mode_suffix = "" if clinical_mode == "fixed" else f"__{clinical_mode}norm"
    knob_suffix = ""
    if config.get("pooling_type", "self_attn") != "self_attn":
        knob_suffix += f"__pool-{config['pooling_type']}"
    if config.get("fusion_type", "concat") != "concat":
        knob_suffix += f"__fus-{config['fusion_type']}"
    if config.get("loss_function", "WBCE") != "WBCE":
        knob_suffix += f"__loss-{config['loss_function'].lower()}"
    arm = f"{variant}__{backbone}__seed{seed}{mode_suffix}{knob_suffix}"
    run = wandb_logging.start_run(
        name=arm, config={**config, "variant": variant, "backbone": backbone,
                          "seed": seed, "clinical_mode": clinical_mode},
        tags=["transformer", variant, backbone,
              config.get("pooling_type", "self_attn"), config.get("fusion_type", "concat"),
              config.get("loss_function", "WBCE")],
        enabled=use_wandb,
    )

    run_config = dict(config)
    run_config["clinical_input_dim"] = datasets["train"].clinical_dim
    model = PCSHead(run_config, datasets["train"].feature_dim).to(device)

    pos_weight = torch.tensor([datasets["train"].pos_weight()], device=device)
    criterion = losses.build_criterion(config, pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"], eta_min=1e-8
    )

    accumulation = max(int(config.get("accumulation_steps", 1)), 1)
    patience = config["early_stopping_patience"]
    best = {"val_auc": -np.inf, "epoch": -1, "state": None}
    history, stale = [], 0
    started = time.time()

    for epoch in range(config["epochs"]):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0

        for step, batch in enumerate(loaders["train"]):
            clinical = batch["clinical_features"].to(device) if use_clinical else None
            logits, _, _ = model(batch["features"].to(device), clinical)
            labels = batch["label"][:, 1].to(device).unsqueeze(1)

            loss = criterion(logits, labels)
            (loss / accumulation).backward()
            epoch_loss += loss.item()

            if (step + 1) % accumulation == 0 or (step + 1) == len(loaders["train"]):
                nn.utils.clip_grad_norm_(model.parameters(), config.get("grad_clip", 1.0))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()

        val_labels, val_probs, _ = infer(model, loaders["val"], device, use_clinical)
        val_auc = evaluation.compute_metrics(val_labels, val_probs)["roc_auc"]
        train_loss = epoch_loss / max(len(loaders["train"]), 1)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_auc": float(val_auc)})
        wandb_logging.log_epoch(run, epoch, train_loss, float(val_auc),
                                lr=optimizer.param_groups[0]["lr"])

        # Select on validation AUC, which is threshold-free, rather than on a
        # loss whose scale shifts with the class weighting.
        if val_auc > best["val_auc"]:
            best = {
                "val_auc": float(val_auc),
                "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

        if not quiet and (epoch % 20 == 0 or epoch == config["epochs"] - 1):
            print(f"    epoch {epoch:3d}  loss {history[-1]['train_loss']:.4f}  val_auc {val_auc:.4f}")

    if best["state"] is not None:
        model.load_state_dict(best["state"])

    # Operating point chosen on validation, then applied unchanged to test.
    val_labels, val_probs, _ = infer(model, loaders["val"], device, use_clinical)
    threshold = evaluation.youden_threshold(val_labels, val_probs)

    # How close this arm comes to clearing all five study targets, at its own
    # validation-selected threshold -- computed on validation only, so this is
    # safe to use for ranking candidate architectures without touching test.
    val_point_metrics = evaluation.compute_metrics(val_labels, val_probs, threshold)
    val_target = evaluation.target_score(val_point_metrics)
    wandb_logging.log_val_target_score(run, val_target)

    test_labels, test_probs, test_ids = infer(model, loaders["test"], device, use_clinical)
    bootstrap = evaluation.bootstrap_metrics(
        test_labels, test_probs, threshold=threshold,
        n_iterations=config.get("bootstrap_iterations", 2000), seed=seed,
    )
    wandb_logging.log_test_results(
        run, test_labels, test_probs, threshold, bootstrap,
        best_epoch=best["epoch"], best_val_auc=best["val_auc"],
    )
    wandb_logging.finish(run)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / f"predictions_{arm}.npz",
        patient_ids=np.array(test_ids),
        y_true=test_labels,
        y_score=test_probs,
        threshold=threshold,
    )
    torch.save(
        {"model_state_dict": model.state_dict(), "config": run_config,
         "variant": variant, "backbone": backbone, "seed": seed,
         "clinical_mode": clinical_mode, "threshold": threshold},
        output_dir / f"checkpoint_{arm}.pt",
    )

    result = {
        "arm": arm,
        "variant": variant,
        "backbone": backbone,
        "seed": seed,
        "clinical_mode": clinical_mode,
        "threshold": float(threshold),
        "best_epoch": best["epoch"],
        "best_val_auc": best["val_auc"],
        "epochs_run": len(history),
        "train_seconds": round(time.time() - started, 1),
        "n_train": len(datasets["train"]),
        "n_val": len(datasets["val"]),
        "n_test": len(datasets["test"]),
        "class_counts_train": datasets["train"].class_counts(),
        "pos_weight": datasets["train"].pos_weight(),
        "clinical_normalizer": normalizer.to_dict() if normalizer else None,
        "val_target_score": val_target,
        "metrics": bootstrap,
        "history": history,
    }
    with open(output_dir / f"results_{arm}.json", "w") as handle:
        json.dump(result, handle, indent=1, default=float)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=list(paths.INPUT_VARIANTS))
    parser.add_argument("--backbone", required=True, choices=list(paths.BACKBONES))
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None, help="Override the config value.")
    parser.add_argument(
        "--clinical-mode", default="fixed", choices=["fixed", "legacy"],
        help="'fixed' (correct, train-only cohort stats) or 'legacy' (reproduces "
             "the original per-patient normalization bug, for comparison only).",
    )
    parser.add_argument(
        "--pooling-type", default=None, choices=["self_attn", "multihead", "gated_mil"],
        help="Slice-aggregation strategy. Overrides the config value; default is the "
             "config's value or 'self_attn' (the published architecture) if unset.",
    )
    parser.add_argument(
        "--fusion-type", default=None, choices=["concat", "film"],
        help="How clinical features combine with pooled image features. Overrides "
             "the config value; default is the config's value or 'concat' if unset.",
    )
    parser.add_argument(
        "--loss-function", default=None, choices=["WBCE", "focal"],
        help="Training loss. Overrides the config value.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb", dest="wandb", action="store_true", default=True)
    parser.add_argument("--no-wandb", dest="wandb", action="store_false")
    args = parser.parse_args()

    with open(args.config) as handle:
        config = yaml.safe_load(handle)
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.pooling_type is not None:
        config["pooling_type"] = args.pooling_type
    if args.fusion_type is not None:
        config["fusion_type"] = args.fusion_type
    if args.loss_function is not None:
        config["loss_function"] = args.loss_function

    output_dir = Path(args.output_dir) if args.output_dir else paths.RESULTS_ROOT / "arms"
    print(f"Training {args.variant} / {args.backbone} (seed {args.seed}, "
          f"clinical_mode={args.clinical_mode}) on {args.device}")

    result = train_arm(
        config, args.variant, args.backbone, args.seed, torch.device(args.device), output_dir,
        clinical_mode=args.clinical_mode, use_wandb=args.wandb,
    )

    print(f"\n  best val AUC {result['best_val_auc']:.4f} @ epoch {result['best_epoch']}"
          f"  threshold {result['threshold']:.3f}  ({result['train_seconds']}s)")
    print("  test:")
    for name, value in evaluation.summarize(result["metrics"]).items():
        print(f"    {name:20s} {value}")


if __name__ == "__main__":
    main()
