"""
Recompute validation-split predictions for an already-trained checkpoint.

``train_head.py`` and ``baselines_cnn3d.py`` compute validation predictions
internally (to pick the operating threshold) but only ever persisted the test
predictions. Stacking a meta-learner on top of several base models needs each
model's *validation* predictions too -- fit the stacker there (out-of-sample
for every base model, never touching test labels), then apply it to each
model's test predictions.

Rather than retrain (expensive for the 3D CNNs -- resnet18 alone took ~110
minutes), this reloads the saved checkpoint and re-runs inference on the val
split only, which costs one forward pass.

Usage:
    python revalidate.py --checkpoint results/arms/checkpoint_mask__dinov3-small__seed42.pt
    python revalidate.py --checkpoint results/baselines/checkpoint_cnn3d-densenet121__ctxmask__seed42.pt --kind cnn3d
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import paths
from feature_dataset import FeatureDataset
from model import PCSHead
from pcs_dataset import PCSDataset, fit_normalizer_on_train
from train_head import infer as infer_transformer


def revalidate_transformer(checkpoint_path: Path, device: torch.device) -> dict:
    """Reload a transformer-head checkpoint and infer on the validation split."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    variant, backbone = checkpoint["variant"], checkpoint["backbone"]
    use_clinical = config["clinical_features"]
    clinical_mode = checkpoint.get("clinical_mode", "fixed")

    normalizer = fit_normalizer_on_train(mode=clinical_mode) if use_clinical else None
    dataset = FeatureDataset(
        split="val", variant=variant, backbone=backbone,
        clinical_normalizer=normalizer, use_clinical=use_clinical,
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

    model = PCSHead(config, dataset.feature_dim).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    labels, probs, ids = infer_transformer(model, loader, device, use_clinical)
    return {"patient_ids": ids, "y_true": labels, "y_score": probs}


def revalidate_cnn3d(checkpoint_path: Path, device: torch.device, num_workers: int = 4) -> dict:
    """Reload a 3D CNN checkpoint and infer on the validation split."""
    from baselines_cnn3d import build_network, collate_downsample, infer as infer_cnn

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    architecture, variant = checkpoint["architecture"], checkpoint["variant"]
    use_clinical = "clinical_dim" in checkpoint or True  # both CNN checkpoints used clinical

    normalizer = fit_normalizer_on_train()
    dataset = PCSDataset(
        manifest=paths.MANIFEST_DIR / "val.json", input_variant=variant,
        clinical_normalizer=normalizer, use_clinical=True, is_training=False,
    )
    loader = DataLoader(dataset, batch_size=4, shuffle=False,
                        num_workers=num_workers, collate_fn=collate_downsample)

    model = build_network(architecture, dataset.clinical_dim).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    labels, probs, ids = infer_cnn(model, loader, device, use_clinical=True)
    return {"patient_ids": ids, "y_true": labels, "y_score": probs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--kind", default="transformer", choices=["transformer", "cnn3d"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    checkpoint_path = Path(args.checkpoint)
    fn = revalidate_transformer if args.kind == "transformer" else revalidate_cnn3d
    result = fn(checkpoint_path, device)

    arm = checkpoint_path.stem.replace("checkpoint_", "")
    output = Path(args.output) if args.output else checkpoint_path.parent / f"valpreds_{arm}.npz"
    np.savez(
        output,
        patient_ids=np.array(result["patient_ids"]),
        y_true=result["y_true"],
        y_score=result["y_score"],
    )
    print(f"{arm}: {len(result['y_true'])} val patients -> {output}")


if __name__ == "__main__":
    main()
