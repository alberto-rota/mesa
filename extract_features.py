"""
Precompute frozen-backbone slice features for one (input variant, backbone) pair.

The backbone is frozen in this architecture, so it produces byte-identical
features on every epoch of every run. Extracting once and caching turns each
training run from a repeated pass over 465 x 256 transformer forwards into a
few seconds of work on a small tensor, which is what makes the 3 x 4 ablation
grid tractable on 20 GB MIG slices.

Output layout:
    <FEATURE_ROOT>/<variant>/<backbone>/<patient_id>.pth   -> [256, D] float16

Usage:
    python extract_features.py --variant ct --backbone dinov3-large
    python extract_features.py --all
"""

import argparse
import itertools
import json
import time

import torch

import paths
from model import backbone_spec, load_backbone, VolumeProcessor
from seeding import set_seed


def extract_one(variant: str, backbone: str, device: torch.device,
                batch_slices: int, overwrite: bool) -> dict:
    """Extract and cache features for every patient for one (variant, backbone)."""
    destination = paths.FEATURE_ROOT / variant / backbone
    destination.mkdir(parents=True, exist_ok=True)

    patients = []
    seen = set()
    for split in ("train", "val", "test"):
        with open(paths.MANIFEST_DIR / f"{split}.json") as handle:
            for patient in json.load(handle)["patients"]:
                if patient["patient_id"] not in seen:
                    seen.add(patient["patient_id"])
                    patients.append(patient)

    pending = [
        p for p in patients
        if overwrite or not (destination / f"{p['patient_id']}.pth").is_file()
    ]
    if not pending:
        print(f"  [{variant}/{backbone}] all {len(patients)} already cached")
        return {"variant": variant, "backbone": backbone, "written": 0, "cached": len(patients)}

    model = load_backbone(backbone, device)
    processor = VolumeProcessor(backbone).to(device)
    hidden = backbone_spec(backbone)["hidden_size"]

    started = time.time()
    for index, patient in enumerate(pending, start=1):
        volume_path = paths.cache_dir(patient["patient_id"]) / f"{variant}.pth"
        volume = torch.load(volume_path, map_location="cpu", mmap=True).float()

        # [C, H, W, S] -> [S, C, H, W]  (C is 1 for mask/ct/ctxmask, 3 for maskoh)
        slices = volume.permute(3, 0, 1, 2).to(device, non_blocking=True)
        num_slices = slices.shape[0]
        slices = processor(slices, num_slices)

        features = torch.empty(num_slices, hidden, dtype=torch.float16, device=device)
        with torch.no_grad():
            for start in range(0, num_slices, batch_slices):
                chunk = slices[start : start + batch_slices]
                out = model(chunk).last_hidden_state[:, 0, :]
                features[start : start + chunk.shape[0]] = out.half()

        torch.save(features.cpu(), destination / f"{patient['patient_id']}.pth")

        if index % 50 == 0 or index == len(pending):
            rate = index / (time.time() - started)
            print(f"  [{variant}/{backbone}] {index}/{len(pending)}  {rate:.1f} pt/s")

    del model, processor
    torch.cuda.empty_cache()
    return {
        "variant": variant,
        "backbone": backbone,
        "written": len(pending),
        "cached": len(patients) - len(pending),
        "hidden_size": hidden,
        "seconds": round(time.time() - started, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=list(paths.INPUT_VARIANTS))
    parser.add_argument("--backbone", choices=list(paths.BACKBONES))
    parser.add_argument("--all", action="store_true", help="Every variant x backbone combination.")
    parser.add_argument("--batch-slices", type=int, default=64, help="Slices per backbone forward.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)

    if args.all:
        combinations = list(itertools.product(paths.INPUT_VARIANTS, paths.BACKBONES))
    elif args.variant and args.backbone:
        combinations = [(args.variant, args.backbone)]
    else:
        parser.error("Provide both --variant and --backbone, or use --all.")

    print(f"Extracting {len(combinations)} combination(s) on {device}")
    summaries = []
    for variant, backbone in combinations:
        summaries.append(extract_one(variant, backbone, device, args.batch_slices, args.overwrite))

    report = paths.FEATURE_ROOT / "extraction_report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(report.read_text()) if report.is_file() else []
    report.write_text(json.dumps(existing + summaries, indent=1))
    print(f"\nReport: {report}")


if __name__ == "__main__":
    main()
