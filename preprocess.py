"""
Convert the source NIfTI volumes into the cached tensors used for training.

Replaces ``pth.py``, which contained a preprocessing bug that made any
CT-derived input unusable:

    ``pth.py`` applied ``windowing(level=40, width=400)`` to the CT. That
    function expects raw Hounsfield units, but ``CT_masked.nii.gz`` has already
    been soft-tissue windowed and rescaled to [0, 1] upstream. Re-windowing
    [0, 1] data clips it to the lower bound (-160 HU) and maps every voxel into
    [0.4000, 0.4025] -- a near-constant image with no anatomical contrast.

    This did not affect the published result only because the training script
    ran with ``seg_as_im=True``, i.e. the segmentation mask was the image input
    and the CT was never read. Both new input variants requested in review
    depend on the CT, so the windowing step is dropped here.

Three variants are written per patient:

    ct.pth       the windowed, body-masked CT as stored on disk
    mask.pth     the OV-Seg prediction, raw label values (0 background,
                 1 pelvic/ovarian disease, 9 omental disease)
    ctxmask.pth  the CT multiplied by the binarised lesion mask

All are resampled to 1 mm isotropic, resized to 224x224x256, and stored as
float16 (~26 MB each, ~38 GB total for 496 patients).

Usage:
    python preprocess.py [--workers 16] [--variants ct mask ctxmask] [--overwrite]
"""

import argparse
import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import torch
from monai.data import MetaTensor
from monai.transforms import Compose, Resize, Spacing

import paths

# Resampling to 1 mm isotropic, then to the fixed network input size. The CT is
# interpolated smoothly; the label map must use nearest neighbour so that the
# discrete OV-Seg classes survive both resampling steps.
CT_TRANSFORM = Compose([
    Spacing(pixdim=(1.0, 1.0, 1.0), mode="trilinear"),
    Resize(spatial_size=paths.SPATIAL_SIZE, mode="trilinear"),
])

MASK_TRANSFORM = Compose([
    Spacing(pixdim=(1.0, 1.0, 1.0), mode="nearest"),
    Resize(spatial_size=paths.SPATIAL_SIZE, mode="nearest"),
])


def load_volume(nifti_path: str) -> MetaTensor:
    """Load a NIfTI file as a channel-first MetaTensor carrying its affine."""
    image = nib.load(nifti_path)
    data = torch.from_numpy(image.get_fdata()).float().unsqueeze(0)
    return MetaTensor(data, affine=torch.tensor(image.affine, dtype=torch.float32))


def to_plain(volume) -> torch.Tensor:
    """
    Strip MONAI's MetaTensor wrapper.

    Saving a MetaTensor embeds a reference to ``monai.data.meta_tensor`` in the
    pickle, which torch>=2.6 refuses to load under its ``weights_only=True``
    default. Plain tensors keep the cache loadable without disabling that guard.
    """
    tensor = volume.as_tensor() if isinstance(volume, MetaTensor) else volume
    return tensor.clone().detach()


def process_patient(patient: dict, variants: tuple[str, ...], overwrite: bool) -> dict:
    """Preprocess and cache the requested variants for a single patient."""
    destination = paths.cache_dir(patient["patient_id"])
    destination.mkdir(parents=True, exist_ok=True)

    wanted = [v for v in variants if overwrite or not (destination / f"{v}.pth").is_file()]
    if not wanted:
        return {"patient_id": patient["patient_id"], "status": "cached"}

    ct = mask = None
    if {"ct", "ctxmask"} & set(wanted):
        ct = CT_TRANSFORM(load_volume(patient["ct_nii"]))
    if {"mask", "ctxmask"} & set(wanted):
        mask = MASK_TRANSFORM(load_volume(patient["seg_nii"]))

    stats: dict = {"patient_id": patient["patient_id"], "status": "written"}

    ct_tensor = to_plain(ct) if ct is not None else None
    mask_tensor = to_plain(mask) if mask is not None else None

    if "ct" in wanted:
        torch.save(ct_tensor.half(), destination / "ct.pth")
    if "mask" in wanted:
        torch.save(mask_tensor.half(), destination / "mask.pth")
    if "ctxmask" in wanted:
        lesion = (mask_tensor > 0).float()
        torch.save((ct_tensor * lesion).half(), destination / "ctxmask.pth")

    if mask_tensor is not None:
        stats["lesion_voxels"] = int((mask_tensor > 0).sum())
        stats["label_values"] = sorted(int(v) for v in torch.unique(mask_tensor))
    if ct_tensor is not None:
        stats["ct_max"] = round(float(ct_tensor.max()), 4)
        stats["ct_nonzero_frac"] = round(float((ct_tensor > 0).float().mean()), 4)
    return stats


def _worker(args):
    patient, variants, overwrite = args
    try:
        return process_patient(patient, variants, overwrite)
    except Exception:
        return {
            "patient_id": patient["patient_id"],
            "status": "failed",
            "error": traceback.format_exc(limit=3),
        }


def load_all_patients() -> list[dict]:
    """Collect every patient across the three split manifests."""
    patients, seen = [], set()
    for split in ("train", "val", "test"):
        manifest = paths.MANIFEST_DIR / f"{split}.json"
        if not manifest.is_file():
            raise SystemExit(f"Missing {manifest}. Run prepare_data.py first.")
        with open(manifest) as handle:
            for patient in json.load(handle)["patients"]:
                if patient["patient_id"] not in seen:
                    seen.add(patient["patient_id"])
                    patients.append(patient)
    return patients


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12, help="Parallel worker processes.")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(paths.INPUT_VARIANTS),
        choices=list(paths.INPUT_VARIANTS),
        help="Which input variants to generate.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Regenerate already-cached tensors.")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N patients (smoke test).")
    args = parser.parse_args()

    patients = load_all_patients()
    if args.limit:
        patients = patients[: args.limit]

    variants = tuple(args.variants)
    print(f"Preprocessing {len(patients)} patients, variants={variants}, workers={args.workers}")
    print(f"Cache root: {paths.CACHE_ROOT}")

    results, failures = [], []
    jobs = [(patient, variants, args.overwrite) for patient in patients]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_worker, job): job[0]["patient_id"] for job in jobs}
        for done, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            if result["status"] == "failed":
                failures.append(result)
                print(f"  FAILED {result['patient_id']}: {result['error'].splitlines()[-1]}")
            if done % 25 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)}")

    written = sum(1 for r in results if r["status"] == "written")
    cached = sum(1 for r in results if r["status"] == "cached")
    print(f"\nWritten: {written}  already cached: {cached}  failed: {len(failures)}")

    empty = [r["patient_id"] for r in results if r.get("lesion_voxels") == 0]
    if empty:
        print(f"WARNING: {len(empty)} patients have an empty lesion mask: {empty[:10]}")

    report = paths.CACHE_ROOT / "preprocess_report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    with open(report, "w") as handle:
        json.dump(results, handle, indent=1)
    print(f"Report: {report}")

    if failures:
        raise SystemExit(f"{len(failures)} patients failed preprocessing.")


if __name__ == "__main__":
    main()
