"""
Extract PyRadiomics features from the OV-Seg lesion ROI.

Operates on the original NIfTI volumes rather than the resampled cache, so the
shape features are computed in real physical units. PyRadiomics performs its own
resampling to 1 mm isotropic internally.

Two intensity-related caveats are handled explicitly:

* ``CT_masked.nii.gz`` is stored soft-tissue-windowed and rescaled to [0, 1],
  not in Hounsfield units. The bin width for the texture matrices is set
  accordingly: the 400 HU window maps onto the unit interval, so the
  conventional 25 HU bin corresponds to 25/400 = 0.0625 here. Leaving the
  PyRadiomics default of 25 would place every voxel in a single bin and make
  every texture feature constant.

* The OV-Seg prediction is multi-class (1 = pelvic/ovarian disease,
  9 = omental disease). Features are extracted for the union of both, and
  separately per class, since disease distribution is itself prognostic.

Usage:
    python radiomics_features.py --workers 16
"""

import argparse
import json
import logging
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import SimpleITK as sitk

import paths

# PyRadiomics is extremely chatty about masks it considers small.
logging.getLogger("radiomics").setLevel(logging.ERROR)

# Intensities are in [0, 1] after upstream windowing; see module docstring.
BIN_WIDTH = 0.0625

# Regions extracted per patient: the union, then each OV-Seg class.
REGIONS = {"whole": (1, 9), "pod": (1,), "om": (9,)}

FEATURE_CLASSES = [
    "shape",
    "firstorder",
    "glcm",
    "glrlm",
    "glszm",
    "gldm",
    "ngtdm",
]


def build_extractor():
    """Configure the PyRadiomics extractor."""
    from radiomics.featureextractor import RadiomicsFeatureExtractor

    settings = {
        "binWidth": BIN_WIDTH,
        "resampledPixelSpacing": [1.0, 1.0, 1.0],
        "interpolator": sitk.sitkBSpline,
        "normalize": False,          # already windowed upstream
        "label": 1,
        "geometryTolerance": 1e-3,
    }
    extractor = RadiomicsFeatureExtractor(**settings)
    extractor.disableAllFeatures()
    for feature_class in FEATURE_CLASSES:
        extractor.enableFeatureClassByName(feature_class)
    # Laplacian-of-Gaussian and wavelet filters, the standard IBSI-style set.
    extractor.enableImageTypeByName("LoG", customArgs={"sigma": [1.0, 3.0, 5.0]})
    extractor.enableImageTypeByName("Wavelet")
    return extractor


def extract_patient(patient: dict) -> dict:
    """Extract every region's features for one patient."""
    extractor = build_extractor()
    image = sitk.ReadImage(patient["ct_nii"], sitk.sitkFloat32)
    labels = sitk.ReadImage(patient["seg_nii"])

    # PyRadiomics requires an integer mask sharing the image's geometry.
    labels = sitk.Cast(sitk.Resample(labels, image, sitk.Transform(), sitk.sitkNearestNeighbor), sitk.sitkUInt8)
    label_array = sitk.GetArrayFromImage(labels)

    row = {"patient_id": patient["patient_id"], "record_id": patient["record_id"]}

    for region, values in REGIONS.items():
        binary = np.isin(label_array, values).astype(np.uint8)
        row[f"{region}_voxels"] = int(binary.sum())

        # PyRadiomics needs a handful of voxels for texture matrices to exist.
        if binary.sum() < 32:
            continue

        mask = sitk.GetImageFromArray(binary)
        mask.CopyInformation(image)
        try:
            features = extractor.execute(image, mask, label=1)
        except Exception:
            continue
        for key, value in features.items():
            if key.startswith("diagnostics_"):
                continue
            if isinstance(value, (int, float, np.floating, np.integer)):
                row[f"{region}__{key}"] = float(value)
            elif isinstance(value, np.ndarray) and value.size == 1:
                row[f"{region}__{key}"] = float(value)
    return row


def _worker(patient: dict) -> dict:
    try:
        return extract_patient(patient)
    except Exception:
        return {
            "patient_id": patient["patient_id"],
            "record_id": patient["record_id"],
            "_error": traceback.format_exc(limit=3),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    frames = []
    for split in ("train", "val", "test"):
        with open(paths.MANIFEST_DIR / f"{split}.json") as handle:
            for patient in json.load(handle)["patients"]:
                frames.append({**patient, "split": split})
    if args.limit:
        frames = frames[: args.limit]

    print(f"Extracting radiomics for {len(frames)} patients with {args.workers} workers")
    rows, failures = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_worker, p): p for p in frames}
        for done, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            patient = futures[future]
            row["split"] = patient["split"]
            row["label"] = min(int(patient["label"]), 1)
            if "_error" in row:
                failures.append(row)
            rows.append(row)
            if done % 25 == 0 or done == len(frames):
                print(f"  {done}/{len(frames)}")

    table = pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)
    destination = args.output or (paths.CACHE_ROOT / "radiomics_features.csv")
    table.to_csv(destination, index=False)

    feature_columns = [c for c in table.columns if "__" in c]
    print(f"\n{len(table)} patients, {len(feature_columns)} features -> {destination}")
    if failures:
        print(f"WARNING: {len(failures)} extraction failures")
        for failure in failures[:3]:
            print(f"  {failure['patient_id']}: {failure['_error'].splitlines()[-1]}")


if __name__ == "__main__":
    main()
