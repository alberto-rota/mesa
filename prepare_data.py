"""
Rebuild the train/val/test manifests with paths that actually resolve.

The shipped split JSONs reference ``.pth`` files under ``/home/ffati/DATA/...``
which do not exist. The underlying NIfTI volumes do exist, under
``LS_PCS/<year>/nii/<patient_id>/``, and the ``Record ID`` field maps onto that
layout by dropping the ``IEO`` prefix. This script performs that mapping,
verifies every patient resolves on disk, and writes new manifests that point at
the real NIfTI files plus the cache locations for the preprocessed tensors.

Usage:
    python prepare_data.py [--strict]
"""

import argparse
import json
from collections import Counter

import paths

SPLITS = {
    "train": "train_dataset_ids.json",
    "val": "val_dataset_ids.json",
    "test": "test_dataset_ids.json",
}

# Clinical fields carried through to the new manifests. -1 encodes "missing"
# in the source data and is preserved as-is here; imputation happens at
# training time using training-split statistics only.
CLINICAL_FIELDS = [
    "Age at diagnosis",
    "Charlson Comorbidity Index",
    "BMI (kg/m^2)",
    "CA125 (U/mL)",
    "HE4 (pmol/l)",
    "Ovarian/Peritoneum/Fallopian Tube Cancer FIGO Staging",
]


def resolve_patient_id(record_id: str) -> str:
    """Strip the ``IEO`` prefix to obtain the on-disk folder name."""
    return record_id[3:] if record_id.startswith("IEO") else record_id


def locate(record_id: str, year: int) -> tuple[str, int] | None:
    """
    Find a patient's directory on disk.

    Tries the year recorded in the manifest first, then falls back to scanning
    every year, since the recorded year and the folder the scan was filed under
    do not always agree.
    """
    patient_id = resolve_patient_id(record_id)
    candidate_years = [year] + [y for y in range(2015, 2025) if y != year]
    for candidate in candidate_years:
        directory = paths.patient_dir(candidate, patient_id)
        if (directory / paths.VOLUME_FILENAME).is_file():
            return patient_id, candidate
    return None


def build_split(name: str, filename: str, strict: bool) -> dict:
    """Convert one source split into a manifest with resolvable paths."""
    source = paths.DATA_ROOT / filename
    with open(source) as handle:
        records = json.load(handle)["patients"]

    patients, missing, year_corrections = [], [], 0

    for record in records:
        record_id = record["Record ID"]
        located = locate(record_id, record["year"])
        if located is None:
            missing.append(record_id)
            continue
        patient_id, disk_year = located
        if disk_year != record["year"]:
            year_corrections += 1

        directory = paths.patient_dir(disk_year, patient_id)
        segmentation = directory / paths.OVSEG_SUBDIR / paths.VOLUME_FILENAME
        if not segmentation.is_file():
            missing.append(f"{record_id} (no segmentation)")
            continue

        # "Residual tumor" is ternary (0/1/2) in the source data and is
        # collapsed to binary at training time, matching the original code.
        entry = {
            "record_id": record_id,
            "patient_id": patient_id,
            "year": record["year"],
            "disk_year": disk_year,
            "label": record["Residual tumor"],
            "type_of_surgery": record.get("Type of surgery", -1),
            "ct_nii": str(directory / paths.VOLUME_FILENAME),
            "seg_nii": str(segmentation),
            "cache_dir": str(paths.cache_dir(patient_id)),
        }
        for field in CLINICAL_FIELDS:
            entry[field] = record.get(field, -1)
        patients.append(entry)

    print(f"[{name}] {len(patients)}/{len(records)} resolved", end="")
    if year_corrections:
        print(f", {year_corrections} filed under a different year", end="")
    print(f", labels={dict(sorted(Counter(p['label'] for p in patients).items()))}")
    if missing:
        print(f"[{name}] UNRESOLVED ({len(missing)}): {missing[:10]}")
        if strict:
            raise SystemExit(f"Aborting: {len(missing)} patients missing in {name}")

    return {"split": name, "source": str(source), "patients": patients}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Abort if any patient fails to resolve on disk.",
    )
    args = parser.parse_args()

    paths.MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()

    for name, filename in SPLITS.items():
        manifest = build_split(name, filename, args.strict)
        ids = {p["record_id"] for p in manifest["patients"]}
        overlap = seen & ids
        if overlap:
            raise SystemExit(f"Split leakage: {name} shares {len(overlap)} patients: {sorted(overlap)[:5]}")
        seen |= ids

        destination = paths.MANIFEST_DIR / f"{name}.json"
        with open(destination, "w") as handle:
            json.dump(manifest, handle, indent=1)
        print(f"[{name}] wrote {destination}")

    print(f"\nTotal unique patients across splits: {len(seen)}")


if __name__ == "__main__":
    main()
