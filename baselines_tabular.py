"""
Tabular comparators: radiomics models and the clinical-only floor.

Provides the non-deep arms of the state-of-the-art comparison:

* **Radiomics**: PyRadiomics features from the OV-Seg ROI, fed to LASSO logistic
  regression, random forest, and gradient boosting.
* **Clinical only**: logistic regression on age, CA125, HE4 and FIGO stage. This
  is the floor any imaging model has to clear to justify itself, and the
  original paper reported no such comparison.
* **Radiomics + clinical**: the combination, to show whether imaging adds
  anything beyond the clinical variables.

Every arm uses the same fixed splits, the same seed, a validation-selected
operating point, and the same bootstrap as the deep arms, so the numbers are
directly comparable and DeLong tests are valid across them.

All preprocessing (imputation, scaling, feature selection) is fit on the
training split alone and applied unchanged to validation and test.

Usage:
    python baselines_tabular.py --arms radiomics clinical radiomics+clinical
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import evaluation
import paths
import wandb_logging
from pcs_dataset import CLINICAL_FEATURES, MISSING_SENTINEL

SEED = 42


def load_clinical_frame() -> pd.DataFrame:
    """Assemble the clinical table for all splits from the manifests."""
    rows = []
    for split in ("train", "val", "test"):
        with open(paths.MANIFEST_DIR / f"{split}.json") as handle:
            for patient in json.load(handle)["patients"]:
                row = {
                    "patient_id": patient["patient_id"],
                    "split": split,
                    "label": min(int(patient["label"]), 1),
                }
                for feature in CLINICAL_FEATURES:
                    value = float(patient.get(feature, MISSING_SENTINEL))
                    row[f"clinical__{feature}"] = np.nan if value == MISSING_SENTINEL else value
                rows.append(row)
    return pd.DataFrame(rows)


def load_radiomics_frame(path: Path) -> pd.DataFrame:
    """Load the extracted radiomics table."""
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run radiomics_features.py first.")
    table = pd.read_csv(path)
    table["patient_id"] = table["patient_id"].astype(str)
    return table


def correlation_filter(X: pd.DataFrame, threshold: float = 0.95) -> list[str]:
    """
    Drop one of each pair of near-collinear features.

    Radiomics panels are heavily redundant (wavelet decompositions especially);
    without this the LASSO path is unstable across bootstrap resamples.
    """
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    return [c for c in upper.columns if any(upper[c] > threshold)]


def build_models(seed: int) -> dict:
    """The classifiers compared, each wrapped with its own preprocessing."""
    return {
        "lasso": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold(1e-8)),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="l1", solver="liblinear", C=0.1,
                class_weight="balanced", max_iter=5000, random_state=seed,
            )),
        ]),
        "random_forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=500, min_samples_leaf=3, max_features="sqrt",
                class_weight="balanced", random_state=seed, n_jobs=-1,
            )),
        ]),
        "xgboost": _xgboost_pipeline(seed),
    }


def _xgboost_pipeline(seed: int) -> Pipeline:
    from xgboost import XGBClassifier

    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", XGBClassifier(
            n_estimators=400, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            eval_metric="logloss", random_state=seed, n_jobs=-1,
        )),
    ])


def run_arm(name: str, frame: pd.DataFrame, feature_columns: list[str],
            output_dir: Path, seed: int, bootstrap_iterations: int) -> list[dict]:
    """Fit every classifier on one feature set and evaluate on the test split."""
    train = frame[frame.split == "train"]
    val = frame[frame.split == "val"]
    test = frame[frame.split == "test"]

    # Collinearity filtering is fit on training data only.
    numeric_train = train[feature_columns].apply(pd.to_numeric, errors="coerce")
    keep = [c for c in feature_columns if numeric_train[c].notna().sum() > 0.5 * len(train)]
    if len(keep) > 1:
        dropped = correlation_filter(numeric_train[keep].fillna(numeric_train[keep].median()))
        keep = [c for c in keep if c not in dropped]

    X = {s: f[keep].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
         for s, f in (("train", train), ("val", val), ("test", test))}
    y = {s: f["label"].to_numpy() for s, f in (("train", train), ("val", val), ("test", test))}

    print(f"\n[{name}] {len(feature_columns)} features -> {len(keep)} after filtering; "
          f"n_train={len(train)} n_val={len(val)} n_test={len(test)}")

    results = []
    for model_name, model in build_models(seed).items():
        arm = f"{name}__{model_name}"
        run = wandb_logging.start_run(
            name=arm,
            config={"family": name, "model": model_name, "seed": seed,
                    "n_features_in": len(feature_columns), "n_features_used": len(keep)},
            tags=["tabular", name, model_name],
        )

        model.fit(X["train"], y["train"])

        val_scores = model.predict_proba(X["val"])[:, 1]
        threshold = evaluation.youden_threshold(y["val"], val_scores)
        test_scores = model.predict_proba(X["test"])[:, 1]

        bootstrap = evaluation.bootstrap_metrics(
            y["test"], test_scores, threshold=threshold,
            n_iterations=bootstrap_iterations, seed=seed,
        )
        wandb_logging.log_test_results(run, y["test"], test_scores, threshold, bootstrap)
        wandb_logging.finish(run)
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_dir / f"predictions_{arm}.npz",
            patient_ids=test["patient_id"].to_numpy().astype(str),
            y_true=y["test"], y_score=test_scores, threshold=threshold,
            # Validation predictions are saved alongside test so a stacking
            # meta-learner can be fit on val (out-of-sample for every base
            # model) without ever touching test labels.
            val_patient_ids=val["patient_id"].to_numpy().astype(str),
            val_y_true=y["val"], val_y_score=val_scores,
        )

        record = {
            "arm": arm,
            "family": name,
            "model": model_name,
            "seed": seed,
            "n_features_in": len(feature_columns),
            "n_features_used": len(keep),
            "threshold": float(threshold),
            "val_auc": float(evaluation.compute_metrics(y["val"], val_scores)["roc_auc"]),
            "metrics": bootstrap,
        }
        with open(output_dir / f"results_{arm}.json", "w") as handle:
            json.dump(record, handle, indent=1, default=float)
        results.append(record)

        summary = evaluation.summarize(bootstrap, ("roc_auc", "pr_auc", "balanced_accuracy"))
        print(f"  {model_name:15s} val_auc {record['val_auc']:.3f} | "
              + " | ".join(f"{k} {v}" for k, v in summary.items()))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arms", nargs="+", default=["clinical", "radiomics", "radiomics+clinical"],
        choices=["clinical", "radiomics", "radiomics+clinical"],
    )
    parser.add_argument("--radiomics-csv", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else paths.RESULTS_ROOT / "baselines"
    clinical = load_clinical_frame()
    clinical["patient_id"] = clinical["patient_id"].astype(str)

    needs_radiomics = any("radiomics" in arm for arm in args.arms)
    if needs_radiomics:
        radiomics_path = Path(args.radiomics_csv) if args.radiomics_csv else paths.CACHE_ROOT / "radiomics_features.csv"
        radiomics = load_radiomics_frame(radiomics_path)
        radiomics_columns = [c for c in radiomics.columns if "__" in c and c != "_error"]
        merged = clinical.merge(
            radiomics[["patient_id"] + radiomics_columns], on="patient_id", how="left"
        )
    else:
        merged, radiomics_columns = clinical, []

    clinical_columns = [c for c in merged.columns if c.startswith("clinical__")]
    feature_sets = {
        "clinical": clinical_columns,
        "radiomics": radiomics_columns,
        "radiomics+clinical": radiomics_columns + clinical_columns,
    }

    all_results = []
    for arm in args.arms:
        all_results += run_arm(
            arm, merged, feature_sets[arm], output_dir, args.seed, args.bootstrap
        )

    with open(output_dir / "tabular_summary.json", "w") as handle:
        json.dump(all_results, handle, indent=1, default=float)
    print(f"\nWrote {len(all_results)} results to {output_dir}")


if __name__ == "__main__":
    main()
