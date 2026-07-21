"""
Re-derive the leak-free ensemble recipe (REVISION.md ss7.2) inside nested
cross-validation across all 465 patients.

ss7.2 found a three-arm average -- mask/dinov3-small (transformer) +
clinical/random_forest + radiomics+clinical/lasso, equal-weighted, threshold
chosen on validation for recall >= 0.86 -- reaching test AUC 0.807 [0.695-
0.891] on the fixed 75-patient test split. That number came with a stated
caveat: reaching that specific arm/combination choice involved comparing
roughly ten configurations against *test* AUC before settling on it, which is
model selection against the test set even though the final combination rule
(equal weights) does not itself fit on test labels.

This script does not repeat that search. The recipe is fixed exactly as
chosen in ss7.2 (same three arms, same equal-weight average, same recall-0.86
threshold rule) and is re-fit inside stratified K-fold cross-validation over
the full 465-patient cohort:

    for each outer fold:
        outer_train  = 4/5 of the patients (stratified)
        outer_test   = the held-out 1/5, touched only for the final score
        inner_train, inner_val = split of outer_train, in the same ~84/16
            ratio as the original 326/64 train/val split
        fit all three arms on inner_train
        pick the decision threshold on inner_val (recall >= target)
        score outer_test -- never used for fitting, thresholding, or any
            choice at all

Every patient ends up in exactly one outer_test fold, so pooling the folds'
predictions gives one prediction per patient across all 465 -- an unbiased,
leak-free estimate that also fixes the small-test-set problem the original
75-patient evaluation had (see REVISION.md ss6.3).

What this is not: a search over which arms/combination/threshold rule to use.
That choice is inherited from ss7.2 and held fixed. There is also no inner
hyperparameter grid -- every model's hyperparameters are the fixed values
already used throughout the revision (config_revision.yaml for the
transformer, baselines_tabular.build_models for the tabular arms) -- so the
inner split's only job is early stopping (transformer) and threshold
selection, not model selection, and a single inner split suffices for that.

Usage:
    python nested_cv_ensemble.py --outer-folds 5
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader

import evaluation
import paths
import pcs_dataset
from baselines_tabular import build_models, correlation_filter, load_clinical_frame, load_radiomics_frame
from feature_dataset import FeatureDataset
from model import PCSHead
from seeding import seed_worker, seeded_generator, set_seed
from train_head import infer as infer_transformer

VARIANT = "mask"
BACKBONE = "dinov3-small"
# Matches the original 326/64 train/val ratio, so the inner split reproduces
# the same effective training-set size the single-split grid used.
INNER_VAL_FRACTION = 64 / (326 + 64)


def load_all_patients() -> list[dict]:
    """All 465 patients across the original train/val/test manifests, merged."""
    patients = []
    for split in ("train", "val", "test"):
        with open(paths.MANIFEST_DIR / f"{split}.json") as handle:
            patients += json.load(handle)["patients"]
    return patients


def load_tabular_table() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Clinical + radiomics feature table for all 465 patients."""
    clinical = load_clinical_frame()
    clinical["patient_id"] = clinical["patient_id"].astype(str)
    radiomics = load_radiomics_frame(paths.CACHE_ROOT / "radiomics_features.csv")
    radiomics_columns = [c for c in radiomics.columns if "__" in c and c != "_error"]
    merged = clinical.merge(radiomics[["patient_id"] + radiomics_columns], on="patient_id", how="left")
    clinical_columns = [c for c in merged.columns if c.startswith("clinical__")]
    return merged, clinical_columns, radiomics_columns


def fit_tabular_arm(
    model_key: str, frame: pd.DataFrame, feature_columns: list[str],
    train_ids: list[str], val_ids: list[str], test_ids: list[str], seed: int,
) -> dict:
    """
    Fit one tabular classifier on a fold's inner_train, exactly mirroring
    ``baselines_tabular.run_arm``: missingness filter and correlation filter
    fit on inner_train only, applied unchanged to inner_val and outer_test.
    """
    train_df = frame[frame.patient_id.isin(train_ids)]
    val_df = frame[frame.patient_id.isin(val_ids)]
    test_df = frame[frame.patient_id.isin(test_ids)]

    numeric_train = train_df[feature_columns].apply(pd.to_numeric, errors="coerce")
    keep = [c for c in feature_columns if numeric_train[c].notna().sum() > 0.5 * len(train_df)]
    if len(keep) > 1:
        dropped = correlation_filter(numeric_train[keep].fillna(numeric_train[keep].median()))
        keep = [c for c in keep if c not in dropped]

    def matrix(df: pd.DataFrame) -> np.ndarray:
        return df[keep].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    model = build_models(seed)[model_key]
    model.fit(matrix(train_df), train_df["label"].to_numpy())

    def score(df: pd.DataFrame) -> dict:
        return {
            "patient_ids": df["patient_id"].to_numpy().astype(str),
            "y_true": df["label"].to_numpy(),
            "y_score": model.predict_proba(matrix(df))[:, 1],
        }

    return {"val": score(val_df), "test": score(test_df), "n_features_used": len(keep)}


def train_transformer_arm(
    config: dict, seed: int, device: torch.device,
    train_patients: list[dict], val_patients: list[dict], test_patients: list[dict],
) -> dict:
    """
    Train the mask/dinov3-small transformer head on a fold's inner_train,
    early-stopping and picking the checkpoint on inner_val -- the same
    training loop as ``train_head.train_arm``, adapted to run over explicit
    patient subsets instead of the fixed train/val/test manifest files.
    """
    set_seed(seed)
    use_clinical = config["clinical_features"]
    normalizer = pcs_dataset.fit_normalizer(train_patients, mode="fixed") if use_clinical else None

    datasets = {
        "train": FeatureDataset(patients=train_patients, variant=VARIANT, backbone=BACKBONE,
                                clinical_normalizer=normalizer, use_clinical=use_clinical, excluded_years=()),
        "val": FeatureDataset(patients=val_patients, variant=VARIANT, backbone=BACKBONE,
                              clinical_normalizer=normalizer, use_clinical=use_clinical, excluded_years=()),
        "test": FeatureDataset(patients=test_patients, variant=VARIANT, backbone=BACKBONE,
                               clinical_normalizer=normalizer, use_clinical=use_clinical, excluded_years=()),
    }
    generator = seeded_generator(seed)
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=config["batch_size"], shuffle=True,
                            drop_last=True, num_workers=0, generator=generator, worker_init_fn=seed_worker),
        "val": DataLoader(datasets["val"], batch_size=64, shuffle=False),
        "test": DataLoader(datasets["test"], batch_size=64, shuffle=False),
    }

    run_config = dict(config)
    run_config["clinical_input_dim"] = datasets["train"].clinical_dim
    model = PCSHead(run_config, datasets["train"].feature_dim).to(device)

    pos_weight = torch.tensor([datasets["train"].pos_weight()], device=device)
    criterion = (
        nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        if config["loss_function"] == "WBCE"
        else nn.BCEWithLogitsLoss()
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=1e-8)
    accumulation = max(int(config.get("accumulation_steps", 1)), 1)
    patience = config["early_stopping_patience"]
    best = {"val_auc": -np.inf, "epoch": -1, "state": None}
    stale = 0

    for epoch in range(config["epochs"]):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loaders["train"]):
            clinical = batch["clinical_features"].to(device) if use_clinical else None
            logits, _, _ = model(batch["features"].to(device), clinical)
            labels = batch["label"][:, 1].to(device).unsqueeze(1)
            loss = criterion(logits, labels)
            (loss / accumulation).backward()
            if (step + 1) % accumulation == 0 or (step + 1) == len(loaders["train"]):
                nn.utils.clip_grad_norm_(model.parameters(), config.get("grad_clip", 1.0))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        val_labels, val_probs, _ = infer_transformer(model, loaders["val"], device, use_clinical)
        val_auc = evaluation.compute_metrics(val_labels, val_probs)["roc_auc"]
        if val_auc > best["val_auc"]:
            best = {"val_auc": float(val_auc), "epoch": epoch,
                   "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])

    val_labels, val_probs, val_ids = infer_transformer(model, loaders["val"], device, use_clinical)
    test_labels, test_probs, test_ids = infer_transformer(model, loaders["test"], device, use_clinical)
    return {
        "val": {"patient_ids": np.array(val_ids), "y_true": val_labels, "y_score": val_probs},
        "test": {"patient_ids": np.array(test_ids), "y_true": test_labels, "y_score": test_probs},
        "best_epoch": best["epoch"], "best_val_auc": best["val_auc"],
    }


def align(arm_results: list[dict], split: str) -> tuple[np.ndarray, np.ndarray, list]:
    """Stack per-arm scores into a matrix aligned on a common patient order."""
    reference_ids = list(arm_results[0][split]["patient_ids"])
    columns, y_true = [], None
    for entry in arm_results:
        ids = list(entry[split]["patient_ids"])
        if set(ids) != set(reference_ids):
            raise ValueError(f"{split} patient sets differ between arms: {set(reference_ids) ^ set(ids)}")
        order = {pid: i for i, pid in enumerate(ids)}
        index = np.array([order[pid] for pid in reference_ids])
        columns.append(entry[split]["y_score"][index])
        if y_true is None:
            y_true = entry[split]["y_true"][index]
    return np.column_stack(columns), y_true, reference_ids


def run_fold(
    fold_idx: int, config: dict, seed: int, device: torch.device, target_recall: float,
    inner_train_patients: list[dict], inner_val_patients: list[dict], outer_test_patients: list[dict],
    table: pd.DataFrame, clinical_columns: list[str], radiomics_columns: list[str],
) -> dict:
    inner_train_ids = [p["patient_id"] for p in inner_train_patients]
    inner_val_ids = [p["patient_id"] for p in inner_val_patients]
    outer_test_ids = [p["patient_id"] for p in outer_test_patients]

    started = time.time()
    transformer = train_transformer_arm(
        config, seed, device, inner_train_patients, inner_val_patients, outer_test_patients,
    )
    clinical_rf = fit_tabular_arm(
        "random_forest", table, clinical_columns, inner_train_ids, inner_val_ids, outer_test_ids, seed,
    )
    radiomics_clinical_lasso = fit_tabular_arm(
        "lasso", table, radiomics_columns + clinical_columns, inner_train_ids, inner_val_ids, outer_test_ids, seed,
    )
    arms = [transformer, clinical_rf, radiomics_clinical_lasso]
    arm_names = ["mask__dinov3-small", "clinical__random_forest", "radiomics+clinical__lasso"]

    val_scores, val_true, val_ids = align(arms, "val")
    test_scores, test_true, test_ids = align(arms, "test")

    val_combined = val_scores.mean(axis=1)
    test_combined = test_scores.mean(axis=1)
    threshold = evaluation.recall_threshold(val_true, val_combined, target_recall)
    test_pred = (test_combined >= threshold).astype(int)

    correlation = np.corrcoef(val_scores.T)
    base_val_aucs = [
        float(evaluation.compute_metrics(val_true, val_scores[:, i])["roc_auc"]) for i in range(len(arms))
    ]
    fold_metrics = evaluation.compute_metrics(test_true, test_combined, y_pred=test_pred)

    print(
        f"  fold {fold_idx}: n_inner_train={len(inner_train_ids)} n_inner_val={len(inner_val_ids)} "
        f"n_outer_test={len(outer_test_ids)}  transformer best_epoch={transformer['best_epoch']} "
        f"val_auc={transformer['best_val_auc']:.3f}  ({time.time() - started:.0f}s)"
    )
    print(f"    base val AUCs: {dict(zip(arm_names, [round(a, 3) for a in base_val_aucs]))}")
    print(f"    threshold={threshold:.3f}  fold test AUC={fold_metrics['roc_auc']:.3f}  "
          f"recall={fold_metrics['recall']:.3f}  specificity={fold_metrics['specificity']:.3f}")

    return {
        "fold": fold_idx,
        "n_inner_train": len(inner_train_ids),
        "n_inner_val": len(inner_val_ids),
        "n_outer_test": len(outer_test_ids),
        "transformer_best_epoch": transformer["best_epoch"],
        "transformer_best_val_auc": transformer["best_val_auc"],
        "base_val_aucs": dict(zip(arm_names, base_val_aucs)),
        "val_correlation": correlation.tolist(),
        "threshold": float(threshold),
        "fold_test_metrics": {k: v for k, v in fold_metrics.items()},
        "test_patient_ids": list(test_ids),
        "test_y_true": test_true.tolist(),
        "test_y_score": test_combined.tolist(),
        "test_y_pred": test_pred.tolist(),
        "tabular_n_features_used": {
            "clinical__random_forest": clinical_rf["n_features_used"],
            "radiomics+clinical__lasso": radiomics_clinical_lasso["n_features_used"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--config", default="config_revision.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-recall", type=float, default=0.86)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    with open(args.config) as handle:
        config = yaml.safe_load(handle)

    device = torch.device(args.device)
    output_dir = Path(args.output_dir) if args.output_dir else paths.RESULTS_ROOT / "nested_cv"
    output_dir.mkdir(parents=True, exist_ok=True)

    patients = load_all_patients()
    patients_by_id = {p["patient_id"]: p for p in patients}
    patient_ids = np.array([p["patient_id"] for p in patients])
    labels = np.array([min(int(p["label"]), 1) for p in patients])
    print(f"{len(patients)} patients total, {labels.sum()} positive ({labels.mean():.1%})")

    table, clinical_columns, radiomics_columns = load_tabular_table()

    outer_cv = StratifiedKFold(n_splits=args.outer_folds, shuffle=True, random_state=args.seed)
    fold_results = []
    for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(patient_ids, labels)):
        outer_train_ids = patient_ids[outer_train_idx]
        outer_train_labels = labels[outer_train_idx]
        outer_test_ids = patient_ids[outer_test_idx]

        inner_train_ids, inner_val_ids = train_test_split(
            outer_train_ids, test_size=INNER_VAL_FRACTION,
            stratify=outer_train_labels, random_state=args.seed + fold_idx,
        )

        fold_result = run_fold(
            fold_idx, config, args.seed, device, args.target_recall,
            [patients_by_id[pid] for pid in inner_train_ids],
            [patients_by_id[pid] for pid in inner_val_ids],
            [patients_by_id[pid] for pid in outer_test_ids],
            table, clinical_columns, radiomics_columns,
        )
        fold_results.append(fold_result)

    with open(output_dir / "per_fold.json", "w") as handle:
        json.dump(fold_results, handle, indent=1, default=float)

    # Pool every fold's held-out predictions: 465 patients, each scored by a
    # model/threshold that never saw them during fitting or thresholding.
    pooled_ids = np.concatenate([f["test_patient_ids"] for f in fold_results])
    pooled_true = np.concatenate([f["test_y_true"] for f in fold_results]).astype(int)
    pooled_score = np.concatenate([f["test_y_score"] for f in fold_results]).astype(float)
    pooled_pred = np.concatenate([f["test_y_pred"] for f in fold_results]).astype(int)
    pooled_fold = np.concatenate([[f["fold"]] * f["n_outer_test"] for f in fold_results])
    assert len(pooled_ids) == len(patients), f"{len(pooled_ids)} pooled != {len(patients)} patients"
    assert len(set(pooled_ids.tolist())) == len(patients), "duplicate patient in pooled predictions"

    bootstrap = evaluation.bootstrap_metrics(
        pooled_true, pooled_score, y_pred=pooled_pred,
        n_iterations=args.bootstrap, seed=args.seed,
    )

    fold_aucs = [f["fold_test_metrics"]["roc_auc"] for f in fold_results]
    result = {
        "recipe": "mask/dinov3-small (transformer) + clinical/random_forest + radiomics+clinical/lasso, "
                  f"equal-weighted average, threshold = recall_threshold(val, combined, {args.target_recall})",
        "outer_folds": args.outer_folds,
        "inner_val_fraction": INNER_VAL_FRACTION,
        "seed": args.seed,
        "target_recall": args.target_recall,
        "n_patients": len(patients),
        "fold_test_auc_mean": float(np.mean(fold_aucs)),
        "fold_test_auc_std": float(np.std(fold_aucs)),
        "fold_test_aucs": fold_aucs,
        "pooled_metrics": bootstrap,
    }
    with open(output_dir / "pooled_results.json", "w") as handle:
        json.dump(result, handle, indent=1, default=float)
    np.savez(
        output_dir / "pooled_predictions.npz",
        patient_ids=pooled_ids, y_true=pooled_true, y_score=pooled_score,
        y_pred=pooled_pred, fold=pooled_fold,
    )

    print(f"\nPer-fold test AUC: {fold_aucs}")
    print(f"  mean {result['fold_test_auc_mean']:.4f}  std {result['fold_test_auc_std']:.4f}")
    print(f"\nPooled ({len(patients)} patients, each held out exactly once):")
    for name, value in evaluation.summarize(bootstrap).items():
        print(f"  {name:20s} {value}")
    print(f"\nWrote {output_dir / 'pooled_results.json'}, per_fold.json, pooled_predictions.npz")


if __name__ == "__main__":
    main()
