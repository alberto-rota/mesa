"""Re-run the tabular / radiomics baselines under the maskoh CV protocol.

The published tabular baselines (`baselines_tabular.py`) train on train-only
(326) and threshold on val -- not comparable to the maskoh CV result, which
pools train+val (390), takes 5-fold out-of-fold (OOF) probabilities on that
pool, and refits on all 390 for the single test scoring. This script reruns
clinical / radiomics / radiomics+clinical (lasso, random forest, xgboost) under
that *identical* protocol -- same 390 pool, same StratifiedKFold(5, seed 0),
same 75-patient test -- so every number is directly comparable to ours and
paired DeLong is valid on both the 75-patient test and the 390-patient OOF.

Output per arm (results/baselines_cv/cv_predictions_<arm>.npz) matches the
maskoh npz layout: oof_ids/oof_y/oof_probs + test_ids/test_y/test_probs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import evaluation
import paths
from baselines_tabular import build_models, correlation_filter, load_clinical_frame
from train_maskoh_cv import load_records, pool_labels

SEED = 42


def radiomics_columns_frame():
    csv = paths.CACHE_ROOT / "radiomics_features.csv"
    r = pd.read_csv(csv)
    r["patient_id"] = r["patient_id"].astype(str)
    cols = [c for c in r.columns if "__" in c and c != "_error"]
    return r, cols


def build_frame():
    """One row per patient with clinical + radiomics columns, keyed by id."""
    clin = load_clinical_frame()
    clin["patient_id"] = clin["patient_id"].astype(str)
    rad, rad_cols = radiomics_columns_frame()
    merged = clin.merge(rad[["patient_id"] + rad_cols], on="patient_id", how="left")
    clin_cols = [c for c in merged.columns if c.startswith("clinical__")]
    return merged.set_index("patient_id"), clin_cols, rad_cols


def select_features(frame, ids, cols):
    """Column filtering fit on a *training* id list only (no leakage)."""
    tr = frame.loc[ids, cols].apply(pd.to_numeric, errors="coerce")
    keep = [c for c in cols if tr[c].notna().sum() > 0.5 * len(ids)]
    if len(keep) > 1:
        dropped = correlation_filter(tr[keep].fillna(tr[keep].median()))
        keep = [c for c in keep if c not in dropped]
    return keep


def matrix(frame, ids, cols):
    return frame.loc[ids, cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def run_arm(name, frame, cols, pool_ids, pool_y, test_ids, test_y, seed, folds):
    """5-fold OOF on the pool + refit on all pool for test, per classifier."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    out = {}
    for model_name in ("lasso", "random_forest", "xgboost"):
        oof = np.zeros(len(pool_ids))
        for tr_idx, ho_idx in skf.split(np.zeros(len(pool_ids)), pool_y):
            tr_ids = [pool_ids[i] for i in tr_idx]
            ho_ids = [pool_ids[i] for i in ho_idx]
            keep = select_features(frame, tr_ids, cols)
            model = build_models(seed)[model_name]
            model.fit(matrix(frame, tr_ids, keep), pool_y[tr_idx])
            oof[ho_idx] = model.predict_proba(matrix(frame, ho_ids, keep))[:, 1]
        # Refit on all 390 for the test scoring.
        keep = select_features(frame, pool_ids, cols)
        model = build_models(seed)[model_name]
        model.fit(matrix(frame, pool_ids, keep), pool_y)
        test_probs = model.predict_proba(matrix(frame, test_ids, keep))[:, 1]
        arm = f"{name}__{model_name}"
        out[arm] = {"oof_probs": oof, "test_probs": test_probs, "n_features": len(keep)}
        auc_oof = evaluation.compute_metrics(pool_y, oof)["roc_auc"]
        auc_test = evaluation.compute_metrics(test_y, test_probs)["roc_auc"]
        print(f"  {arm:32s} OOF-AUC {auc_oof:.3f}  test-AUC {auc_test:.3f}  ({len(keep)} feats)")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+",
                   default=["clinical", "radiomics", "radiomics+clinical"])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    pool = load_records("train") + load_records("val")
    test = load_records("test")
    pool_ids = [str(r["patient_id"]) for r in pool]
    test_ids = [str(r["patient_id"]) for r in test]
    pool_y = pool_labels(pool)
    test_y = pool_labels(test)
    print(f"pool={len(pool_ids)} ({int(pool_y.sum())} pos)  test={len(test_ids)} "
          f"({int(test_y.sum())} pos)  folds={args.folds}")

    frame, clin_cols, rad_cols = build_frame()
    feature_sets = {"clinical": clin_cols, "radiomics": rad_cols,
                    "radiomics+clinical": rad_cols + clin_cols}

    out_dir = paths.RESULTS_ROOT / "baselines_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    for name in args.arms:
        print(f"\n[{name}] {len(feature_sets[name])} candidate features")
        arms = run_arm(name, frame, feature_sets[name], pool_ids, pool_y,
                       test_ids, test_y, args.seed, args.folds)
        for arm, d in arms.items():
            np.savez(out_dir / f"cv_predictions_{arm}.npz",
                     oof_ids=np.array(pool_ids), oof_y=pool_y, oof_probs=d["oof_probs"],
                     test_ids=np.array(test_ids), test_y=test_y, test_probs=d["test_probs"])
            index[arm] = {"family": name, "n_features": d["n_features"],
                          "oof_auc": float(evaluation.compute_metrics(pool_y, d["oof_probs"])["roc_auc"]),
                          "test_auc": float(evaluation.compute_metrics(test_y, d["test_probs"])["roc_auc"])}
    json.dump(index, open(out_dir / "index.json", "w"), indent=1, default=float)
    print(f"\nwrote {len(index)} arms to {out_dir}")


if __name__ == "__main__":
    main()
