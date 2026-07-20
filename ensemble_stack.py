"""
Combine several base models into one prediction via a stacked meta-learner.

No single arm in the ablation grid reached AUC 0.80: the best single arms
(mask/dinov3-small transformer, DenseNet-121 on ctxmask, radiomics+clinical
LASSO) cluster at 0.75-0.77, each drawing on a different signal (learned
imaging features, hand-crafted texture descriptors, lab values). Stacking is
the standard way to combine models like this when they are not perfectly
correlated: fit a meta-learner on each base model's *validation* predictions
(never touched during their own training or their own threshold selection),
then apply it to their test predictions.

This is not test-set leakage: the meta-learner never sees a test label. It is,
however, a second-order location where val could be implicitly reused (each
base model already picked its own operating threshold on val) -- see the
correlation diagnostic this script prints, and treat the stacked result with
the same significance caveats as every other arm.

Usage:
    python ensemble_stack.py --arms mask__dinov3-small__seed42 \\
        cnn3d-densenet121__ctxmask__seed42 radiomics+clinical__lasso clinical__random_forest
    python ensemble_stack.py --average-only --arms ...   # simple mean, no meta-learner
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

import evaluation
import paths


def locate_predictions(arm: str) -> tuple[Path, Path]:
    """Find an arm's test predictions and, if present, val predictions."""
    for root in (paths.RESULTS_ROOT / "arms", paths.RESULTS_ROOT / "baselines"):
        test_path = root / f"predictions_{arm}.npz"
        if test_path.is_file():
            val_path = root / f"valpreds_{arm}.npz"
            return test_path, val_path if val_path.is_file() else None
    raise FileNotFoundError(f"No predictions_{arm}.npz under results/arms or results/baselines")


def load_arm(arm: str) -> dict:
    """Load an arm's val and test predictions, aligned by patient ID."""
    test_path, val_path = locate_predictions(arm)
    test_data = np.load(test_path, allow_pickle=True)

    if "val_y_score" in test_data:  # tabular baselines store both in one file
        val = {
            "patient_ids": test_data["val_patient_ids"],
            "y_true": test_data["val_y_true"],
            "y_score": test_data["val_y_score"],
        }
    elif val_path is not None:
        val_data = np.load(val_path, allow_pickle=True)
        val = {k: val_data[k] for k in ("patient_ids", "y_true", "y_score")}
    else:
        raise FileNotFoundError(
            f"No validation predictions for {arm}. For a transformer/CNN checkpoint, run:\n"
            f"  python revalidate.py --checkpoint <path to checkpoint_{arm}.pt> "
            f"--kind {'cnn3d' if arm.startswith('cnn3d') else 'transformer'}"
        )

    return {
        "arm": arm,
        "val": val,
        "test": {"patient_ids": test_data["patient_ids"], "y_true": test_data["y_true"],
                 "y_score": test_data["y_score"]},
    }


def align(arms_data: list[dict], split: str) -> tuple[np.ndarray, np.ndarray, list]:
    """Stack per-arm scores into a matrix aligned on a common patient order."""
    reference_ids = list(arms_data[0][split]["patient_ids"])
    y_true = None
    columns = []
    for entry in arms_data:
        ids = list(entry[split]["patient_ids"])
        if set(ids) != set(reference_ids):
            raise ValueError(
                f"{entry['arm']} {split} patients differ from {arms_data[0]['arm']}: "
                f"{set(reference_ids) ^ set(ids)}"
            )
        order = {pid: i for i, pid in enumerate(ids)}
        index = np.array([order[pid] for pid in reference_ids])
        columns.append(entry[split]["y_score"][index])
        if y_true is None:
            y_true = entry[split]["y_true"][index]
    return np.column_stack(columns), y_true, reference_ids


def simplex_grid(n_arms: int, step: float = 0.05) -> np.ndarray:
    """Every non-negative weight vector summing to 1 on a fixed-step grid."""
    ticks = np.round(np.arange(0, 1 + 1e-9, step), 4)
    grid = []
    for combo in itertools.product(ticks, repeat=n_arms - 1):
        remainder = round(1 - sum(combo), 4)
        if 0 <= remainder <= 1:
            grid.append((*combo, remainder))
    return np.array(grid)


def fit_weights_on_validation(val_scores: np.ndarray, val_true: np.ndarray, step: float = 0.05) -> np.ndarray:
    """
    Grid-search combination weights, selected by validation AUC only.

    This is the only place weights are chosen -- test is never consulted, so
    whatever the resulting test-set metrics are, they are not the product of
    picking-the-best-of-many-things-tried-against-test.
    """
    import evaluation

    weights = simplex_grid(val_scores.shape[1], step=step)
    aucs = np.array([
        evaluation.compute_metrics(val_true, val_scores @ w)["roc_auc"] for w in weights
    ])
    return weights[np.argmax(aucs)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", required=True, help="Arm names to combine.")
    parser.add_argument("--average-only", action="store_true",
                        help="Unweighted mean of scores instead of a fit meta-learner.")
    parser.add_argument("--weighted", action="store_true",
                        help="Grid-search combination weights on validation AUC only "
                             "(the only leak-free way to consider more than one weighting: "
                             "the search objective is val AUC, test is touched exactly once "
                             "with the resulting weights).")
    parser.add_argument("--weight-step", type=float, default=0.05,
                        help="Grid granularity for --weighted.")
    parser.add_argument("--target-recall", type=float, default=None,
                        help="Pick the threshold on validation with this minimum recall "
                             "(best achievable specificity) instead of Youden's J.")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    arms_data = [load_arm(arm) for arm in args.arms]
    val_scores, val_true, val_ids = align(arms_data, "val")
    test_scores, test_true, test_ids = align(arms_data, "test")

    print(f"Combining {len(args.arms)} arms: {', '.join(args.arms)}")
    print(f"val n={len(val_ids)}  test n={len(test_ids)}")

    correlation = np.corrcoef(val_scores.T)
    print("\nPairwise correlation of base-model scores on validation "
          "(low = complementary signal, worth stacking; high = redundant):")
    for i, arm_i in enumerate(args.arms):
        for j, arm_j in enumerate(args.arms):
            if j > i:
                print(f"  {arm_i:45s} vs {arm_j:45s}  r={correlation[i, j]:.3f}")

    for i, arm in enumerate(args.arms):
        val_auc = evaluation.compute_metrics(val_true, val_scores[:, i])["roc_auc"]
        print(f"  base {arm:45s} val_auc {val_auc:.3f}")

    weights = None
    if args.average_only:
        val_combined = val_scores.mean(axis=1)
        test_combined = test_scores.mean(axis=1)
        meta = None
    elif args.weighted:
        weights = fit_weights_on_validation(val_scores, val_true, step=args.weight_step)
        val_combined = val_scores @ weights
        test_combined = test_scores @ weights
        meta = None
        print(f"\nValidation-selected weights: {dict(zip(args.arms, weights.round(3)))}")
    else:
        # Meta-learner fit on val (out-of-sample for every base model), never
        # on test. L2-regularized so it can't just pick the single best base
        # model and overfit the small validation set (n=64).
        meta = LogisticRegression(C=1.0, max_iter=2000)
        meta.fit(val_scores, val_true)
        val_combined = meta.predict_proba(val_scores)[:, 1]
        test_combined = meta.predict_proba(test_scores)[:, 1]
        print(f"\nMeta-learner weights: {dict(zip(args.arms, meta.coef_[0].round(3)))}")

    if args.target_recall is not None:
        threshold = evaluation.recall_threshold(val_true, val_combined, args.target_recall)
    else:
        threshold = evaluation.youden_threshold(val_true, val_combined)
    bootstrap = evaluation.bootstrap_metrics(
        test_true, test_combined, threshold=threshold,
        n_iterations=args.bootstrap, seed=args.seed,
    )

    kind = "average" if args.average_only else "weighted" if args.weighted else "stacked"
    threshold_suffix = f"__recall{args.target_recall}" if args.target_recall is not None else ""
    arm_name = f"ensemble-{kind}__" + "+".join(a.split("__")[0] for a in args.arms) + threshold_suffix
    output_dir = Path(args.output_dir) if args.output_dir else paths.RESULTS_ROOT / "ensembles"
    output_dir.mkdir(parents=True, exist_ok=True)

    if weights is not None:
        combination_weights = dict(zip(args.arms, weights.round(4).tolist()))
    elif meta is not None:
        combination_weights = dict(zip(args.arms, meta.coef_[0].tolist()))
    else:
        combination_weights = None

    np.savez(
        output_dir / f"predictions_{arm_name}.npz",
        patient_ids=np.array(test_ids), y_true=test_true, y_score=test_combined, threshold=threshold,
    )
    result = {
        "arm": arm_name, "family": "ensemble", "kind": kind, "base_arms": args.arms,
        "threshold": float(threshold),
        "combination_weights": combination_weights,
        "val_correlation": correlation.tolist(),
        "metrics": bootstrap,
    }
    with open(output_dir / f"results_{arm_name}.json", "w") as handle:
        json.dump(result, handle, indent=1, default=float)

    print(f"\n{arm_name}:")
    for name, value in evaluation.summarize(bootstrap).items():
        print(f"  {name:20s} {value}")
    print(f"\nWrote {output_dir / f'results_{arm_name}.json'}")


if __name__ == "__main__":
    main()
