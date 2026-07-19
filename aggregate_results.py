"""
Collect every finished arm into the comparison tables for the revision.

Produces:
    results/summary.csv          one row per arm, metrics with 95% CIs
    results/ablation.csv         input variant x backbone AUC grid
    results/delong.csv           pairwise DeLong tests against a reference arm

All arms are evaluated on the same test patients with the same seed, so the
DeLong test -- which is paired -- is the right comparison rather than checking
whether two confidence intervals overlap.

Usage:
    python aggregate_results.py [--reference mask__google-32__seed42]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import evaluation
import paths

PRIMARY_METRICS = [
    "roc_auc", "pr_auc", "balanced_accuracy", "f1",
    "recall", "specificity", "precision", "npv", "brier",
]


def load_results(results_root: Path) -> list[dict]:
    """Read every results_*.json under the results tree."""
    records = []
    for path in sorted(results_root.rglob("results_*.json")):
        with open(path) as handle:
            record = json.load(handle)
        record["_path"] = str(path)
        record["_predictions"] = str(path.parent / f"predictions_{record['arm']}.npz")
        records.append(record)
    return records


def build_summary(records: list[dict]) -> pd.DataFrame:
    """One row per arm with point estimates and BCa intervals."""
    rows = []
    for record in records:
        metrics = record.get("metrics", {})
        row = {
            "arm": record["arm"],
            "family": record.get("family", "transformer"),
            "variant": record.get("variant", ""),
            "model": record.get("model", record.get("backbone", "")),
            "seed": record.get("seed"),
            "threshold": round(record.get("threshold", np.nan), 4),
            "val_auc": round(record.get("best_val_auc", record.get("val_auc", np.nan)), 4),
        }
        for metric in PRIMARY_METRICS:
            if metric not in metrics:
                continue
            entry = metrics[metric]
            row[metric] = round(entry["estimate"], 4)
            row[f"{metric}_ci"] = evaluation.format_ci(entry)
        rows.append(row)
    frame = pd.DataFrame(rows)
    return frame.sort_values("roc_auc", ascending=False).reset_index(drop=True) if len(frame) else frame


def build_ablation(summary: pd.DataFrame) -> pd.DataFrame:
    """Input variant x backbone grid of test AUC with intervals."""
    transformer = summary[summary.family == "transformer"]
    if transformer.empty:
        return pd.DataFrame()
    return transformer.pivot_table(
        index="variant", columns="model", values="roc_auc", aggfunc="mean"
    ).round(4)


def build_delong(records: list[dict], reference: str) -> pd.DataFrame:
    """Paired DeLong test of every arm against the reference arm."""
    predictions = {}
    for record in records:
        path = Path(record["_predictions"])
        if path.is_file():
            data = np.load(path, allow_pickle=True)
            predictions[record["arm"]] = (data["y_true"], data["y_score"], data["patient_ids"])

    if reference not in predictions:
        available = ", ".join(sorted(predictions)[:5])
        raise SystemExit(f"Reference arm {reference!r} not found. Available: {available} ...")

    ref_true, ref_score, ref_ids = predictions[reference]
    rows = []
    for arm, (y_true, y_score, ids) in sorted(predictions.items()):
        if arm == reference:
            continue
        # Arms must be scored on the same patients in the same order for the
        # paired test to be meaningful.
        if not np.array_equal(ids, ref_ids):
            order = {pid: i for i, pid in enumerate(ids)}
            if set(ids) != set(ref_ids):
                rows.append({"arm": arm, "note": "different test patients; skipped"})
                continue
            index = np.array([order[pid] for pid in ref_ids])
            y_true, y_score = y_true[index], y_score[index]

        test = evaluation.delong_roc_test(y_true, y_score, ref_score)
        rows.append({
            "arm": arm,
            "reference": reference,
            "auc_arm": round(test["auc_a"], 4),
            "auc_reference": round(test["auc_b"], 4),
            "auc_difference": round(test["auc_difference"], 4),
            "z": round(test["z"], 3),
            "p_value": test["p_value"],
        })

    frame = pd.DataFrame(rows)
    if "p_value" in frame.columns:
        frame = frame.sort_values("p_value")
        # Holm-Bonferroni across the family of comparisons to the reference.
        valid = frame["p_value"].notna()
        p_values = frame.loc[valid, "p_value"].to_numpy()
        n = len(p_values)
        adjusted = np.minimum.accumulate(
            np.maximum.accumulate((n - np.arange(n)) * p_values)[::-1]
        )[::-1] if n else p_values
        frame.loc[valid, "p_holm"] = np.clip(
            np.maximum.accumulate((n - np.arange(n)) * p_values), 0, 1
        )
    return frame.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=None)
    parser.add_argument("--reference", default="mask__google-32__seed42",
                        help="Arm to compare everything against (the published configuration).")
    args = parser.parse_args()

    results_root = Path(args.results_root) if args.results_root else paths.RESULTS_ROOT
    records = load_results(results_root)
    if not records:
        raise SystemExit(f"No results found under {results_root}")

    print(f"Found {len(records)} arms under {results_root}\n")
    summary = build_summary(records)
    results_root.mkdir(parents=True, exist_ok=True)

    summary.to_csv(results_root / "summary.csv", index=False)
    display = ["arm", "roc_auc_ci", "pr_auc_ci", "balanced_accuracy_ci"]
    print(summary[[c for c in display if c in summary.columns]].to_string(index=False))

    ablation = build_ablation(summary)
    if not ablation.empty:
        ablation.to_csv(results_root / "ablation.csv")
        print("\nAblation (test ROC AUC):")
        print(ablation.to_string())

    try:
        delong = build_delong(records, args.reference)
        delong.to_csv(results_root / "delong.csv", index=False)
        print(f"\nDeLong vs {args.reference}:")
        print(delong.to_string(index=False))
    except SystemExit as error:
        print(f"\nSkipping DeLong: {error}")

    print(f"\nWrote summary.csv, ablation.csv, delong.csv to {results_root}")


if __name__ == "__main__":
    main()
