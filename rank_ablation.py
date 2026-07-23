"""
Rank the Phase 1 architecture-ablation grid (pooling_type x fusion_type x
loss_function) by validation-only criteria.

Deliberately does not touch test: every arm's `results_*.json` already
carries `best_val_auc` (selection criterion used for early stopping/
checkpointing) and `val_target_score` (evaluation.target_score, computed on
validation at the validation-selected threshold -- see train_head.py). This
script only reads and ranks those, so picking a "winner" here never consults
test performance, matching REVISION.md's stated discipline for every
comparison up to the final, one-time evaluation.

Usage:
    python rank_ablation.py
    python rank_ablation.py --pattern 'mask__*__seed42__*'
"""

import argparse
import json
from pathlib import Path

import pandas as pd

import paths


def load_arms(results_root: Path, pattern: str) -> pd.DataFrame:
    rows = []
    for path in sorted(results_root.glob(f"results_{pattern}.json")):
        with open(path) as handle:
            record = json.load(handle)
        target = record.get("val_target_score", {})
        rows.append({
            "arm": record["arm"],
            "variant": record.get("variant", ""),
            "backbone": record.get("backbone", ""),
            "seed": record.get("seed"),
            "best_val_auc": round(record.get("best_val_auc", float("nan")), 4),
            "val_n_targets_met": target.get("n_met"),
            "val_composite_gap": round(target.get("total_gap", float("nan")), 4) if target else None,
            "test_roc_auc": round(record["metrics"]["roc_auc"]["estimate"], 4) if "metrics" in record else None,
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=None)
    parser.add_argument("--pattern", default="*", help="Glob against results_<pattern>.json under results/arms.")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()

    results_root = Path(args.results_root) if args.results_root else paths.RESULTS_ROOT / "arms"
    frame = load_arms(results_root, args.pattern)
    if frame.empty:
        raise SystemExit(f"No arms matched results_{args.pattern}.json under {results_root}")

    # Primary ranking key: val_composite_gap (closer to 0 = closer to clearing
    # all five targets simultaneously, per evaluation.target_score). Falls back
    # to best_val_auc for arms trained before this field existed.
    if frame["val_composite_gap"].notna().any():
        frame = frame.sort_values(["val_composite_gap", "best_val_auc"], ascending=[True, False])
    else:
        frame = frame.sort_values("best_val_auc", ascending=False)
    frame = frame.reset_index(drop=True)

    print(f"{len(frame)} arms matched results_{args.pattern}.json under {results_root}\n")
    print("Ranked by validation-only criteria (test_roc_auc shown for reference, not used to rank):\n")
    print(frame.head(args.top).to_string(index=False))

    out_path = results_root.parent / "ablation_ranking.csv"
    frame.to_csv(out_path, index=False)
    print(f"\nWrote full ranking to {out_path}")


if __name__ == "__main__":
    main()
