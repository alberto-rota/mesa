"""
Push already-computed results to W&B without retraining.

The transformer grid (12 arms) and 3D CNN baselines (3 arms) finished training
before wandb logging was wired into train_head.py / baselines_cnn3d.py.
Retraining the transformer arms is cheap but retraining the CNNs is not
(resnet18 alone took ~110 minutes) -- so this reads each arm's saved
results_*.json and predictions_*.npz and logs the same epoch history, final
metrics, and ROC/PR/confusion-matrix plots that a live run would have logged.

Usage:
    python wandb_backfill.py
"""

import json
from pathlib import Path

import numpy as np

import paths
import wandb_logging


def backfill_arm(results_path: Path, family_tag: str) -> None:
    with open(results_path) as handle:
        result = json.load(handle)

    predictions_path = results_path.parent / f"predictions_{result['arm']}.npz"
    if not predictions_path.is_file():
        print(f"  skip {result['arm']}: no predictions file")
        return

    predictions = np.load(predictions_path, allow_pickle=True)
    tags = [family_tag, result.get("variant", ""), result.get("backbone", result.get("model", ""))]

    run = wandb_logging.start_run(
        name=result["arm"] + "__backfill",
        config={k: v for k, v in result.items() if k not in ("metrics", "history")},
        tags=[t for t in tags if t],
    )
    if run is None:
        print(f"  skip {result['arm']}: wandb unavailable")
        return

    for epoch_row in result.get("history", []):
        wandb_logging.log_epoch(run, epoch_row["epoch"], epoch_row["train_loss"], epoch_row["val_auc"])

    wandb_logging.log_test_results(
        run, predictions["y_true"], predictions["y_score"], float(predictions["threshold"]),
        result["metrics"], best_epoch=result.get("best_epoch"), best_val_auc=result.get("best_val_auc"),
    )
    wandb_logging.finish(run)
    print(f"  logged {result['arm']}")


def main() -> None:
    print("Backfilling transformer arms...")
    for path in sorted((paths.RESULTS_ROOT / "arms").glob("results_*.json")):
        backfill_arm(path, family_tag="transformer")

    print("Backfilling 3D CNN baselines...")
    for path in sorted((paths.RESULTS_ROOT / "baselines").glob("results_cnn3d-*.json")):
        backfill_arm(path, family_tag="cnn3d")

    print("Backfilling ensembles...")
    for path in sorted((paths.RESULTS_ROOT / "ensembles").glob("results_*.json")):
        backfill_arm(path, family_tag="ensemble")


if __name__ == "__main__":
    main()
