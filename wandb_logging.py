"""
Thin, optional wandb integration shared by every training script.

Every run in the revision grid logs to the ``underxai-ovit-revision`` W&B
project: per-epoch train loss / validation AUC as native line charts, and at
the end of training the bootstrap metrics with their confidence intervals, an
ROC curve, and a confusion matrix at the validation-selected threshold.

Wrapped so a missing or unreachable wandb never fails a training run --
``start_run`` returns ``None`` on any error, and every other function in this
module is a no-op when passed ``None``.
"""

from typing import Optional

import numpy as np

try:
    import wandb
except ImportError:
    wandb = None

PROJECT = "underxai-ovit-revision"


def start_run(name: str, config: dict, tags: Optional[list[str]] = None, enabled: bool = True):
    """Start a W&B run, or return None if disabled/unavailable/unreachable."""
    if not enabled or wandb is None:
        return None
    try:
        return wandb.init(project=PROJECT, name=name, config=config, tags=tags, reinit=True)
    except Exception as error:
        print(f"[wandb] could not start run ({error}); continuing without logging")
        return None


def log_epoch(run, epoch: int, train_loss: float, val_auc: float, lr: Optional[float] = None) -> None:
    """Log one epoch's training loss and validation AUC."""
    if run is None:
        return
    payload = {"epoch": epoch, "train/loss": train_loss, "val/auc": val_auc}
    if lr is not None:
        payload["train/lr"] = lr
    run.log(payload)


def log_val_target_score(run, val_target: dict) -> None:
    """Log how close the validation-selected operating point comes to
    clearing all five study targets (``evaluation.target_score``)."""
    if run is None:
        return
    payload = {"val/composite_gap": val_target["total_gap"], "val/n_targets_met": val_target["n_met"]}
    run.log(payload)
    for key, value in payload.items():
        run.summary[key] = value


def log_test_results(
    run, y_true: np.ndarray, y_score: np.ndarray, threshold: float, bootstrap: dict,
    best_epoch: Optional[int] = None, best_val_auc: Optional[float] = None,
) -> None:
    """Log final test metrics (with CIs), an ROC curve, and a confusion matrix."""
    if run is None:
        return

    summary = {}
    for name, entry in bootstrap.items():
        if not isinstance(entry, dict) or "estimate" not in entry:
            continue
        summary[f"test/{name}"] = entry["estimate"]
        if np.isfinite(entry.get("bca_low", np.nan)):
            summary[f"test/{name}_ci_low"] = entry["bca_low"]
            summary[f"test/{name}_ci_high"] = entry["bca_high"]
    if best_epoch is not None:
        summary["best_epoch"] = best_epoch
    if best_val_auc is not None:
        summary["best_val_auc"] = best_val_auc
    run.log(summary)
    for key, value in summary.items():
        run.summary[key] = value

    try:
        y_pred = (np.asarray(y_score) >= threshold).astype(int)
        run.log({
            "test/roc_curve": wandb.plot.roc_curve(
                y_true, np.column_stack([1 - np.asarray(y_score), y_score]), labels=["non-resectable", "resectable"]
            ),
            "test/pr_curve": wandb.plot.pr_curve(
                y_true, np.column_stack([1 - np.asarray(y_score), y_score]), labels=["non-resectable", "resectable"]
            ),
            "test/confusion_matrix": wandb.plot.confusion_matrix(
                y_true=np.asarray(y_true), preds=y_pred, class_names=["non-resectable", "resectable"]
            ),
        })
    except Exception as error:
        print(f"[wandb] could not log ROC/PR/confusion plots ({error})")


def finish(run) -> None:
    if run is not None:
        run.finish()
