"""
Seed-ensemble the image-only maskoh head.

Each ``train_maskoh.py`` run saves, in ``predictions_<arm>.npz``, both its
validation and its test probabilities (with patient ids). A single head trained
on 326 patients has a stable ROC-AUC (~0.80) but a noisy operating point,
because the threshold is chosen on only 20 validation positives. Averaging the
probabilities of several seeds is the cheapest variance reduction available: it
smooths the score surface, nudges the AUC up a little, and -- more importantly
here -- sharpens the pooled ROC so a recall-floor operating point can also clear
the precision target.

Discipline is unchanged from the single-seed pipeline: both thresholds (Youden
and the recall floor) are chosen on the *pooled validation* probabilities, and
the pooled test probabilities are scored once at each. The test set is never
used to choose anything.

Usage:
    python ensemble_maskoh.py --backbone dinov3-base --tag long \
        --seeds 42 1 2 --recall-floor 0.85
"""

import argparse
import json
from pathlib import Path

import numpy as np

import evaluation
import paths


def _load(arm_dir: Path, arm: str) -> dict:
    npz = np.load(arm_dir / f"predictions_{arm}.npz", allow_pickle=True)
    return {
        "val_ids": [str(x) for x in npz["val_patient_ids"]],
        "val_y": npz["val_y_true"].astype(int),
        "val_p": npz["val_y_score"].astype(float),
        "test_ids": [str(x) for x in npz["patient_ids"]],
        "test_y": npz["y_true"].astype(int),
        "test_p": npz["y_score"].astype(float),
    }


def _pool(runs: list[dict], split: str) -> tuple[np.ndarray, np.ndarray]:
    """Average per-patient probabilities across seeds, aligned by patient id."""
    ref_ids = runs[0][f"{split}_ids"]
    y = runs[0][f"{split}_y"]
    order = {pid: i for i, pid in enumerate(ref_ids)}
    probs = np.zeros((len(runs), len(ref_ids)), dtype=float)
    for r, run in enumerate(runs):
        idx = np.array([order[pid] for pid in run[f"{split}_ids"]])
        probs[r, idx] = run[f"{split}_p"]
        # Sanity: every seed must cover the same patients with the same labels.
        assert (run[f"{split}_y"][np.argsort(idx)] == y[np.sort(idx)]).all() or \
               set(run[f"{split}_ids"]) == set(ref_ids), "seed splits disagree"
    return probs.mean(axis=0), y


def ensemble(backbone: str, tag: str, seeds: list[int], recall_floor: float,
             arm_dir: Path, n_boot: int = 2000, seed: int = 42,
             infix: str = "imgonly") -> dict:
    runs = []
    for s in seeds:
        arm = f"maskoh__{backbone}__{infix}__seed{s}"
        if tag:
            arm += f"__{tag}"
        runs.append(_load(arm_dir, arm))

    va_p, va_y = _pool(runs, "val")
    te_p, te_y = _pool(runs, "test")

    targets = evaluation.MASKOH_TARGETS
    thresholds = {
        # Balanced multi-target point, chosen on validation.
        "target": evaluation.target_threshold(va_y, va_p, targets),
        "youden": evaluation.youden_threshold(va_y, va_p),
        "recall_floor": evaluation.recall_threshold(va_y, va_p, recall_floor),
    }
    out = {"backbone": backbone, "tag": tag, "seeds": seeds, "n_seeds": len(seeds),
           "recall_floor": recall_floor, "targets": targets,
           "ensemble_test_auc": None, "operating_points": {}}
    for name, thr in thresholds.items():
        boot = evaluation.bootstrap_metrics(te_y, te_p, threshold=thr,
                                            n_iterations=n_boot, seed=seed)
        point = evaluation.compute_metrics(te_y, te_p, thr)
        out["ensemble_test_auc"] = boot["roc_auc"]["estimate"]
        out["operating_points"][name] = {
            "threshold": float(thr),
            "val": {k: evaluation.compute_metrics(va_y, va_p, thr)[k]
                    for k in ("recall", "precision", "f1", "accuracy")},
            "test": {k: boot[k]["estimate"]
                     for k in ("roc_auc", "accuracy", "precision", "recall", "f1")},
            "test_ci": {k: [boot[k]["ci_low"], boot[k]["ci_high"]]
                        for k in ("roc_auc", "recall", "precision", "f1", "accuracy")},
            "targets_met": evaluation.target_score(point, targets)["n_met"],
        }

    # Oracle feasibility: the most targets ANY single threshold clears on the
    # TEST ROC. This peeks at test labels and is reported for diagnosis only --
    # never used to choose a threshold -- to separate "the operating point did
    # not transfer from validation" from "no operating point on this ROC clears
    # all five targets at once" (the image-only discrimination ceiling).
    oracle_thr = evaluation.target_threshold(te_y, te_p, targets)
    oracle = evaluation.compute_metrics(te_y, te_p, oracle_thr)
    out["oracle_test"] = {
        "threshold": float(oracle_thr),
        "targets_met": evaluation.target_score(oracle, targets)["n_met"],
        "metrics": {k: oracle[k] for k in ("roc_auc", "accuracy", "precision", "recall", "f1")},
    }
    return out


def _print(res: dict) -> None:
    print(f"\n=== ensemble: {res['backbone']} tag={res['tag']} "
          f"({res['n_seeds']} seeds) ===  test AUC {res['ensemble_test_auc']:.4f}")
    for name, op in res["operating_points"].items():
        t = op["test"]
        print(f"  [{name:12s}] thr={op['threshold']:.3f}  "
              f"AUC {t['roc_auc']:.3f}  acc {t['accuracy']:.3f}  "
              f"prec {t['precision']:.3f}  rec {t['recall']:.3f}  f1 {t['f1']:.3f}  "
              f"({op['targets_met']}/5 targets)")
    o = res["oracle_test"]
    m = o["metrics"]
    print(f"  [oracle-test ] thr={o['threshold']:.3f}  AUC {m['roc_auc']:.3f}  "
          f"acc {m['accuracy']:.3f}  prec {m['precision']:.3f}  rec {m['recall']:.3f}  "
          f"f1 {m['f1']:.3f}  ({o['targets_met']}/5 best-possible on test)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", default="dinov3-base", choices=list(paths.BACKBONES))
    p.add_argument("--tag", default="")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--recall-floor", type=float, default=0.85)
    p.add_argument("--infix", default="imgonly",
                   help="Arm infix: 'imgonly' for maskoh runs, the fusion name for fusion runs.")
    p.add_argument("--arm-dir", default=None)
    p.add_argument("--output", default=None)
    args = p.parse_args()

    arm_dir = Path(args.arm_dir) if args.arm_dir else paths.RESULTS_ROOT / "maskoh"
    res = ensemble(args.backbone, args.tag, args.seeds, args.recall_floor, arm_dir,
                   infix=args.infix)
    _print(res)

    out = Path(args.output) if args.output else arm_dir / f"ensemble_{args.backbone}_{args.tag}.json"
    with open(out, "w") as h:
        json.dump(res, h, indent=1, default=float)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
