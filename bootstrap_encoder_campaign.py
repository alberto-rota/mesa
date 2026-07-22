"""Median + 95% CI for every encoder-sweep run, from two resampling sources.

For each of the 14 runs (7 encoders x {clinical, image-only}) we bootstrap:
  * the held-out TEST predictions  (75 patients, 28 positive), and
  * the CV out-of-fold predictions (390 patients, 134 positive),
2000 stratified resamples each, and report the bootstrap MEDIAN with the
2.5-97.5 percentile CI for ROC-AUC, accuracy, precision, recall, F1.

Point metrics use each run's primary operating point: the recall-floor (>=0.80)
threshold, chosen blind on that run's OOF. AUC is threshold-free. Applying the
OOF-chosen threshold back to OOF resamples is mildly optimistic (same data the
threshold was picked on); the TEST source is the clean external estimate.
"""
import json

import numpy as np

import evaluation
import paths

ENCODERS = ["google-32", "google-16", "dinov2-small", "dinov2-base",
            "dinov3-small", "dinov3-base", "dinov3-large"]
MODES = ["clinical", "imageonly"]
METRICS = ["roc_auc", "accuracy", "precision", "recall", "f1"]
N_BOOT = 2000
SEED = 42
RES = paths.RESULTS_ROOT / "maskoh"


def boot(y, p, thr, n=N_BOOT, seed=SEED):
    """Stratified bootstrap -> {metric: (median, lo, hi)} at a fixed threshold."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    rng = np.random.default_rng(seed)
    draws = {m: [] for m in METRICS}
    for _ in range(n):
        idx = evaluation._stratified_resample(y, rng)
        s = evaluation.compute_metrics(y[idx], p[idx], thr)
        for m in METRICS:
            draws[m].append(s[m])
    out = {}
    for m in METRICS:
        v = np.asarray(draws[m], float)
        v = v[np.isfinite(v)]
        out[m] = (float(np.median(v)), float(np.percentile(v, 2.5)),
                  float(np.percentile(v, 97.5)))
    return out


def main():
    summary = {}
    for bb in ENCODERS:
        for mode in MODES:
            tag = f"cv_{bb}_{mode}"
            npz = np.load(RES / f"cv_predictions_{tag}.npz", allow_pickle=True)
            rep = json.load(open(RES / f"cv_report_{tag}.json"))
            thr = rep["operating_points"]["recall_floor"]["threshold"]
            summary[tag] = {
                "backbone": bb, "clinical": mode == "clinical", "threshold": thr,
                "test": boot(npz["test_y"], npz["test_probs"], thr),
                "cv_oof": boot(npz["oof_y"], npz["oof_probs"], thr),
            }
            print(f"  done {tag}")

    out = RES / "encoder_campaign_bootstrap.json"
    json.dump(summary, open(out, "w"), indent=1, default=float)

    for src, n, npos in [("test", 75, 28), ("cv_oof", 390, 134)]:
        title = "Held-out TEST" if src == "test" else "CV out-of-fold (internal)"
        print(f"\n### {title} bootstrap  (n={n}, {npos} positive) "
              f"-- median [2.5-97.5% CI], recall-floor operating point\n")
        print("| encoder | clin | AUC | accuracy | precision | recall | F1 |")
        print("|---|---|---|---|---|---|---|")
        for bb in ENCODERS:
            for mode in MODES:
                s = summary[f"cv_{bb}_{mode}"][src]
                clin = "Y" if mode == "clinical" else "N"
                cells = " | ".join(
                    f"{s[m][0]:.3f} [{s[m][1]:.2f}-{s[m][2]:.2f}]" for m in METRICS)
                print(f"| {bb} | {clin} | {cells} |")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
