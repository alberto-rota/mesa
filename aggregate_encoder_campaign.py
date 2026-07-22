"""Aggregate the per-encoder maskoh CV campaign into one results table.

Reads results/maskoh/cv_report_cv_<backbone>_<mode>.json for every encoder x
{clinical, imageonly} run and prints a markdown table at the recall-floor
operating point (the winning config's primary point, designed for recall>0.80),
plus CV-OOF AUC and the oracle upper bound. Also emits a machine-readable
summary json.
"""
import json
from pathlib import Path

import paths

ENCODERS = ["google-32", "google-16", "dinov2-small", "dinov2-base",
            "dinov3-small", "dinov3-base", "dinov3-large"]
MODES = ["clinical", "imageonly"]
OP = "recall_floor"  # primary operating point for the recall>0.80 target
RES = paths.RESULTS_ROOT / "maskoh"


def fmt(rep, op):
    o = rep["operating_points"][op]
    t = o["test"]
    return dict(auc=t["roc_auc"], acc=t["accuracy"], prec=t["precision"],
                rec=t["recall"], f1=t["f1"], met=o["targets_met"],
                thr=o["threshold"], cv_auc=rep["cv_oof_auc"],
                orc=rep["oracle_test"]["targets_met"])


def main():
    rows = []
    summary = {}
    for bb in ENCODERS:
        for mode in MODES:
            tag = f"cv_{bb}_{mode}"
            path = RES / f"cv_report_{tag}.json"
            if not path.is_file():
                rows.append((bb, mode, None)); continue
            rep = json.load(open(path))
            m = fmt(rep, OP)
            rows.append((bb, mode, m))
            summary[tag] = {"recall_floor": m, "all_ops": {
                k: {kk: v["test"][kk] for kk in ("roc_auc", "accuracy", "precision", "recall", "f1")}
                | {"targets_met": v["targets_met"], "threshold": v["threshold"]}
                for k, v in rep["operating_points"].items()},
                "oracle": rep["oracle_test"]}

    hdr = f"| encoder | clinical | CV-OOF AUC | test AUC | acc | prec | recall | F1 | targets | oracle |"
    sep = "|---|---|---|---|---|---|---|---|---|---|"
    print(f"\nOperating point: {OP} (recall floor 0.80, chosen blind on train+val OOF)\n")
    print(hdr); print(sep)
    for bb, mode, m in rows:
        clin = "yes" if mode == "clinical" else "no"
        if m is None:
            print(f"| {bb} | {clin} | _pending_ | | | | | | | |"); continue
        star = " **5/5**" if m["met"] == 5 else f" {m['met']}/5"
        print(f"| {bb} | {clin} | {m['cv_auc']:.3f} | {m['auc']:.3f} | {m['acc']:.3f} | "
              f"{m['prec']:.3f} | {m['rec']:.3f} | {m['f1']:.3f} |{star} | {m['orc']}/5 |")

    out = RES / "encoder_campaign_summary.json"
    json.dump(summary, open(out, "w"), indent=1, default=float)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
